"""Two fully causal processes with identical display laws and identical short joint laws."""

from fractions import Fraction as Q
from dataclasses import dataclass
from math import lcm


def subset_sums(weights,n,d):
    """Integer scores and probability numerators for independent Bernoulli(n/d)."""
    pairs=[(0,1)]
    for weight in weights:
        pairs=[(x,p*(d-n)) for x,p in pairs]+[(x+weight,p*n) for x,p in pairs]
    return pairs


def positive_part(base,terms,q):
    """Exact E[(base+sum terms[i]*B[i])_+] by two shorter subset enumerations."""
    if base>=0:
        return base+sum(terms)*q
    if base+sum(terms)<=0:
        return Q(0)
    scale=lcm(base.denominator,*(x.denominator for x in terms))
    b=int(scale*base)
    coeff=[int(scale*x) for x in terms if x]
    n,d=q.numerator,q.denominator
    half=len(coeff)//2
    left=sorted(subset_sums(coeff[:half],n,d))
    right=sorted(subset_sums(coeff[half:],n,d))
    answer=mass=moment=0
    for x,px in left:
        while right and right[-1][0]+b+x>0:
            y,py=right.pop()
            mass+=py
            moment+=y*py
        answer+=px*((x+b)*mass+moment)
    return Q(answer,scale*d**len(coeff))


@dataclass(frozen=True)
class DelayedPair:
    q: Q
    e: Q
    lag: int

    def __post_init__(self):
        object.__setattr__(self,"q",Q(self.q))
        object.__setattr__(self,"e",Q(self.e))
        if not (0<self.q<=self.e<Q(1,2) and self.lag>=1):
            raise ValueError("use 0 < q <= e < 1/2 and a positive lag")

    @property
    def low(self):
        return (self.e-self.q)/(1-self.q)

    @property
    def theta(self):
        return (1-2*self.q)/(1-self.q)

    @property
    def latest_age(self):
        """An age at or above this integer precludes any strict override."""
        a=0
        while self.low+(1-self.low)*self.theta**a>Q(1,2):
            a+=1
        return self.lag+a

    def posterior(self,changes):
        """Exact conditional probability of error under the lag-dependent law."""
        x=self.e
        for t in range(self.lag,len(changes)):
            p=Q(1) if changes[t-self.lag] else self.low
            x=p if changes[t] else self.theta*x+(1-self.theta)*p
        return x

    def age_gain(self,k,censored=False):
        """Expected gain conditional on latest visible change age (or age >=k)."""
        if k>=self.latest_age:
            return Q(0)
        terms=[]
        theta=self.theta
        gap=1-self.low
        base=self.low
        # Older age k identifies k zeros and (unless censored) one change.
        for i in range(k):
            w=(1-theta)*theta**i*gap
            if i+self.lag>k or (i+self.lag==k and censored):
                terms.append(w)
            elif i+self.lag==k:
                base+=w
        if censored:
            base+=theta**k*(self.e-self.low)
        else:
            terms.append(theta**k*gap)
        return positive_part(2*base-1,[2*w for w in terms],self.q)

    def curve(self):
        """Yield (visible report count, excess state accuracy) up to exact saturation."""
        gain=Q(0)
        survival=Q(1)
        for k in range(self.latest_age+1):
            yield self.lag+1+k,gain+survival*self.age_gain(k,True)
            gain+=survival*self.q*self.age_gain(k)
            survival*=1-self.q

    def simple_rule(self):
        """A lower bound using just the age and the bit at the most recent reset."""
        out=Q(0)
        for k in range(self.latest_age):
            floor=self.low+(1-self.low)*self.theta**k
            out+=self.q**2*(1-self.q)**k*max(Q(0),2*floor-1)
        return out
