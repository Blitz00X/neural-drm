"""A symmetric hidden Markov process. Rational accuracy and stable entropy."""

from dataclasses import dataclass
from fractions import Fraction as Q
from math import fsum, log2


@dataclass(frozen=True)
class Model:
    m: int
    e: Q
    q: Q

    def __post_init__(self):
        object.__setattr__(self, "e", Q(self.e))
        object.__setattr__(self, "q", Q(self.q))
        if self.m < 2 or not all(0 <= x <= Q(self.m-1,self.m) for x in (self.e,self.q)):
            raise ValueError("expected nonnegative copying weights")

    @property
    def u(self):
        return self.q / (self.m - 1)

    @property
    def b(self):
        return self.e / (self.m - 1)

    @property
    def d(self):
        return 1 - self.e

    @property
    def a(self):
        return 1 - self.m * self.u

    @property
    def c(self):
        return self.d - self.b

    @property
    def critical(self):
        return self.d * self.e / (self.d + self.b)

    def next_bound(self,x):
        return self.u + self.a * self.d * x / (self.b + self.c*x)

    def extra_prefix(self):
        if self.q >= self.critical or not self.c:
            return None
        x = Q(1,self.m)
        length = 0
        while x <= self.d:
            length += 1
            x = self.next_bound(x)
        return length

    def cutoff(self):
        if self.q <= self.critical and self.e:
            return None
        x = 1 - self.q
        lag = 1
        while x > self.d:
            x = self.next_bound(x)
            lag += 1
        return lag

    def state_curve(self,horizon):
        """Single-disagreement terms. Exact in the stated noise region."""
        A,B = 1-self.q,self.u
        for _ in range(horizon):
            yield (self.m - 1) * max(Q(0), self.b*A-self.d*B)
            A,B = ((1-self.q)*self.d*A+self.q*self.b*B,
                   self.u*self.d*A+(1-self.u)*self.b*B)

    def list_gain(self,h,k):
        if not 1 <= k <= self.m or h < 1:
            raise ValueError("invalid list or lag")
        if k == 1:
            return Q(0)
        return self.e * self.a**h * self.c * (self.m-k)/(self.m-1)

    def next_hit(self,hit,k=1,display=True):
        factor = self.a * (self.c if display else 1)
        return Q(k,self.m)*(1-factor)+factor*hit

    def history(self,horizon,known=False):
        """Summarize one representative per set of equal unnormalized priors.

        Starting state 0 suffices by permutation symmetry when known.
        Counting multiplicity and keeping joint weights integral avoids any
        normalized-posterior roundoff in decision scores.
        """
        m = self.m
        td = self.q.denominator*(m-1)
        ed = self.e.denominator*(m-1)
        off_t,off_e = self.q.numerator,self.e.numerator
        mult_t = td-m*off_t
        match_e = ed-(m-1)*off_e
        start = (1,)+(0,)*(m-1) if known else (1,)*m
        den = [sum(start)*(td*ed)**h for h in range(horizon+1)]
        nums = [[0]*(m+1) for _ in den]
        info = [0.0 for _ in den]
        counts = [0 for _ in den]
        reps = [0 for _ in den]

        def visit(h,masses,weight):
            total = sum(masses)
            if h:
                counts[h] += weight
                reps[h] += 1
                prefix = 0
                ent = 0.0
                for k,w in enumerate(masses,1):
                    prefix += w
                    nums[h][k] += weight*prefix
                    if w:
                        p = w/total
                        ent -= p*log2(p)
                info[h] += ent*(weight*total/den[h])
            if h == horizon:
                return
            prior = [off_t*total+mult_t*w for w in masses]
            values = [off_e*w for w in prior]
            i=0
            while i<m:
                j=i+1
                while j<m and prior[j]==prior[i]:
                    j+=1
                w = values[i]
                values[i] = prior[i]*match_e
                if values[i] or sum(values):
                    visit(h+1,sorted(values,reverse=True),weight*(j-i))
                values[i] = w
                i=j

        visit(0,start,1)
        output=[]
        for h in range(1,horizon+1):
            if nums[h][m] != den[h]:
                raise ArithmeticError("mass not preserved")
            if self.b and self.u and counts[h]!=m**h:
                raise ArithmeticError("word count is wrong")
            output.append(Window(tuple(Q(z,den[h]) for z in nums[h]),info[h],reps[h]))
        return output


@dataclass(frozen=True)
class Window:
    hits: tuple
    entropy: float
    representatives: int


def mutual_two_reports(model,h):
    """Conditional mutual information in bits about Y_t given its latest report."""
    def entropy(p):
        return -fsum(x*log2(x) for x in p if x)
    def mixture(s):
        return [float((1+(model.m-1)*s)/model.m)]+[float((1-s)/model.m)]*(model.m-1)
    old=model.a**h*model.c
    return entropy(mixture(old*model.c))-entropy(mixture(old))
