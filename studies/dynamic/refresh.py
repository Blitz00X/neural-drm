"""Equal-accuracy periodic and adaptive context comparisons in the binary model."""

from fractions import Fraction as Q
from itertools import product

from certify_tracking import write
from filter_model import Model
from stationary import UNIT, enclose, entropy_bounds, outward


def periodic_exact(model,h):
    """One full reveal followed by h-1 turns with updates from public reports."""
    # Each mass is a joint probability of the hidden sign and a branch history.
    law=[(Q(1),Q(0))]
    hits=Q(0)
    for _ in range(h):
        nxt=[]
        for x,y in law:
            hits+=max(x,y)
            u=(1-model.q)*x+model.q*y
            v=model.q*x+(1-model.q)*y
            nxt.extend([(model.d*u,model.e*v),(model.e*u,model.d*v)])
        law=nxt
    lower=upper=Q(0)
    for x,y in law:
        mag=abs(x-y)/(x+y)
        lo,hi=entropy_bounds(mag.numerator,mag.denominator)
        lower+=(x+y)*lo/UNIT
        upper+=(x+y)*hi/UNIT
    assert sum(x+y for x,y in law)==1
    return hits/h,lower/h,upper/h


def reset_form(model,target):
    """Invert the regenerative accuracy formula and check both branch inequalities."""
    q,e,d=model.q,model.e,model.d
    a,c=model.a,model.c
    b0=e+2*d*q
    b1=d+2*e*q
    p=(target*b0-d*q)/(d+e*q-d*q-target*(b1-b0))
    tau=2*p-1
    if not 0<=tau<=1:
        return None
    if (a*tau+c)/(1+a*c*tau)<tau:
        return None
    # The invariant support is contained in [tau,M] unless tau exceeds M.
    M=(a+c)/(1+a*c)
    if any(abs((a*x-c)/(1-a*c*x))>tau for x in (tau,M)):
        return None
    return tau


def bracket(model,target):
    """Continuity provides equality between any two separated hit brackets."""
    low,high=Q(0),Q(1)
    for i in range(27):
        t=(low+high)/2
        # Early bisection needs fewer cells. Keep both old endpoints when a
        # proposed value is too close to separate by the current enclosure.
        for bits in (6,9,11):
            x,y,_,_,_,_=enclose(model,t,bits=bits,bands=9,steps=44+bits*2)
            if y<=target:
                low=t
                break
            if x>=target:
                high=t
                break
        else:
            if high-low > Q(1,1000000):
                # Check neighboring points explicitly, preserving certified bounds.
                for side in (-1,1):
                    v=t+side*(high-low)/8
                    l,h,_,_,_,_=enclose(model,v,bits=11,bands=10,steps=72)
                    if h<=target:
                        low=max(low,v)
                    if l>=target:
                        high=min(high,v)
            else:
                break
    a,b,r,_,_,_=enclose(model,low,bits=12,bands=12,steps=78)
    c,d,_,s,_,_=enclose(model,high,bits=12,bands=12,steps=78)
    if a>target or d<target or low>=high or s-r>Q(1,100000):
        raise ArithmeticError((model,target,low,high,float(s-r)))
    return low,high,r,s


def comparison(model,h):
    target,lo,hi=periodic_exact(model,h)
    tau=reset_form(model,target)
    if tau is None:
        lower,upper,r,s=bracket(model,target)
    else:
        lower=upper=tau
        x,y,r,s,_,_=enclose(model,tau,bits=13,bands=12,steps=64)
        assert x<=target<=y
    assert s<lo
    return dict(e=model.e,q=model.q,period=h,hit=target,
                threshold_low=lower,threshold_high=upper,
                equal_next_hit=model.next_hit(target),
                periodic_low=outward(lo,False),periodic_high=outward(hi,True),
                optimal_low=outward(r,False),optimal_high=outward(s,True),
                saving_low=outward(1-s/lo,False),saving_high=outward(1-r/hi,True))


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    rows=[]
    for (e,q),h in product([(".05",".01"),(".05",".0475"),(".05",".1"),
                            (".2",".05"),(".2",".16"),(".2",".18")],
                           [2,3,4,6,8]):
        row=comparison(Model(2,e,q),h)
        rows.append(row)
        print(e,q,h,row["saving_low"],flush=True)
    write("context_matched.csv",rows)
    assert len(rows)==30
    assert any(r["q"]==Q(1,100) and r["period"]==3 for r in rows)


if __name__=="__main__":
    main()
