"""Compute and verify the sustainable context curve without external libraries."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import product
from math import log2

from certify_tracking import write
from filter_model import Model
from stationary import (UNIT, cost_bounds, enclose, entropy_bounds, evaluate,
                        grid, log_loss, outward, transport)


def entropy(x):
    p=(1+float(x))/2
    if p==1:
        return 0.0
    return -p*log2(p)-(1-p)*log2(1-p)


def exact_kernel(law,model,tau):
    out={}
    charge=0.0
    for x,w in law.items():
        for s in (1,-1):
            den=1+s*model.a*model.c*x
            p=w*den/2
            y=abs((model.a*x+s*model.c)/den)
            z=max(y,tau)
            out[z]=out.get(z,Q(0))+p
            charge+=float(p)*(entropy(y)-entropy(z))
    return out,charge


def dominance(law1,law2):
    """Check the entire increasing convex order on two finite distributions."""
    assert sum(law1.values())==sum(law2.values())==1
    # Compare calls at all knots by decreasing strikes.
    higher=Q(0)
    spread=Q(0)
    last=Q(1)
    for z in sorted(set(law1)|set(law2),reverse=True):
        spread+=(last-z)*higher
        assert spread>=0
        higher+=law2.get(z,0)-law1.get(z,0)
        last=z
    assert higher==0


def as_prob(raw):
    total=sum(w for w,j in raw.values())
    law={}
    for w,j in raw.values():
        x=Q(j,w)
        law[x]=law.get(x,Q(0))+Q(w,total)
    return law


def audit_orders():
    count=0
    for e,q in [("0.05","0.01"),("0.05","0.0475"),("0.2","0.18")]:
        model=Model(2,e,q)
        for tau in map(Q,["0","0.125","0.5","0.875","1"]):
            knots=grid(3,3)
            lo={0:(tau.denominator,tau.numerator)}
            hi={1:(1,1)}
            law={Q(1,2):Q(1)} if tau<=Q(1,2) else {tau:Q(1)}
            for _ in range(8):
                # Direct conditional entropy charge uses no telescoping formula.
                prev=sum(float(w)*(entropy(model.a*x)+entropy(model.c)
                         -entropy(model.a*model.c*x)) for x,w in law.items())
                law,charge=exact_kernel(law,model,tau)
                residual=prev-sum(float(w)*entropy(x) for x,w in law.items())
                assert abs(residual-charge)<3e-13 and charge>=-1e-13
                lo=transport(lo,model,tau,knots,False)
                hi=transport(hi,model,tau,knots,True)
                dominance(as_prob(lo),law)
                dominance(law,as_prob(hi))
                low,cl=evaluate(lo,model,knots,False)
                high,ch=evaluate(hi,model,knots,True)
                hit=sum(w*(1+x)/2 for x,w in law.items())
                psi=sum(float(w)*(entropy(model.a*x)+entropy(model.c)
                       -entropy(model.a*model.c*x)-entropy(x)) for x,w in law.items())
                assert low<=hit<=high and float(cl)-1e-12<=psi<=float(ch)+1e-12
                count+=1
    return count


def audit_logs():
    with localcontext() as context:
        context.prec=75
        for w in list(range(1,151))+[10**200,2**4096+27]:
            for x in sorted({0,1,w//3,w//2,w-1,w}):
                if not 0<=x<=w:
                    continue
                h=Decimal(0)
                for n in (w+x,w-x):
                    if n:
                        p=Decimal(n)/Decimal(2*w)
                        val=-p.ln()/Decimal(2).ln()
                        lower,upper=log_loss(n,2*w)
                        assert lower<=val*UNIT<=upper
                        h+=p*val
                l,u=entropy_bounds(x,w)
                assert l<=h*UNIT<=u and u-l<=1000


def closed_form(model,tau):
    """High-floor branch for comparison, computed independently of iteration."""
    a,c=model.a,model.c
    if (a*tau+c)/(1+a*c*tau)>tau:
        return None
    return (1+tau)/2,cost_bounds(a,c,tau.numerator,tau.denominator)


def panel(model,thresholds,bits,bands,steps):
    result=[]
    previous=None
    for tau in thresholds:
        lo,hi,r,s,n,m=enclose(model,tau,bits,bands,steps)
        formula=closed_form(model,tau)
        if formula is not None:
            x,(u,v)=formula
            assert lo<=x<=hi and r<=Q(v,UNIT) and s>=Q(u,UNIT)
        if previous is not None:
            assert previous[0]<=hi and previous[1]<=s
        if tau==0:
            ref= model.history(12)[-1].hits[1]
            ref_hi=model.history(12,True)[-1].hits[1]
            assert ref<=hi and ref_hi>=lo
        previous=lo,r
        result.append(dict(e=model.e,q=model.q,tau=tau,
                    hit_low=outward(lo,False),hit_high=outward(hi,True),
                    bits_low=outward(r,False),bits_high=outward(s,True),
                    next_display_low=outward(model.next_hit(lo),False),
                    next_display_high=outward(model.next_hit(hi),True),
                    bits=bits,bands=bands,steps=steps,
                    lower_atoms=n,upper_atoms=m))
    return result


def periodic(model,max_h):
    known=model.history(max_h,True)
    rows=[]
    total=Q(1)
    for h,w in enumerate(known,1):
        hit=total/h
        rows.append(dict(m=model.m,e=model.e,q=model.q,period=h,
              rate=w.entropy/h,hit=float(hit),hit_exact=hit,
              next_display=float(model.next_hit(hit))))
        total+=w.hits[1]
    return rows


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    audit_logs()
    print("Exact finite convex-order comparisons",audit_orders(),flush=True)
    rows=[]
    renew=[]
    for e,q in [("0.05","0.01"),("0.05","0.0475"),("0.05","0.1"),
                ("0.2","0.05"),("0.2","0.16"),("0.2","0.18")]:
        model=Model(2,e,q)
        thresholds=sorted(set([Q(i,20) for i in range(21)]
                           +[Q(i,1000) for i in (975,990,995,999)]))
        chunk=panel(model,thresholds,10,11,72)
        rows+=chunk
        renew+=periodic(model,14)
        print(e,q,len(chunk),flush=True)
    for e,q in product(("0.05","0.2"),("0.01","0.05","0.1")):
        renew+=periodic(Model(8,e,q),8)
    write("context_binary.csv",rows)
    write("context_periodic.csv",renew)
    print("total",len(rows),len(renew))


if __name__=="__main__":
    main()
