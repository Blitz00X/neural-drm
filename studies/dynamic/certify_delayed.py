"""Verify the entire latent/display chain and the lagged decision gains."""

from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from certify_tracking import write
from delayed import DelayedPair


def chain(model,dependent):
    q,e,L=model.q,model.e,model.lag
    states=list(product((0,1),(0,1),product((0,1),repeat=L)))
    initial={}
    edges={}
    balance=defaultdict(Q)
    for row in states:
        d,error,history=row
        init=(e if error else 1-e)*q**sum(history)*(1-q)**(L-sum(history))/2
        initial[row]=init
        kernel=defaultdict(Q)
        unchanged=(d,error,history[1:]+(0,))
        kernel[unchanged]+=1-2*q
        p=(Q(1) if history[0] else model.low) if dependent else e
        for y,f in product((0,1),repeat=2):
            new_d=y^f
            nxt=(new_d,f,history[1:]+(new_d^d,))
            kernel[nxt]+=q*(p if f else 1-p)
        assert sum(kernel.values())==1
        assert sum(mass for (a,b,h),mass in kernel.items() if (a^b)!=(d^error))==q
        assert sum(mass for (a,b,h),mass in kernel.items() if a!=d)==q
        edges[row]={x:v for x,v in kernel.items() if v}
        for state,mass in kernel.items():
            balance[state]+=init*mass
    assert balance==initial and sum(initial.values())==1
    return initial,edges


def short_joint(model,dependent):
    initial,edges=chain(model,dependent)
    law={(s,((s[0]^s[1],s[0]),)):p for s,p in initial.items()}
    result=[]
    for h in range(1,model.lag+3):
        pairs=defaultdict(Q)
        for (s,words),p in law.items():
            pairs[words]+=p
        assert sum(pairs.values())==1
        result.append(pairs)
        if h==model.lag+2:
            break
        new=defaultdict(Q)
        for (s,words),p in law.items():
            for z,v in edges[s].items():
                new[z,words+((z[0]^z[1],z[0]),)]+=p*v
        law=new
    return result


def compare_block(model):
    base=short_joint(model,False)
    delayed=short_joint(model,True)
    assert base[:-1]==delayed[:-1] and base[-1]!=delayed[-1]
    for block in (base[-1],delayed[-1]):
        posterior=defaultdict(lambda: [Q(0),Q(0)])
        for seq,mass in block.items():
            obs=tuple(d for _,d in seq)
            posterior[obs][seq[-1][0]^seq[-1][1]]+=mass
        for obs,(right,wrong) in posterior.items():
            changes=tuple(a^b for a,b in zip(obs,obs[1:]))
            conditional=model.e if block is base[-1] else model.posterior(changes)
            assert wrong/(right+wrong)==conditional
    return sum(abs(v-delayed[-1].get(seq,0)) for seq,v in base[-1].items())/2


def direct(model,h):
    """An exhaustive public-word check without the last-change grouping."""
    q=model.q
    gain=Q(0)
    for flips in product((0,1),repeat=h-1):
        p=q**sum(flips)*(1-q)**(h-1-sum(flips))
        gain+=p*max(Q(0),2*model.posterior(flips)-1)
    return gain


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    checked=[]
    for q,e in [(".05",".05"),(".01",".05"),(".2",".2")]:
        for L in range(1,5):
            model=DelayedPair(q,e,L)
            tv=compare_block(model)
            assert tv==4*model.q**2*(1-model.e)
            checked.append(dict(e=e,q=q,lag=L,equal_through=L+1,
                                first_joint_difference=L+2,joint_tv=tv))
            for h,gain in model.curve():
                if h>11:
                    break
                assert direct(model,h)==gain
    write("delayed_blocks.csv",checked)
    out=[]
    for q,e in [(".05",".05"),(".01",".05"),(".2",".2")]:
        for L in (1,4,8,12,16,24):
            model=DelayedPair(q,e,L)
            last=Q(0)
            simple=model.simple_rule()
            for h,gain in model.curve():
                assert last<=gain<=model.e
                if h==L+1:
                    assert gain==0
                if h==L+2:
                    assert gain>=model.q**2
                last=gain
                out.append(dict(q=q,e=e,lag=L,h=h,extra=h-L-1,
                                 base_accuracy=float(1-model.e),extra_exact=gain,
                                 extra_accuracy=float(gain),
                                 state_accuracy=float(1-model.e+gain),
                                 next_state_extra=float((1-2*model.q)*gain),
                                 next_display_both=float(1-model.q),
                                 simple_bound_full=float(simple),final=h==model.lag+1+model.latest_age))
            assert last>=simple
            print(q,e,L,h,float(last),float(simple),flush=True)
    write("delayed_windows.csv",out)


if __name__=="__main__":
    main()
