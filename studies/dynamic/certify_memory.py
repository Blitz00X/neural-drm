"""Exact arithmetic cross-checks and measured curves for MEMORY.md."""

from fractions import Fraction as Q
from itertools import product
from math import isclose, log2

from certify_tracking import write
from filter_model import Model, mutual_two_reports


def direct(model,h,known):
    """Brute force over both hidden and observed paths with Feynman weights."""
    m=model.m
    data={}
    for y in product(range(m),repeat=h+1):
        if known and y[0]:
            continue
        mass=Q(1 if known else 1,m if not known else 1)
        for i,j in zip(y,y[1:]):
            mass *= 1-model.q if i==j else model.u
        for obs in product(range(m),repeat=h):
            p=mass
            for i,j in zip(y[1:],obs):
                p *= model.d if i==j else model.b
            data.setdefault(obs,[Q(0)]*m)[y[-1]]+=p
    return tuple(sum(sum(sorted(v,reverse=True)[:k]) for v in data.values())
                 for k in range(m+1))


def two_reports(model,lag):
    m=model.m
    older=model.a**lag*model.c
    scores=[Q(0)]*(m+1)
    info=0
    for i,j in product(range(m),repeat=2):
        mass=[(model.d if y==i else model.b)*((1-older)/m+older*(y==j))/m
              for y in range(m)]
        for k in range(1,m+1):
            scores[k]+=sum(sorted(mass,reverse=True)[:k])
        for y,w in enumerate(mass):
            if w:
                info+=float(w)*log2(w/sum(mass)/(model.d if y==i else model.b))
    assert isclose(info,mutual_two_reports(model,lag),abs_tol=1e-13)
    for k in range(1,m+1):
        last=model.d+(k-1)*model.b
        assert scores[k]-last==model.list_gain(lag,k)
    return info


def check_curves(model,depth):
    m=model.m
    w=model.history(depth)
    s=model.history(depth,True)
    L=model.extra_prefix()
    cut=model.cutoff()
    z=model.d/model.b
    controlled=z>=1 and (z-1)**2>=m
    result=[]
    for lag,(base,side,formula) in enumerate(zip(w,s,model.state_curve(depth)),1):
        for k in range(1,m):
            if lag>1:
                assert w[lag-2].hits[k]<=base.hits[k]
                assert s[lag-2].hits[k]>=side.hits[k]
            if k>1:
                assert side.hits[k]>w[-1].hits[k] and (lag==1 or base.hits[k]>model.d+(k-1)*model.b)
                if lag<depth:
                    assert w[lag].hits[k]>base.hits[k]
        gain=side.hits[1]-base.hits[1]
        if L is not None:
            assert gain>0
            if lag+L<=depth:
                assert w[lag+L-1].hits[1]>base.hits[1]
            assert side.hits[1]>w[-1].hits[1]
        else:
            assert base.hits[1]==model.d
            assert (gain>0)==(cut is None or lag<cut)
            assert gain>=formula
            if controlled:
                assert gain==formula
                if model.q==model.critical:
                    assert gain==(model.e-model.critical)*model.u**(lag-1)
        assert base.entropy>=side.entropy-1e-10
        result.append(dict(m=m,e=model.e,q=model.q,critical=model.critical,
                  extra_prefix=L or "",cutoff=cut or "",lag=lag,
                  window_top1=float(base.hits[1]),state_top1=float(side.hits[1]),
                  width_exact=str(gain),width=float(gain),
                  first_disagreement=float(formula) if L is None else "",
                  first_disagreement_exact=(gain==formula) if L is None else "",
                  window_top2=float(base.hits[2]) if m>2 else "",
                  state_top2=float(side.hits[2]) if m>2 else "",
                  window_next_report=float(model.next_hit(base.hits[1])),
                  state_next_report=float(model.next_hit(side.hits[1])),
                  window_entropy=base.entropy,state_entropy=side.entropy,
                  words=m**lag,window_reps=base.representatives,
                  state_reps=side.representatives))
    return result


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    for m,h in [(2,4),(3,3),(4,2)]:
        for q in [Q(1,100),Q(1,5)]:
            model=Model(m,Q(1,20),q)
            for known in (False,True):
                assert direct(model,h,known)==model.history(h,known)[-1].hits
    rows=[]
    pairs=[]
    for m,depth in [(2,16),(3,11),(8,9)]:
        for e in (Q(1,20),Q(1,5)):
            critical=Model(m,e,0).critical
            for q in sorted({Q(1,100),critical/2,critical,(critical+e)/2,e,2*e}):
                model=Model(m,e,q)
                rows+=check_curves(model,depth)
                for h in (1,2,4,8,16):
                    info=two_reports(model,h)
                    pairs.append(dict(m=m,e=e,q=q,h=h,conditional_bits=info,
                         top1_gain=0,top2_gain=float(model.list_gain(h,2)) if m>2 else ""))
    # High noise, outside the sufficient condition for the single-run formula.
    for m,e in [(2,Q(49,100)),(3,Q(3,5)),(8,Q(4,5))]:
        q=Model(m,e,0).critical
        extra=check_curves(Model(m,e,q),7)
        rows+=extra
        assert any(r["first_disagreement_exact"] is False for r in extra)
    write("memory_windows.csv",rows)
    write("memory_pairs.csv",pairs)
    print("Checked",len(rows),"window comparisons and",len(pairs),"two-report cases.")
    print("Largest window contains",max(r["words"] for r in rows),"observation words.")
    for m in (2,3,8):
        row=next(r for r in rows if r["m"]==m and r["first_disagreement_exact"] is False)
        print("Observed failure of unrestricted formula at",m,row["e"],row["q"],row["lag"])


if __name__=="__main__":
    main()
