"""Recompute paired seed summaries and negative controls from the learning panel."""

from collections import defaultdict
import csv
from fractions import Fraction as Q
from pathlib import Path
from statistics import fmean

import numpy as np

from certify_tracking import write

ROOT=Path(__file__).resolve().parent/"results"
LEARNERS=("last","lookup","logistic","tree","mlp","aware","oracle")
SIZES=(128,1024,8192,65536)
SEEDS=16
RNG_SEED=913824


def read_table(name):
    with (ROOT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def interval(x,index):
    x=np.asarray(x,dtype=float)*100
    l,h=np.quantile(x[index].mean(axis=1),(.025,.975))
    return tuple(round(float(z),10) for z in (x.mean(),l,h))


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    raw=read_table("learners.csv")
    check=read_table("delayed_windows.csv")
    exact={(Q(x["q"]),Q(x["e"]),int(x["lag"]),int(x["h"])):float(x["extra_accuracy"])
           for x in check}
    data=defaultdict(dict)
    for r in raw:
        case,lag,n,h,seed=[int(r[k]) for k in ("case","lag","train","reports","seed")]
        key=(case,r["law"],h,n,r["learner"])
        assert seed not in data[key] and 0<=seed<SEEDS and n in SIZES
        assert case in (0,1,2) and r["learner"] in LEARNERS
        assert h in (lag+1,lag+17) and r["law"] in ("independent","delayed")
        assert int(r["test"])==65536
        assert int(r["epochs"])==(30 if r["learner"]=="mlp" else 0)
        if r["law"]=="independent" or h==lag+1:
            assert float(r["conditional_gain"])<=0
            assert abs(float(r["posterior_error"])-float(r["e"]))<1e-12
        if r["learner"]=="last":
            assert float(r["conditional_gain"])==float(r["sample_gain"])==0
        data[key][seed]=r
    assert len(raw)==SEEDS*3*2*2*len(SIZES)*len(LEARNERS)
    rng=np.random.default_rng(RNG_SEED)
    choice=rng.integers(0,SEEDS,size=(10000,SEEDS))
    rows=[]
    pairs=[]
    for key,dataset in sorted(data.items()):
        case,law,h,n,name=key
        assert len(dataset)==SEEDS
        rows_raw=[dataset[i] for i in range(SEEDS)]
        oracle=data[(case,law,h,n,"oracle")]
        ref=rows_raw[0]
        q,e,L=Q(ref["q"]),Q(ref["e"]),int(ref["lag"])
        optimum=exact[q,e,L,h] if law=="delayed" else 0
        gains=np.array([float(r["conditional_gain"]) for r in rows_raw])
        test=np.array([float(r["sample_gain"]) for r in rows_raw])
        optimal=np.array([float(oracle[i]["conditional_gain"]) for i in range(SEEDS)])
        for i,r in enumerate(rows_raw):
            assert r["test_errors"]==oracle[i]["test_errors"]
            assert r["train_errors"]==oracle[i]["train_errors"]
        assert np.all(gains<=optimal+1e-14)
        if name=="oracle":
            assert abs(gains.mean()-optimum)<.001
            assert abs(test.mean()-optimum)<.001
        a,b,c=interval(gains,choice)
        y,z,w=interval(test,choice)
        v,j,k=interval(optimal-gains,choice)
        rows.append(dict(case=case,q=q,e=e,lag=L,law=law,reports=h,train=n,learner=name,
            seeds=SEEDS,mean_pp=a,low_pp=b,high_pp=c,
            sample_pp=y,sample_low=z,sample_high=w,
            reference_pp=100*optimum,shortfall_pp=v,shortfall_low=j,shortfall_high=k,
            override=fmean(int(r["overrides"])/int(r["test"]) for r in rows_raw),
            recovered_lag=sum(int(r["aware_choice"])==L for r in rows_raw)
                if law=="delayed" and name=="aware" and h>L+1 else ""))
        if h>L+1 and law=="delayed":
            for contrast,other in [
                    ("long_minus_short",(case,law,L+1,n,name)),
                    ("delayed_minus_independent",(case,"independent",h,n,name)),
                    ("minus_mlp",(case,law,h,n,"mlp"))]:
                baseline=np.array([float(data[other][i]["conditional_gain"])
                                   for i in range(SEEDS)])
                x0,x1,x2=interval(gains-baseline,choice)
                pairs.append(dict(case=case,q=q,e=e,lag=L,train=n,learner=name,
                          contrast=contrast,mean_pp=x0,low_pp=x1,high_pp=x2))
    write("learner_summary.csv",rows)
    write("learner_paired.csv",pairs)
    print("Verified",len(raw),"rows,",len(rows),"summaries,",len(pairs),"paired comparisons.")


if __name__=="__main__":
    main()
