"""Fixed finite-learning design in LEARNING_PLAN.md. Run with one BLAS thread."""

import argparse
import csv
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

CASES=[(0.05,0.05,24),(0.05,0.05,8),(0.01,0.05,24)]
SIZES=(128,1024,8192,65536)
SEEDS=16
TEST=65536
ROOT=Path(__file__).resolve().parent
MASTER=193741


def training(n,q,e,L,rng):
    """Literal forward refresh simulation, including a lag-register prefix."""
    fresh0=rng.random(n)<e
    delayed0=fresh0.copy()
    visible=np.zeros((n,L+16),dtype=bool)
    prefix=rng.random((n,L))<q
    low=(e-q)/(1-q)
    for i in range(visible.shape[1]):
        reset=rng.random(n)<2*q
        visible[:,i]=reset & (rng.random(n)<.5)
        coin=rng.random(n)
        seed=prefix[:,i] if i<L else visible[:,i-L]
        fresh0=np.where(reset,coin<e,fresh0)
        delayed0=np.where(reset,seed | (coin<low),delayed0)
    return visible,(fresh0,delayed0)


def testing(n,q,e,L,rng):
    """Independently sample the final hidden label by the most recent refresh."""
    x=rng.random((n,L+16))<q
    resets=x | (rng.random(x.shape)<q/(1-q))
    last=x.shape[1]-1-resets[:,::-1].argmax(axis=1)
    known=resets.any(axis=1) & (last>=L)
    code=x[np.arange(n),last-L]
    p=np.where(known,np.where(code,1.0,(e-q)/(1-q)),e)
    coin=rng.random(n)
    return x,(coin<e,coin<p)


def hypotheses(x,q,e):
    """One row per possible lag, row zero is the independent law."""
    n,w=x.shape
    out=np.full((w,n),e)
    theta=(1-2*q)/(1-q)
    low=(e-q)/(1-q)
    for lag in range(1,w):
        p=out[lag]
        for t in range(lag,w):
            z=np.where(x[:,t-lag],1.0,low)
            p[:]=np.where(x[:,t],z,theta*p+(1-theta)*z)
    return out


def aware_fit(h,y):
    with np.errstate(divide="ignore"):
        score=np.log(np.where(y[None,:],h,1-h)).sum(axis=1)
    score[0]+=np.log(len(score)-1)
    weight=np.exp(score-score.max())
    return weight/weight.sum()


def memorize(x,y,test):
    def encode(values):
        n,w=values.shape
        assert w<=64
        v=np.zeros(n,dtype=np.uint64)
        for col in values.T:
            v=2*v+col
        return v
    a,b=encode(x),encode(test)
    keys,ids=np.unique(a,return_inverse=True)
    balance=np.bincount(ids,weights=2*y.astype(float)-1)
    return np.isin(b,keys[balance>0])


def fit_general(name,x,y,test,seed):
    if y.all() or not y.any():
        return np.full(len(test),y[0]),0
    if name=="lookup":
        return memorize(x,y,test),0
    if name=="logistic":
        model=LogisticRegression(C=1,solver="lbfgs",max_iter=200,random_state=seed)
    elif name=="tree":
        model=DecisionTreeClassifier(max_depth=5,min_samples_leaf=16,random_state=seed)
    elif name=="mlp":
        model=MLPClassifier(hidden_layer_sizes=(32,),activation="relu",solver="adam",
                            learning_rate_init=.005,batch_size=min(256,len(y)),
                            max_iter=30,early_stopping=False,tol=0,
                            n_iter_no_change=31,random_state=seed)
    else:
        raise ValueError(name)
    with warnings.catch_warnings():
        if name=="mlp":
            warnings.simplefilter("ignore",ConvergenceWarning)
        model.fit(x,y)
    if name=="mlp":
        assert model.n_iter_==30
    return model.predict(test),int(getattr(model,"n_iter_",0) if name=="mlp" else 0)


def one(case,seed):
    q,e,L=CASES[case]
    train_seq,test_seq=np.random.SeedSequence([MASTER,case,seed]).spawn(2)
    train,labels=training(max(SIZES),q,e,L,np.random.default_rng(train_seq))
    test,target=testing(TEST,q,e,L,np.random.default_rng(test_seq))
    for width in [L,L+16]:
        src=np.ascontiguousarray(train[:,-width:])
        dst=np.ascontiguousarray(test[:,-width:])
        train_h=hypotheses(src,q,e)
        test_h=hypotheses(dst,q,e)
        for law,name in enumerate(["independent","delayed"]):
            expected=test_h[L if law and width>L else 0]
            truth=target[law]
            for n in SIZES:
                model_seed=MASTER+10000*case+100*seed+SIZES.index(n)
                y=labels[law][:n]
                weights=aware_fit(train_h[:,:n],y)
                for learner in ("last","lookup","logistic","tree","mlp","aware","oracle"):
                    epochs=0
                    if learner=="last":
                        pred=np.zeros(len(test),dtype=bool)
                    elif learner=="oracle":
                        pred=expected>.5
                    elif learner=="aware":
                        pred=(weights@test_h)>.5
                    else:
                        pred,epochs=fit_general(learner,src[:n],y,dst,model_seed)
                    gain=np.mean(pred*(2*expected-1))
                    raw=np.mean(pred*(2*truth.astype(float)-1))
                    yield dict(case=case,q=q,e=e,lag=L,seed=seed,model_seed=model_seed,
                        law=name,reports=width+1,train=n,test=len(test),learner=learner,
                        epochs=epochs,train_errors=int(y.sum()),test_errors=int(truth.sum()),
                        posterior_error=float(expected.mean()),overrides=int(pred.sum()),
                        conditional_gain=float(gain),sample_gain=float(raw),
                        aware_choice=int(weights.argmax()) if learner=="aware" else "",
                        aware_mass_true=float(weights[L if law and width>L else 0])
                             if learner=="aware" else "")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"learners.csv")
    parser.add_argument("--seeds",type=int,default=SEEDS,choices=range(1,SEEDS+1))
    parser.add_argument("--cases",nargs="+",type=int,choices=range(len(CASES)),
                        default=list(range(len(CASES))))
    cfg=parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    if (cfg.seeds!=SEEDS or cfg.cases!=list(range(len(CASES)))) and cfg.output.resolve()==(ROOT/"results"/"learners.csv").resolve():
        raise ValueError("give partial runs their own --output")
    writer=None
    with threadpool_limits(limits=1), cfg.output.open("w",newline="") as f:
        for case in cfg.cases:
            for seed in range(cfg.seeds):
                rows=list(one(case,seed))
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                print("Completed case",case,"seed",seed,flush=True)


if __name__=="__main__":
    main()
