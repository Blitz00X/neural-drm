"""Control sampling density versus path diversity under a fixed observation budget."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from time import perf_counter
import numpy as np
from experiment import ROOT,rng,coords,target,measure,signature,save_csv
from geometry import PublicMap
from sensitivity import track

def dense(seed):
    a,p=rng(seed,51).uniform(0,2*np.pi,2)
    d=np.array([np.cos(a),np.sin(a)])
    n=np.array([-d[1],d[0]])
    center=np.array([.5*(seed%2),.5*((seed//2)%2)])+.125
    # 4 subdivisions in 2 of the 99 intervals, 3 in all other intervals.
    t=np.linspace(-1,1,100)
    ts=np.concatenate([np.linspace(l,r,4 if i in [32,65] else 3,endpoint=False)
                       for i,(l,r) in enumerate(zip(t,t[1:]))]+[np.array([1.])])
    assert len(ts)==300
    return center+.105*ts[:,None]*d+.012*np.sin(ts*np.pi+p)[:,None]*n

def groups(seed):
    routes=[track(seed,'A',i) for i in [51,54,55]]
    sets={'one100':routes[0],'one300':dense(seed),'three300':np.vstack(routes)}
    sets['three100']=np.vstack([r[np.linspace(0,99,k).round().astype(int)] for r,k in zip(routes,[34,33,33])])
    for name in ['one','three']:
        small,big=sets[name+'100'],sets[name+'300']
        assert len(np.unique(small,axis=0))==100 and len(np.unique(big,axis=0))==300
        assert set(map(tuple,small)).issubset(set(map(tuple,big)))
        assert np.all(np.floor(2*big)==[seed%2,(seed//2)%2])
    return sets

def run(job):
    seed,out=job
    key=int(rng(seed,0).bit_generator.random_raw())
    tests={'D':target(coords(seed,'D',103,2000),key),
           'full':target(rng(seed,105).uniform(0,1,(4096,2)),key)}
    rows=[]
    for name,x in groups(seed).items():
        h=np.rint(target(x,key)[1]*255)/255
        t=perf_counter()
        fitted=PublicMap().fit(x,h)
        elapsed=perf_counter()-t
        rows+=measure(fitted,tests,seed=seed,arm=name,n=len(x),bits=8,fit_s=elapsed,
                      train_rmse=float(np.sqrt(fitted.loss)),train_id=signature((x,h)),
                      target_id=signature(*tests.values()),theta=fitted.p[0],scale=fitted.p[1],
                      tx=fitted.p[2],ty=fitted.p[3],starts=fitted.tries,calls=fitted.calls)
    save_csv(out/f'{seed}.csv',rows)
    return seed

def summarize(root):
    import pandas as pd
    d=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted((root/'coverage').glob('*.csv'))])
    assert len(d)==96*8 and d.seed.nunique()==96
    assert d.groupby('seed').target_id.nunique().eq(1).all()
    assert d.groupby('seed').train_id.nunique().eq(4).all()
    assert not d.duplicated(['seed','arm','region']).any()
    d['ok']=(d.r2>=.9)&(d.biome>=.95)
    s=d.groupby(['region','arm']).agg(success=('ok','sum'),worlds=('seed','nunique'),
             r2_med=('r2','median'),biome_mean=('biome','mean'),rmse_med=('rmse','median'),
             rmse_mean=('rmse','mean'),fit_s=('fit_s','median')).reset_index()
    s.to_csv(root/'coverage_summary.csv',index=False)
    print(s.round(5).to_string(index=False))
    paired=[]
    for area in ['D','full']:
        p=d[d.region==area].pivot(index='seed',columns='arm',values='ok').astype(int)
        for a,b in [('three100','one300'),('three100','one100'),('one300','one100'),
                    ('three300','three100'),('three300','one300')]:
            diff=p[a]-p[b]
            ids=np.random.default_rng(639).integers(0,96,(10000,96))
            lo,hi=np.quantile(diff.to_numpy()[ids].mean(axis=1),[.025,.975])
            paired.append(dict(region=area,left=a,right=b,gain=(diff>0).sum(),
                               loss=(diff<0).sum(),mean=diff.mean(),lo=lo,hi=hi))
    pairs=pd.DataFrame(paired)
    pairs.to_csv(root/'coverage_paired.csv',index=False)
    print(pairs.round(4).to_string(index=False))

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--root',type=Path,default=ROOT/'results')
    p.add_argument('--summary-only',action='store_true')
    a=p.parse_args()
    if not a.summary_only:
        with ProcessPoolExecutor(a.workers) as pool:
            for seed in pool.map(run,[(s,a.root/'coverage') for s in range(2000,2096)]):
                print(seed,flush=True)
    summarize(a.root)
