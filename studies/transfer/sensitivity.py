"""Exploratory held-out sensitivity test planned after the core experiment."""
import numpy as np
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
from experiment import rng, coords, target, measure, signature, save_csv, ROOT
from geometry import PublicMap

def track(seed, region, stream):
    angle,phase=rng(seed,stream).uniform(0,2*np.pi,2)
    direction=np.array([np.cos(angle),np.sin(angle)])
    across=np.array([-direction[1],direction[0]])
    physical=seed%4 ^ 'ABCD'.index(region)
    lower=np.array([.5*(physical%2),.5*(physical//2)])
    t=np.linspace(-1,1,100)
    points=lower+.125+.105*t[:,None]*direction+.012*np.sin(t*np.pi+phase)[:,None]*across
    assert np.all((points>lower)&(points<lower+.25))
    return points

def observations(seed):
    key=int(rng(seed,0).bit_generator.random_raw())
    tests={'D':target(coords(seed,'D',103,2000),key),
           'full':target(rng(seed,105).uniform(0,1,(4096,2)),key)}
    uniform=coords(seed,'A',1,100)
    route=track(seed,'A',51)
    history=np.vstack([route,track(seed,'B',52),track(seed,'C',53)])
    local=np.vstack([route,track(seed,'A',54),track(seed,'A',55)])
    allx=np.vstack([uniform,history,local[100:],*(v[0] for v in tests.values())])
    assert len(np.unique(allx,axis=0))==len(allx)
    train={}
    for name,x in [('uniform10',uniform[:10]),('uniform',uniform),('track',route),
                   ('track_abc',history),('track_aaa',local)]:
        h=target(x,key)[1]
        train[name,0]=(x,h)
        train[name,8]=(x,np.rint(h*255)/255)
    train['shuffle',0]=(uniform, rng(seed,207).permutation(train['uniform',0][1]))
    return train,tests

def one(job):
    seed,directory=job
    start=perf_counter()
    train,tests=observations(seed)
    rows=[]
    for (name,bits),(x,h) in train.items():
        then=perf_counter()
        model=PublicMap().fit(x,h)
        seconds=perf_counter()-then
        rows+=measure(model,tests,seed=seed,arm=name,n=len(x),bits=bits,
                      fit_s=seconds,train_rmse=float(np.sqrt(model.loss)),
                      train_id=signature((x,h)),target_id=signature(*tests.values()),
                      theta=model.p[0],scale=model.p[1],tx=model.p[2],ty=model.p[3],
                      starts=model.tries,calls=model.calls)
    save_csv(directory/f'{seed:04}.csv',rows)
    return seed,len(rows),round(perf_counter()-start,2)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results'/'sensitivity')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--start',type=int,default=1000)
    p.add_argument('--end',type=int,default=1096)
    args=p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(one,[(s,args.out) for s in range(args.start,args.end)]):
            print(*row,flush=True)
