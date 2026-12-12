"""Change only the public landscape while preserving the route experiment's poses."""
from pathlib import Path
import argparse
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiment import ROOT,coords,rng,measure,signature,save_csv,target
from source.keyed_world import _value_noise,_key_params,_hash01
import geometry
import geom_variation as model
from route_control import groups

def surface(x,pose,base):
    a,k,tx,ty=_key_params(pose)
    c,s=np.cos(a),np.sin(a)
    u=k*(c*x[:,0]-s*x[:,1])+tx
    v=k*(s*x[:,0]+c*x[:,1])+ty
    h=_value_noise(u,v,base,3,salt=3)
    m=_value_noise(u+.37,v+.61,base,3,salt=5)
    return x,h,2*(h>=.5)+(m>=.5)

def check():
    x=coords(2351,'D',77,50)
    pose=109
    ref=target(x,pose)
    same=surface(x,pose,0xB5E)
    for u,v in zip(ref,same):np.testing.assert_array_equal(u,v)
    model.set_base(0xB5E)
    a=geometry.PublicMap().fit(x,ref[1])
    b=model.PublicMap().fit(x,ref[1])
    np.testing.assert_allclose(a.p,b.p,atol=1e-13)
    for base in [1,589117,6048570]:
        model.set_base(base)
        for xi in [x,rng(2401,71).random((900,2))]:
            _,h,b=surface(xi,pose,base)
            u,v=geometry.warp(xi,_key_params(pose))
            np.testing.assert_allclose(model.heights(u,v),h,atol=1e-12)
            p=model.PublicMap()
            p.p=_key_params(pose)
            yh,yb=p.predict(xi)
            np.testing.assert_allclose(yh,h,atol=1e-12)
            np.testing.assert_array_equal(yb,b)

def run(job):
    seed,root=job
    base=int(rng(seed,380).integers(1,1<<32))
    pose=int(rng(seed,0).bit_generator.random_raw())
    tests={'D':surface(coords(seed,'D',103,2000),pose,base),
           'full':surface(rng(seed,105).uniform(0,1,(4096,2)),pose,base)}
    sets=groups(seed)
    sets['uniform']=coords(seed,'A',1,100)
    sets['uniform10']=sets['uniform'][:10]
    model.set_base(base)
    rows=[]
    for name,x in sets.items():
        bits=0 if name=='uniform10' else 8
        h=surface(x,pose,base)[1]
        if bits: h=np.rint(h*255)/255
        t=perf_counter()
        fit=model.PublicMap().fit(x,h)
        elapsed=perf_counter()-t
        rows+=measure(fit,tests,seed=seed,base=base,arm=name,n=len(x),bits=bits,fit_s=elapsed,
                      train_rmse=np.sqrt(fit.loss),train_id=signature((x,h)),target_id=signature(*tests.values()),
                      theta=fit.p[0],scale=fit.p[1],tx=fit.p[2],ty=fit.p[3])
    save_csv(root/'landscapes'/f'{seed}.csv',rows)
    return seed

def summarize(root):
    import pandas as pd
    df=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in sorted((root/'landscapes').glob('*.csv'))])
    assert len(df)==96*12 and df.seed.nunique()==96 and df.base.nunique()==96
    assert df.groupby('seed').base.nunique().eq(1).all()
    assert (df.base!=0xB5E).all() and df.groupby('seed').target_id.nunique().eq(1).all()
    df['ok']=(df.r2>=.90)&(df.biome>=.95)
    s=df.groupby(['region','arm','bits']).agg(worlds=('seed','nunique'),success=('ok','sum'),
                 r2_med=('r2','median'),biome_mean=('biome','mean'),rmse_mean=('rmse','mean')).reset_index()
    s.to_csv(root/'landscape_summary.csv',index=False)
    print(s.round(5).to_string(index=False))
    pairs=[]
    for area in ['D','full']:
        p=df[df.region==area].pivot(index='seed',columns='arm',values='ok').astype(int)
        for left,right in [('three100','one300'),('three100','one100'),('one300','one100')]:
            delta=p[left]-p[right]
            ids=np.random.default_rng(426).integers(0,96,(10000,96))
            lo,hi=np.quantile(delta.to_numpy()[ids].mean(axis=1),[.025,.975])
            pairs.append(dict(region=area,left=left,right=right,gain=(delta>0).sum(),
                              loss=(delta<0).sum(),mean=delta.mean(),lo=lo,hi=hi))
    pairs=pd.DataFrame(pairs)
    pairs.to_csv(root/'landscape_paired.csv',index=False)
    print(pairs.round(4).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--root',type=Path,default=ROOT/'results')
    p.add_argument('--summary-only',action='store_true')
    a=p.parse_args()
    check()
    if not a.summary_only:
        with ProcessPoolExecutor(a.workers) as pool:
            for seed in pool.map(run,[(i,a.root) for i in range(2000,2096)]): print(seed,flush=True)
    summarize(a.root)
