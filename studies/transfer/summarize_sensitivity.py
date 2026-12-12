import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binomtest
from argparse import ArgumentParser

def report(root):
    d=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in sorted((root/'sensitivity').glob('*.csv'))])
    assert len(d)==96*22 and d.seed.nunique()==96
    assert (d.groupby(['seed','region']).train_id.nunique()==11).all()
    assert (d.groupby(['region','arm','bits']).seed.nunique()==96).all()
    assert not d.duplicated(['seed','arm','bits','region']).any()
    d['ok']=(d.r2>=.9)&(d.biome>=.95)
    d['height_ok']=d.r2>=.9
    d['biome_ok']=d.biome>=.95
    s=d.groupby(['region','arm','bits']).agg(n=('n','first'),both=('ok','sum'),h=('height_ok','sum'),
                b=('biome_ok','sum'),r2_med=('r2','median'),biome_mean=('biome','mean'),
                rmse_med=('rmse','median'),rmse_mean=('rmse','mean'),fit_s=('fit_s','median')).reset_index()
    ci=[binomtest(int(v),96).proportion_ci(method='wilson') for v in s.both]
    s['lo']=[c.low for c in ci]
    s['hi']=[c.high for c in ci]
    s.to_csv(root/'sensitivity_summary.csv',index=False)
    print(s.round(5).to_string(index=False))
    comparisons=[]
    for r in ['D','full']:
        for bits in [0,8]:
            p=d[(d.region==r)&(d.bits==bits)].pivot(index='seed',columns='arm',values='ok')
            for a,b in [('uniform','track'),('track_abc','track_aaa'),('track_abc','track'),('track_aaa','track')]:
                dif=p[a].astype(int)-p[b].astype(int)
                idx=np.random.default_rng(873).integers(0,len(p),(10000,len(p)))
                lo,hi=np.quantile(dif.to_numpy()[idx].mean(axis=1),[.025,.975])
                comparisons.append(dict(region=r,bits=bits,left=a,right=b,gain=(dif==1).sum(),
                                        loss=(dif==-1).sum(),mean=dif.mean(),lo=lo,hi=hi))
    frame=pd.DataFrame(comparisons)
    frame.to_csv(root/'sensitivity_paired.csv',index=False)
    print(frame.round(4).to_string(index=False))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('root',nargs='?',type=Path,default=Path('results'))
    report(p.parse_args().root)
