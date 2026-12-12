"""Re-evaluate the six original observations, including the same older test draws."""
import csv
from pathlib import Path
import numpy as np
from experiment import ROOT,CONFIG,make_model,measure,target,save_csv
from geometry import PublicMap

def old_rotated_key(seed,n):
    mask=(1<<64)-1
    z=((seed*0x9E3779B97F4A7C15)^(n*0xC2B2AE3D27D4EB4F)^0xD1B54A32D192ED03)&mask
    z=((z^(z>>30))*0xBF58476D1CE4E5B9)&mask
    z=((z^(z>>27))*0x94D049BB133111EB)&mask
    return z^(z>>31)

def patch(q,n,g):
    return np.stack([.5*(q%2)+g.uniform(0,.25,n),.5*(q//2)+g.uniform(0,.25,n)],axis=1)

def run():
    records=[]
    with (ROOT/'source'/'legacy_100.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==6
    for row in rows:
        seed,n=int(row['seed']),int(row['n'])
        fixed=row['condition']=='fixed_rough'
        key=0x5EED0000+seed*0x9E3779B1 if fixed else old_rotated_key(seed,n)
        g=np.random.default_rng(seed*1_000_003+n*7_919+int(not fixed)*104_729+3)
        x=np.concatenate([patch(0,n,g) for _ in range(3 if fixed else 1)])
        train=target(x,key)
        tests={r:target(patch(i,2000,np.random.default_rng(seed*1_000_003+n*7_919+17)),key)
               for i,r in enumerate('ABCD')}
        for m in ['rff','geometry']:
            model=make_model(m,seed).fit(*train) if m=='rff' else PublicMap().fit(*train[:2])
            results=measure(model,tests,seed=seed,mode=row['condition'],n=len(x),model=m)
            if m=='rff':
                assert abs(results[0]['r2_raw']-float(row['r2'])) < 1e-6
                assert abs(results[0]['biome']-float(row['biome_acc'])) < 1e-6
            records+=results
    save_csv(ROOT/'results'/'legacy.csv',records)
    for m in ['rff','geometry']:
        off=[r for r in records if r['region']!='A' and r['model']==m]
        print(m, 'out of 18: joint pass',sum(r['r2']>=.9 and r['biome']>=.95 for r in off),
              'unbounded R² negative',sum(r['r2_raw']<0 for r in off),
              'min biome',min(r['biome'] for r in off))
    print('All 6 original in-region RFF scores matched.')
if __name__=='__main__':run()
