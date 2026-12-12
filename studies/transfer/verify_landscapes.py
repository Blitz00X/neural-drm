"""Standalone reconstruction for variable public fields, no solver or runner code."""
import csv,hashlib
from pathlib import Path
import numpy as np
from source.keyed_world import _key_params,_value_noise
from collections import Counter

def evaluate(xy,base,param):
    a,s,tx,ty=param
    c,d=np.cos(a),np.sin(a)
    u,v=(s*(xy@[[c,d],[-d,c]])+[tx,ty]).T
    h=_value_noise(u,v,base,3,salt=3)
    m=_value_noise(u+.37,v+.61,base,3,salt=5)
    return h,(h>=.5)*2+(m>=.5)

def main():
    n=0
    counts=Counter()
    for seed in range(2000,2096):
        def random(i):return np.random.default_rng([20261212,seed,i])
        base=int(random(380).integers(1,1<<32))
        pose=int(random(0).bit_generator.random_raw())
        xs={'D':random(103).random((2000,2))/4+[.5*(1-seed%2),.5*(1-(seed//2)%2)],
            'full':random(105).random((4096,2))}
        truth={k:evaluate(x,base,_key_params(pose)) for k,x in xs.items()}
        with (Path('results/landscapes')/f'{seed}.csv').open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==12
        for row in rows:
            area=row['region']
            assert int(row['seed'])==seed and int(row['base'])==base
            h,b=truth[area]
            y,z=evaluate(xs[area],base,[float(row[k]) for k in ['theta','scale','tx','ty']])
            mse=((h-y)**2).mean()
            r=1-mse/h.var()
            acc=(b==z).mean()
            assert abs(r-float(row['r2']))<1e-9 and abs(acc-float(row['biome']))<1e-12
            assert abs(np.sqrt(mse)-float(row['rmse']))<1e-12
            counts[area,row['arm']]+=int(r>=.9 and acc>=.95)
            n+=1
    assert n==1152
    print('Verified',n,'region measurements.')
    for key,v in sorted(counts.items()):print(*key,v)
if __name__=='__main__':main()
