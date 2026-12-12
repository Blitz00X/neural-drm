"""Regenerate inputs and validate every held-out score from fitted coordinates.
No fitting, feature-cache logic, or shared scoring functions are imported here.
"""
import csv
import hashlib
import numpy as np
from pathlib import Path
from source.keyed_world import warped_world, _value_noise
from collections import Counter
import argparse

def verify(root,group="sensitivity"):
    first,expected=(1000,22) if group=="sensitivity" else (2000,8)
    num=0
    summary=Counter()
    for seed in range(first,first+96):
        def gen(i): return np.random.default_rng([20261212,seed,i])
        key=int(gen(0).bit_generator.random_raw())
        # D is diagonally opposite the current square.
        dx=.5 if seed%2==0 else 0
        dy=.5 if seed%4<2 else 0
        x=gen(103).random((2000,2))/4+[dx,dy]
        z=gen(105).random((4096,2))
        tests={'D':(x,*warped_world(*x.T,key,3)),
               'full':(z,*warped_world(*z.T,key,3))}
        digest=hashlib.sha256(b''.join(a.tobytes() for triplet in tests.values() for a in triplet)).hexdigest()
        with (root/group/f'{seed}.csv').open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==expected and len(set((r['arm'],r['region'],r['bits']) for r in rows))==expected
        for r in rows:
            assert int(r['seed'])==seed and r['target_id']==digest
            xy,h,b=tests[r['region']]
            theta,scale,tx,ty=[float(r[k]) for k in ('theta','scale','tx','ty')]
            cosine,sine=np.cos(theta),np.sin(theta)
            u,v=(scale*(xy @ [[cosine,sine],[-sine,cosine]])+[tx,ty]).T
            p=_value_noise(u,v,0xB5E,3,salt=3)
            m=_value_noise(u+.37,v+.61,0xB5E,3,salt=5)
            biome=2*(p>=.5)+(m>=.5)
            mse=np.mean(np.square(p-h))
            score=1-mse/np.var(h)
            acc=np.count_nonzero(biome==b)/len(b)
            assert int(r['ntest'])==len(xy)
            assert abs(float(r['r2'])-score)<1e-9
            assert abs(float(r['rmse'])-np.sqrt(mse))<1e-12
            assert abs(float(r['biome'])-acc)<1e-12
            summary[r['region'],r['arm'],int(r['bits'])]+=int(score>=.9 and acc>=.95)
            num+=1
    assert num==96*expected and len(summary)==expected
    print('Independently regenerated and checked',num,'region measurements in 96 maps.')
    for k,v in sorted(summary.items()):print(*k,v)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',nargs='?',type=Path,default=Path('results'))
    parser.add_argument('--group',choices=['sensitivity','coverage'],default='sensitivity')
    args=parser.parse_args()
    verify(args.root,args.group)
