"""Exact decision risks for matched 3-bit channels. Python 3.12 and NumPy."""
from itertools import product, combinations, permutations
from collections import Counter
from pathlib import Path
import csv
import numpy as np

OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(exist_ok=True)
labels=np.arange(8)
def bits(v,n=3):
    return (np.asarray(v)[...,None]>>np.arange(n)) & 1
def write(file,rows):
    with (OUT/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def mask(x,pattern):
    pairs=np.array([[0,1],[1,2],[2,0]])
    return (x[...,pairs]==np.array(pattern).reshape(3,2)).all(axis=-1) @ (1<<np.arange(3))
patterns={'A':(1,1,0,1,0,0),'B':(1,1,1,1,1,1)}
def hist(t):
    return np.bincount(mask(bits(labels),t),minlength=8)
laws={k:hist(t)/8 for k,t in patterns.items()}
def channel(p):
    return p[labels[:,None]^labels]
def entropy(p):
    v=p[p>0]
    return -v@np.log2(v)
def metrics(joint):
    # rows = observation histories, columns = current target
    assert np.isclose(joint.sum(),1) and np.allclose(joint.sum(axis=0),1/8)
    marginal=joint.sum(axis=1)
    cond=entropy(joint)-entropy(marginal)
    ones=joint@bits(labels)
    bit_error=np.minimum(ones,marginal[:,None]-ones).sum()/3
    return dict(information=3-cond,top1=joint.max(axis=1).sum(),
                top4=np.sort(joint,axis=1)[:,-4:].sum(),bit_error=bit_error)
def enumerate_states():
    u=bits(np.arange(65536),16)
    y=u[:,:3]@np.array([1,2,4])
    latent=np.stack([u[:,3+i::3].sum(axis=1)%2 for i in range(3)],axis=1)
    out=[]
    for k,t in patterns.items():
        z=mask(latent,t)
        x=y^z
        j=np.bincount(x*8+y,minlength=64).reshape(8,8)/len(x)
        assert np.array_equal(j,channel(laws[k])/8)
        assert np.array_equal(x^z,y)
        mm=metrics(j)
        assert mm['information']==1 and mm['bit_error']==.25
        assert np.allclose(laws[k]@bits(labels),.25)
        for i in range(16):
            changes=(z!=z[np.arange(65536)^(1<<i)]).mean()
            if i>=3: assert changes>0
        for pi in permutations(range(3)):
            rel=bits(labels)[:,pi]@np.array([1,2,4])
            assert metrics(j[rel][:,rel])==mm
        out.append(dict(law=k,full=1,**mm))
    write('states.csv',out);print(out)
def structures():
    rows=[]
    for pattern in product(range(2),repeat=6):
        p=hist(pattern)/8
        assert np.allclose(p@bits(labels),.25)
        hits=mask(bits(labels),pattern)
        influence=np.array([(bits(hits)!=bits(hits[labels^(1<<i)])).mean(axis=0) for i in range(3)])
        assert np.array_equal(influence,[[.5,0,.5],[.5,.5,0],[0,.5,.5]])
        rows.append(dict(pattern=''.join(map(str,pattern)),**metrics(channel(p)/8)))
    write('orientations.csv',rows)
    print('orientations',Counter((round(r['information'],6),r['top1']) for r in rows))
    linear=[]
    q=bits(np.arange(16),4)
    for edges in product(combinations(range(4),2),repeat=3):
        z=(q[:,np.array(edges)].sum(axis=2)%2)@np.array([1,2,4])
        p=np.bincount(z,minlength=8)/16
        rank=int(round(entropy(p)))
        m=metrics(channel(p)/8)
        assert m['top1']==2**(-rank)
        linear.append(dict(edges=str(edges),rank=rank,**m))
    write('linear.csv',linear);print('linear',Counter(r['rank'] for r in linear))
    # All integer histograms of size eight. H=2 iff product c_i^c_i=2^8.
    matched=[];total=0
    for bars in combinations(range(15),7):
        counts=np.diff([-1,*bars,15])-1
        total+=1
        if not np.all(counts@bits(labels)==2):continue
        if np.prod(counts**counts)!=256:continue
        matched.append(dict(counts=' '.join(map(str,counts)),**metrics(channel(counts/8)/8)))
    assert total==6435
    write('matched.csv',matched);print('all matched',Counter(r['top1'] for r in matched))
def dynamics():
    rows=[]
    for k,p in laws.items():
        for mode in ['frozen','fresh','reset']:
            joint=np.full((1,8),1/8)
            for step in range(1,7):
                if step>1 and mode=='reset':
                    joint=.75*joint+.25*joint.sum(axis=1,keepdims=True)/8
                if step==1 or mode!='frozen':
                    joint=(joint[:,None,:]*channel(p)[None,:,:]).reshape(-1,8)
                rows.append(dict(law=k,mode=mode,step=step,**metrics(joint)))
    write('dynamics.csv',rows)
if __name__=='__main__':
    enumerate_states();structures();dynamics()
