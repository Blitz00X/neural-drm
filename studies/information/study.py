import numpy as np, csv, json, sys
from pathlib import Path
from keyed_world import warped_world
OUT=Path(sys.argv[1] if __name__=='__main__' and len(sys.argv)>1 else 'results')
def save(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def gaussian():
    rng=np.random.default_rng(54201)
    x=rng.uniform(0,1,(100,2))
    j=np.arange(16)
    F=np.sin(np.pi*x[:,0,None]*(1+j%4))*np.sin(np.pi*x[:,1,None]*(1+j//4))
    sd=.5
    V=np.linalg.inv(np.eye(16)+F.T@F/sd**2)
    K=F@V/sd**2
    sums=np.zeros(4)
    rs=[0,.5,.9,1]
    for _ in range(100):
        a,b=rng.standard_normal((2,1000,16))
        y=a@F.T+sd*rng.standard_normal((1000,100))
        residual=a-y@K
        for k,r in enumerate(rs):
            sums[k]+=np.mean((r*residual+np.sqrt(1-r*r)*b)**2)
    data=[]
    for k,r in enumerate(rs):
        cov=(1-r*r)*np.eye(16)+r*r*V
        e=np.trace(cov)/16
        assert abs(e-sums[k]/100)<.004
        data.append(dict(rho=r,bits=-np.linalg.slogdet(cov)[1]/(2*np.log(2)),mse=e,sim=sums[k]/100))
    save('gaussian.csv',data);print(data)
def entropy(z):
    p=np.unique(z,return_counts=True)[1]/len(z)
    return -np.dot(p,np.log2(p))
def discrete():
    vals=np.arange(65536);a,b=vals//256,vals%256;d=a^b
    rows=[]
    for name,x,k in [('A',a,0),('B',b,0),('AB',vals,8),('aligned4',16*(a%16)+b%16,4),('apart4',16*(a%16)+b//16,0)]:
        both=x*256+d
        info=entropy(x)+entropy(d)-entropy(both)
        keys,n=np.unique(both,return_counts=True)
        peak=np.zeros(65536,int);np.maximum.at(peak,keys//256,n)
        prob=peak.sum()/65536
        assert info==k and prob==2**(k-8)
        rows.append(dict(observed=name,bits=info,exact=prob))
    save('xor.csv',rows);print(rows)
def terrain(seed,n,grid):
    rng=np.random.default_rng([20261212,seed,grid])
    pos=rng.random((n,2))
    key=int(rng.bit_generator.random_raw())
    h,b=warped_world(*(.5+.25*pos).T,key,3)
    signs=rng.integers(0,2,(2,grid*grid))
    cell=np.floor(pos*grid).astype(int)
    idx=cell[:,0]+grid*cell[:,1]
    assert len(set(idx))==grid*grid
    bump=np.prod(np.sin(np.pi*grid*pos)**2,axis=1)
    sign=2*(signs[0]^signs[1])-1
    return h,b,sign,idx,bump,signs
def study(start=0,end=256,n=2000,grid=4):
    rows=[]
    for seed in range(start,end):
        h,b,sign,idx,bump,signs=terrain(seed,n,grid)
        for amp in [.01,.025,.05,.1,.2]:
            truth=np.clip(h+amp*bump*sign[idx],0,1)
            cat=2*(truth>=.5)+(b%2)
            for kind,known in [('A',0),('apart',0),('aligned',grid**2//2),('AB',grid**2)]:
                # Only signs that are visible in both patches enter prediction.
                m=grid*grid
                left,right={'A':(slice(None),slice(0)), 'apart':(slice(m//2),slice(m//2,None)),
                            'aligned':(slice(m//2),slice(m//2)), 'AB':(slice(None),slice(None))}[kind]
                a,bobs=np.zeros(m),np.zeros(m)
                a[left]=2*signs[0,left]-1
                bobs[right]=2*signs[1,right]-1
                estimate=-a*bobs
                assert np.count_nonzero(estimate)==known
                change=amp*bump*estimate[idx]
                pred=np.clip(h+change,0,1)
                biome=2*(pred>=.5)+(b%2)
                score=1-((pred-truth)**2).sum()/((truth-truth.mean())**2).sum()
                acc=(biome==cat).mean()
                rows.append(dict(seed=seed,amp=amp,observed=kind,bits=known,r2=score,biome=acc,
                                 rmse=np.mean((pred-truth)**2)**.5,passed=int(score>=.9 and acc>=.95)))
                if kind=='AB':assert score==acc==1
    save('maps.csv',rows)
    for amp in [.01,.025,.05,.1,.2]:
        print(amp,[sum(row['passed'] for row in rows if row['observed']==arm and row['amp']==amp) for arm in ['A','apart','aligned','AB']])
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    gaussian();discrete();study()
