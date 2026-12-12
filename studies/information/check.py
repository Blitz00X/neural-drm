import numpy as np
from keyed_world import world
import csv, collections
from pathlib import Path
def quant(h):
    return np.rint(255*np.clip(h,0,1)).astype(int)
def observe(base,sign,amp,selected):
    # observed vector contains only measured locations
    reading=quant(base[selected]+amp*sign[selected])
    possible=np.stack([quant(base[selected]-amp),quant(base[selected]+amp)])
    assert np.all(possible[0]!=possible[1])
    out=np.zeros(16)
    out[selected]=2*np.argmin(abs(possible-reading),axis=0)-1
    return out
def run(root):
    mids=np.indices((4,4)).reshape(2,-1).T/4+.125
    x=(np.indices((64,64)).reshape(2,-1).T+.5)/64
    ids=(x*4).astype(int)@[4,1]
    z=(x*4)%1
    shape=np.prod((1-np.cos(2*np.pi*z))/2,axis=1)
    counts=collections.Counter()
    rows=[]
    for i in range(512):
        rng=np.random.default_rng([70653,i])
        key=int(rng.bit_generator.random_raw())
        def field(arr,origin):
            return world(*(arr/4+origin).T,key,3)
        a=field(mids,[0,0])[0]
        b=field(mids,[.5,0])[0]
        terrain,classes=field(x,[.5,.5])
        s,t=rng.choice([-1,1],size=(2,16))
        truth=-s*t
        perm=rng.permutation(16)
        for amp in [.01,.025,.05,.1,.2]:
            target=np.clip(terrain+amp*truth[ids]*shape,0,1)
            for mode,left,right,k in [('A',perm,perm[:0],0),('apart',perm[:8],perm[8:],0),
                                ('aligned',perm[:8],perm[:8],8),('AB',perm,perm,16)]:
                inferred=-observe(a,s,amp,left)*observe(b,t,amp,right)
                assert np.count_nonzero(inferred)==k
                assert (inferred*truth>=0).all()
                y=np.clip(terrain+amp*inferred[ids]*shape,0,1)
                acc=np.mean((target>=.5)==(y>=.5)) # moisture unchanged
                r=1-np.mean((y-target)**2)/np.var(target)
                ok=int(r>=.9 and acc>=.95)
                counts[amp,mode]+=ok
                rows.append([i,amp,mode,k,r,acc,ok])
    with (root/'confirmation.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['map','amp','observed','bits','r2','biome','passed']);w.writerows(rows)
    for amp in [.01,.025,.05,.1,.2]:
        print(amp,[counts[amp,m] for m in ['A','apart','aligned','AB']])
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
