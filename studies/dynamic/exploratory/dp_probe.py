from itertools import combinations_with_replacement as cwr
import numpy as np
def build(m,j):
    # all reachable
    states=[(0,)*m]
    ids={states[0]:0}
    trans=[]
    for x in states:
        nxt=[]
        for i in range(m):
            v=min(2,x[i])
            t=tuple(sorted(min(j,z+2*(i!=h)-v) for h,z in enumerate(x)))
            if t not in ids:ids[t]=len(states);states.append(t)
            nxt.append(ids[t])
        trans.append(nxt)
    return np.array(states),np.array(trans)

def run(m,j,N=1000):
    s,t=build(m,j)
    u=np.zeros(len(s))
    a=1+1/j
    loss=np.minimum(s,2)*a/2
    norm=1/np.arange(1,m+1)
    stop=np.flatnonzero((s[:,1:]==j).all(axis=1))[0]
    for h in range(1,N+1):
        z=u[t]-loss
        vals=1+(np.sort(z,axis=1)[:,::-1].cumsum(axis=1)-1)*norm
        v=vals.max(axis=1)
        change=(v-u).max();u=v
        if change<1e-12:break
    print(m,j,len(s),round(u[0],7),round(u[stop],9),h,round(change,10),flush=True)
    return s,u,t
if __name__=='__main__':
    for m in [2,3,4,8]:
        for j in range(1,13):run(m,j,350)
