"""Standard-library verifier for exact supporting planes and reverse Markov flows."""

from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
import json

from certify_tracking import write
from tracking import envelope

RESULTS=Path(__file__).resolve().parent/"results"


def fill(m,x):
    """Compute the optimal occupancy at equal budgets e=q=x/2."""
    if m<2 or not 0<=x<=2:
        raise ValueError("invalid alphabet or combined budget")
    caps=[Q(1)]
    for k in range(1,m):
        caps.append(caps[-1]*Q(m-k,m))
    total=sum(caps)
    mass=max(1-Q(x),1/total)
    left=Q(1)
    v=[]
    for cap in caps:
        v.append(min(left,mass*cap))
        left-=v[-1]
    assert left==0 and v[0]==mass
    v.append(Q(0))
    hit=sum((v[k-1]-v[k])/k for k in range(1,m+1))
    return v,1-hit


def check_fill(m,x):
    v,risk=fill(m,x)
    # Recompute round outcomes and cost rates directly from the level process.
    reach=Q(1)
    length=errors=changes=hits=Q(0)
    for k in range(1,m+1):
        if not v[k-1]:
            break
        fresh=v[k]/v[k-1]
        inside=(1-fresh)/k
        outside=fresh/(m-k) if k<m else 0
        assert inside>=outside
        length+=reach
        hits+=reach*max(inside,outside)
        for i in range(k):
            errors+=reach*inside*(k-1-i)
            changes+=reach*inside*i
        reach*=fresh
    assert reach==0 and errors==changes and errors/length<=x/2
    assert 1-hits/length==risk
    assert Q(0)<=risk<=min(Q(m-1,m),envelope(x/2,x/2))
    return dict(m=m,each_budget=x/2,actual=changes/length,risk=risk,hit=1-risk,
                level_law=" ".join(map(str,v[:-1])))


def graph(m,A,B):
    """Sorted gaps. Each edge also stores the new rank to old rank map."""
    if min(A,B)<1:
        raise ValueError("positive integer weights required")
    states=[(0,)*m]
    ids={states[0]:0}
    edges={}
    for h,x in enumerate(states):
        for i in range(m):
            cost=min(A,x[i])
            z=[min(B,x[y]+A*(y!=i)-cost) for y in range(m)]
            perm=tuple(sorted(range(m),key=z.__getitem__))
            new=tuple(z[y] for y in perm)
            if new not in ids:
                ids[new]=len(states)
                states.append(new)
            edges[h,i]=(ids[new],cost,perm)
    return states,edges


def check_upper(m,A,B,offset,scale,potential):
    states,edges=graph(m,A,B)
    assert offset>=0 and scale>=0 and len(potential)==len(states)
    for h in range(len(states)):
        total=Q(0)
        for i in range(m):
            t,c,_=edges[h,i]
            total+=max(Q(0),1-offset-scale*c+potential[t]-potential[h])
        assert total<=1, (m,A,B,h,total)
    return len(states)


def check_lower(m,A,B,raw,previous=False):
    states,edges=graph(m,A,B)
    x_mass=defaultdict(Q)
    state_rank=defaultdict(Q)
    report=defaultdict(Q)
    incoming=defaultdict(Q)
    e=q=Q(0)
    for h,i,y,z,w in raw:
        assert 0<=y<m and 0<=z<m and (h,i) in edges and w>0
        t,c,perm=edges[h,i]
        switch=(perm[z]!=y)
        if not previous:
            assert states[h][y]+A*(y!=i)+B*switch==c+states[t][z]
        current=perm[z] if previous else y
        e+=w*(current!=i)
        q+=w*switch
        x_mass[h]+=w
        state_rank[h,y]+=w
        report[h,i]+=w
        incoming[h,i,z]+=w
    assert sum(x_mass.values())==1
    # Check stationarity, then the conditional independence used in reverse time.
    for t in x_mass:
        for z in range(m):
            assert state_rank[t,z]==sum(incoming[h,i,z] for h,i in report
                                       if edges[h,i][0]==t)
    for (h,i),w in report.items():
        t=edges[h,i][0]
        assert x_mass[t]>0
        for z in range(m):
            assert incoming[h,i,z]*x_mass[t]==w*state_rank[t,z]
    risk=1-sum(max(report[h,i] for i in range(m)) for h in x_mass)
    return e,q,risk,len(x_mass)


def check_pair(cert):
    m,A,B=cert["alphabet"],cert["A"],cert["B"]
    e,q,offset,scale=map(Q,(cert["e"],cert["q"],cert["offset"],cert["scale"]))
    num=check_upper(m,A,B,offset,scale,list(map(Q,cert["potential"])))
    used_e,used_q,risk,active=check_lower(m,A,B,[(h,i,y,z,Q(w))
                                  for h,i,y,z,w in cert["flow"]])
    assert used_e<=e and used_q<=q
    upper=offset+scale*(A*e+B*q)
    assert upper==risk
    assert risk<=min(fill(m,e+q)[1],envelope(e,q),Q(m-1,m))
    if e==q:
        assert risk==fill(m,e+q)[1]
    if envelope(e,q)<=Q(1,2):
        assert risk==envelope(e,q)
    return dict(m=m,e=e,q=q,A=A,B=B,offset=offset,scale=scale,
                all_states=num,active=active,flow_entries=len(cert["flow"]),
                risk=risk,accuracy=1-risk,accuracy_decimal=float(1-risk))


def check_machine(cert):
    m,A,B=cert["alphabet"],cert["A"],cert["B"]
    e,q,g,alpha,beta=map(Q,(cert["e"],cert["q"],cert["offset"],
                            cert["alpha"],cert["beta"]))
    states,edges=graph(m,A,B)
    assert min(g,alpha,beta)>=0
    p=[[Q(v) for v in row] for row in cert["probability"]]
    h=[[Q(v) for v in row] for row in cert["potential"]]
    assert len(p)==len(h)==len(states)
    for x,row in enumerate(p):
        assert len(row)==m and min(row)>=0 and sum(row)==1
        for i,pi in enumerate(row):
            t,_,perm=edges[x,i]
            for z,current in enumerate(perm):
                for old in range(m):
                    delta=h[t][z]-h[x][old]
                    assert 1-pi+delta<=g+alpha*(current!=i)+beta*(current!=old)
    raw=[(s,i,y,z,Q(w)) for s,i,y,z,w in cert["flow"]]
    a,b,risk,active=check_lower(m,A,B,raw,previous=True)
    assert a==e and b==q and risk==g+alpha*e+beta*q
    return dict(m=m,e=e,q=q,A=A,B=B,offset=g,alpha=alpha,beta=beta,
                all_states=len(states),active=active,flow_entries=len(raw),
                risk=risk,accuracy=1-risk,accuracy_decimal=float(1-risk))


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    rows=[check_fill(m,Q(i,100)) for m in (2,3,4,8,16,32) for i in range(101)]
    assert check_fill(3,Q(4,9))["risk"]==Q(52,81)
    write("diagonal.csv",rows)
    pairs=json.loads((RESULTS/"frontier_witnesses.json").read_text())
    table=[check_pair(pair) for pair in pairs]
    write("frontier.csv",table)
    machines=json.loads((RESULTS/"machine_witnesses.json").read_text())
    confirmed=[check_machine(cert) for cert in machines]
    write("machine.csv",confirmed)
    print("Verified",len(confirmed),"free-weight machine certificates.")
    print("Verified",len(rows),"diagonal examples and",len(table),"paired certificates.")


if __name__=="__main__":
    main()
