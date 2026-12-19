"""Find candidate LP bases, then solve and check the certificates over fractions.

A different LP basis may give a different valid witness. The independent checker
in frontier.py needs only Python's standard library and the stored witnesses.
"""

import json
from fractions import Fraction as Q
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from frontier import RESULTS,graph,check_pair


def lp(*args,**opts):
    result=linprog(*args,method="highs-ds",options={
           "dual_feasibility_tolerance":1e-10,
           "primal_feasibility_tolerance":1e-10},**opts)
    if not result.success:
        raise ArithmeticError(result.message)
    return result


def solve_rows(rows,n):
    """Sparse elimination, using the earliest independent equations."""
    basis={}
    for raw,b in rows:
        v={k:Q(x) for k,x in raw.items() if x}
        b=Q(b)
        while v:
            k=min(v)
            r=v.pop(k)
            if k not in basis:
                basis[k]=({i:x/r for i,x in v.items()},b/r)
                break
            a,z=basis[k]
            b-=r*z
            for i,x in a.items():
                p=v.get(i,0)-r*x
                if p:
                    v[i]=p
                else:
                    v.pop(i,None)
        if len(basis)==n:
            break
    if len(basis)!=n:
        raise ArithmeticError(("underdetermined basis",len(basis),n))
    result=[Q(0)]*n
    for k in reversed(range(n)):
        a,b=basis[k]
        result[k]=b-sum(x*result[i] for i,x in a.items())
    return result


def exact_sparse(rows,solution):
    keep=[i for i,x in enumerate(solution) if abs(x)>1e-13]
    index={i:j for j,i in enumerate(keep)}
    short=[({index[i]:x for i,x in v.items() if i in index},b)
           for v,b in rows]
    xs=solve_rows(short,len(keep))
    assert all(x>=0 for x in xs)
    result=[Q(0)]*len(solution)
    for i,x in zip(keep,xs):
        result[i]=x
    assert all(sum(x*result[i] for i,x in v.items())==b for v,b in rows)
    return result


def find_plane(m,A,B,e,q):
    states,edges=graph(m,A,B)
    actions=[s for k in range(1,m+1) for s in combinations(range(m),k)]
    n=len(states)
    rows=[]
    items=[]
    for h in range(n):
        for action in actions:
            row=[0]*(n+2)
            row[0]=len(action)
            row[h+2]=len(action)
            for i in action:
                t,c,_=edges[h,i]
                row[t+2]-=1
                row[1]+=c
            rows.append(({i:x for i,x in enumerate(row) if x},len(action)-1))
            items.append((h,action))
    M=np.zeros((len(rows),n+2))
    rhs=[]
    for i,(row,b) in enumerate(rows):
        for j,x in row.items():
            M[i,j]=x
        rhs.append(b)
    budget=A*e+B*q
    obj=[1,budget]+[0]*n
    fit=lp(list(map(float,obj)),A_ub=-M,b_ub=-np.array(rhs),
           bounds=[(None,None),(0,None),(0,0)]+[(None,None)]*(n-1))
    fixed=[({2:1},0)]
    fixed.extend(({i:1},0) for i,x in enumerate(fit.x) if i!=2 and abs(x)<1e-12)
    fixed.extend(rows[i] for i in np.argsort(abs(fit.slack)) if abs(fit.slack[i])<1e-7)
    g,scale,*pot=solve_rows(fixed,n+2)
    # The shadow prices provide a candidate stationary distribution over actions.
    equations=[({i:v[j] for i,(v,b) in enumerate(rows) if j in v},b0)
               for j,b0 in enumerate(obj)]
    dual=exact_sparse(equations,-fit.ineqlin.marginals)
    display={}
    for (h,action),w in zip(items,dual):
        if w:
            for i in action:
                display[h,i]=display.get((h,i),0)+w
    return g,scale,pot,display


def reverse_flow(m,A,B,e,display,*,allow=None,q=None):
    states,edges=graph(m,A,B)
    active=sorted({h for h,i in display})
    freq={h:sum(display.get((h,i),0) for i in range(m)) for h in active}
    ranks={(h,y):m*k+y for k,h in enumerate(active) for y in range(m)}
    # Variables are conditional rank probabilities and conditional flows given
    # a display edge. Normalization avoids poorly scaled rare-state equations.
    rows=[({ranks[h,y]:1 for y in range(m)},1) for h in active]
    outgoing={(h,y):{ranks[h,y]:-1} for h,y in ranks}
    mismatch={}
    switches={}
    tuples=[]
    for (h,i),d in display.items():
        t,c,perm=edges[h,i]
        for z in range(m):
            conditional={ranks[t,z]:-1}
            for y in range(m):
                if allow is not None:
                    if not allow(h,i,y,z):
                        continue
                elif states[h][y]+A*(i!=y)+B*(perm[z]!=y)!=c+states[t][z]:
                    continue
                k=len(ranks)+len(tuples)
                tuples.append((h,i,y,z))
                conditional[k]=1
                outgoing[h,y][k]=d/freq[h]
                if i!=(perm[z] if allow is not None else y):
                    mismatch[k]=d
                if perm[z]!=y:
                    switches[k]=d
            rows.append((conditional,0))
    rows.extend((v,0) for v in outgoing.values())
    rows.append((mismatch,e))
    if q is not None:
        rows.append((switches,q))
    n=len(ranks)+len(tuples)
    M=np.zeros((len(rows),n))
    rhs=[]
    for i,(v,b) in enumerate(rows):
        for j,x in v.items():
            M[i,j]=x
        rhs.append(float(b))
    sol=lp(np.zeros(n),A_eq=M,b_eq=rhs)
    flow=exact_sparse(rows,sol.x)[len(ranks):]
    return [[h,i,y,z,str(w*display[h,i])] for (h,i,y,z),w in zip(tuples,flow) if w]


def make(m,A,B,e,q):
    e,q=Q(e),Q(q)
    g,scale,pot,display=find_plane(m,A,B,e,q)
    flow=reverse_flow(m,A,B,e,display)
    cert=dict(alphabet=m,A=A,B=B,e=str(e),q=str(q),offset=str(g),scale=str(scale),
              potential=list(map(str,pot)),flow=flow)
    row=check_pair(cert)
    print(m,e,q,row["risk"],row["all_states"],row["active"],flush=True)
    return cert


EXAMPLES=[
    (3,1,1,"2/9","2/9"),(4,1,1,"2/9","2/9"),(3,1,1,"0.26","0.20"),
    (3,3,2,"0.21","0.26"),(3,1,2,"0.35","0.05"),(3,1,2,"0.45","0.05"),
    (3,2,3,"0.03","0.01"),
]


if __name__=="__main__":
    certs=[make(*args) for args in EXAMPLES]
    (RESULTS/"frontier_witnesses.json").write_text(json.dumps(certs,separators=(",",":"))+"\n")
