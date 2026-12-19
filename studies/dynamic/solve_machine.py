"""A finite prediction machine with free weights on mismatch and turnover."""

import json
from fractions import Fraction as Q

import numpy as np
from scipy.sparse import coo_matrix

from frontier import graph,check_machine,RESULTS
from solve_frontier import lp,solve_rows,exact_sparse,reverse_flow


def make(m,A,B,e,q):
    e,q=Q(e),Q(q)
    states,edges=graph(m,A,B)
    count=len(states)
    anchor=3+m*count
    n=anchor+m*count

    def guess(h,i):
        return 3+h*m+i

    def pot(h,y):
        return anchor+h*m+y

    # The potential is indexed by the current machine state and previous label.
    rows=[]
    tags=[]
    for h in range(count):
        rows.append(({guess(h,j):1 for j in range(m)},1))
        tags.append(None)
        for i in range(m):
            t,_,perm=edges[h,i]
            for now in range(m):
                z=perm.index(now)
                for old in range(m):
                    row={0:-1,1:-int(now!=i),2:-int(now!=old),
                         guess(h,i):-1,pot(h,old):-1}
                    row[pot(t,z)]=row.get(pot(t,z),0)+1
                    rows.append((row,-1))
                    tags.append((h,i))
    cols=[{} for _ in range(n)]
    for k,(row,_) in enumerate(rows):
        for j,x in row.items():
            if x:
                cols[j][k]=x
    ii,jj,vv=zip(*((k,j,v) for j,col in enumerate(cols) for k,v in col.items()))
    M=coo_matrix((vv,(ii,jj)),shape=(len(rows),n)).tocsr()
    obj=[1,e,q]+[0]*(n-3)
    fit=lp(list(map(float,obj)),A_ub=M,b_ub=[b for row,b in rows],
           bounds=[(0,None)]*anchor+[(0,0)]+[(None,None)]*(n-anchor-1))
    eq=[({i:1},0) for i,x in enumerate(fit.x) if abs(x)<1e-12]
    eq.extend(rows[i] for i in np.argsort(abs(fit.slack)) if abs(fit.slack[i])<1e-9)
    result=solve_rows(eq,n)
    assert all(sum(x*result[j] for j,x in row.items())<=b for row,b in rows)
    g,alpha,beta=result[:3]
    for h in range(count):
        slack=1-sum(result[guess(h,i)] for i in range(m))
        assert slack>=0
        for i in range(m):
            result[guess(h,i)]+=slack/m

    dual=[(cols[j],-obj[j]) for j in range(n)
          if j>=anchor or abs(fit.lower.marginals[j])<1e-9]
    weights=exact_sparse(dual,-fit.ineqlin.marginals)
    display={}
    for tag,w in zip(tags,weights):
        if tag is not None and w:
            display[tag]=display.get(tag,0)+w

    def allow(h,i,old,z):
        t,_,perm=edges[h,i]
        current=perm[z]
        lhs=1-result[guess(h,i)]+result[pot(t,z)]-result[pot(h,old)]
        return lhs==g+alpha*(current!=i)+beta*(current!=old)

    flow=reverse_flow(m,A,B,e,display,allow=allow,q=q)

    def table(idx):
        return [[str(result[idx(h,i)]) for i in range(m)] for h in range(count)]

    cert=dict(alphabet=m,A=A,B=B,e=str(e),q=str(q),offset=str(g),
              alpha=str(alpha),beta=str(beta),probability=table(guess),
              potential=table(pot),flow=flow)
    row=check_machine(cert)
    print(m,e,q,row["risk"],row["all_states"],row["active"],flush=True)
    return cert


if __name__=="__main__":
    certs=[make(3,11,15,"0.30","0.10")]
    (RESULTS/"machine_witnesses.json").write_text(json.dumps(certs,separators=(",",":"))+"\n")
