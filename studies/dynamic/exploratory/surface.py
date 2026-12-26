from math import gcd
from fractions import Fraction as Q
from itertools import combinations
import numpy as np
from scipy.optimize import linprog

def state_space(m,A,B):
    s=[(0,)*m];ids={s[0]:0}
    t=[]
    for row in s:
        z=[]
        for i,v in enumerate(row):
            shift=min(v,A)
            tr=tuple(sorted(min(B,x+A*(i!=j)-shift) for j,x in enumerate(row)))
            if tr not in ids:ids[tr]=len(s);s.append(tr)
            z.append(ids[tr])
        t.append(z)
    return s,t

def support(m,A,B,e,q):
    s,t=state_space(m,A,B)
    actions=[u for k in range(1,m+1) for u in combinations(range(m),k)]
    M=np.zeros((len(s)*len(actions),len(s)+2)); b=[]
    for h,row in enumerate(s):
        for z,u in enumerate(actions):
            c=M[h*len(actions)+z];k=len(u)
            c[0]=-k;c[h+2]=-k
            for i in u:
                c[t[h][i]+2]+=1
                c[1]-=min(row[i],A)
            b.append(1-k)
    cost=np.zeros(M.shape[1]);cost[0]=1;cost[1]=A*e+B*q
    sol=linprog(cost,method='highs-ds',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10},A_ub=M,b_ub=b,bounds=[(0,None),(0,None),(0,0)]+[(None,None)]*(len(s)-1))
    assert sol.success
    return sol.fun,sol.x,s,t,sol.ineqlin.marginals.reshape((len(s),-1)),actions

if __name__=='__main__':
 for m in (3,4):
  for e,q in [(2/9,2/9),(.30,.10),(.35,.05),(.4,.15),(.45,.05)]:
   out=[]
   for B in range(1,11):
    for A in range(1,2*B+1):
     if gcd(A,B)!=1:continue
     v,h,s,*other=support(m,A,B,e,q)
     out.append((v,A,B,len(s),(*map(lambda x: str(Q(x).limit_denominator()),[h[0],A*h[1],B*h[1]]),)))
   print(m,round(e,3),round(q,3),sorted(out)[:2],flush=True)
