from surface import *
from scipy.sparse import coo_matrix
def build_aut(m,rays):
 zero=((0,)*len(rays),)*m
 states=[zero];ids={zero:0};edges={}
 for h,s in enumerate(states):
  for i in range(m):
   z=tuple(tuple(min(B,x[k]+A*(i!=y)-min(A,s[i][k])) for k,(A,B) in enumerate(rays)) for y,x in enumerate(s))
   perm=tuple(sorted(range(m),key=z.__getitem__))
   new=tuple(z[p] for p in perm)
   if new not in ids: ids[new]=len(states);states.append(new)
   edges[h,i]=(ids[new],perm)
 return states,edges

def opt(m,rays,e,q):
 states,edges=build_aut(m,rays)
 n=len(states)
 print('states',rays,n,flush=True)
 if n>15000:return
 # g, alpha, beta, n*m predictive p,n*m value
 N=3+2*m*n
 M=[]
 rhs=[]
 def ix(h,y): return 3+n*m+h*m+y
 def guess(h,y):return 3+h*m+y
 for h in range(n):
  M.append({guess(h,j):1 for j in range(m)});rhs.append(1)
  for i in range(m):
   t,perm=edges[h,i]
   for ya in range(m):
    for za in range(m):
     row={0:-1,1:-int(ya!=i),2:-int(ya!=za),guess(h,i):-1,ix(h,za):-1}
     z=ix(t,perm.index(ya))
     row[z]=row.get(z,0)+1
     M.append(row);rhs.append(-1)
 ii,jj,vv=zip(*((k,j,v) for k,row in enumerate(M) for j,v in row.items() if v))
 mat=coo_matrix((vv,(ii,jj)),shape=(len(M),N)).tocsr()
 c=np.zeros(N);c[:3]=[1,e,q]
 sol=linprog(c,A_ub=mat,b_ub=rhs,bounds=[(0,None)]*(3+m*n)+[(0,0)]+[(None,None)]*(m*n-1),method='highs-ds',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
 if sol.success: print('value',sol.fun,sol.x[:3],Q(sol.x[1]/sol.x[2]).limit_denominator(10000000),flush=True)
 else: print(sol.message)
 return sol,states,edges,M,rhs,c
if __name__=='__main__':
 for R in [[(1,1)],[(1,2)],[(3,4)],[(5,7)],[(11,15)],[(5,7),(3,4)],[(11,15),(3,4)],[(11,15),(14,19)],[(11,15),(25,34)]]: opt(3,R,.3,.1)
