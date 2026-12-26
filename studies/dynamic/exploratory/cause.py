from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import numpy as np,time
def sparse(M,N):
 i,j,v=zip(*[(k,j,v) for k,row in enumerate(M) for j,v in row.items() if v])
 return coo_matrix((v,(i,j)),shape=(len(M),N)).tocsr()
def optimize(q,e,N=50,grid=None):
 a=1-2*q
 if grid is None:grid=np.linspace(0,1,N+1)
 n=len(grid)
 # pre potential concave increasing negative, U(0)=0, g,lambda,V_i
 def interp(x):
  x=abs(float(x))
  i=min(n-1,np.searchsorted(grid,x))
  if i==0:return {2:1.}
  b=(x-grid[i-1])/(grid[i]-grid[i-1]);return {2+i-1:1-b,2+i:b}
 def add(row,B,v):
  for i,c in B.items():row[i]=row.get(i,0.)+v*c
 M=[];rhs=[]
 def leq(row,b):
  M.append(row);rhs.append(b)
 leq({3:1,2:-1},0)
 for j in range(1,n-1):
  u=(grid[j]-grid[j-1])/(grid[j+1]-grid[j-1])
  leq({j+1:1-u,j+2:-1,j+3:u},0.)
 reach=[k/a for k in grid if k<a]+[1.]
 for i,x in enumerate(reach):
  row={0:-1.,1:-(1-x)/2}
  add(row,interp(a*x),1);add(row,interp(x),-1);leq(row,0.)
  for u in reach[:i+1]:
   for y in ([u,-u] if u else [0]):
    z=(x+y)/2
    row={0:-1.,1:-.5+(x-y)/4}
    add(row,interp(a*x),.5);add(row,interp(a*y),.5);add(row,interp(z),-1)
    leq(row,-.5)
 sol=linprog([1,e]+[0.]*n,A_ub=sparse(M,n+2),b_ub=rhs,bounds=[(0,None),(0,None),(0,0)]+[(None,None)]*(n-1),method='highs-ds',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not sol.success:print(sol.message);return
 line=sol.x[2:];diff=np.diff(line)/np.diff(grid)
 j=np.nonzero(np.abs(np.diff(diff))>1e-5)[0]+1
 print(q,e,N,'upper',round(sol.fun,10),'prices',sol.x[:2], 'knots',len(j),np.round(grid[j][:12],5),flush=True)
 return sol,M,rhs,reach,grid
if __name__=='__main__':
 for q,e in [(.01,.05),(.05,.05),(.01,.01),(.001,.05),(.05,.2),(.20,.2)]:
  for N in [20,40,80,160]:optimize(q,e,N)
