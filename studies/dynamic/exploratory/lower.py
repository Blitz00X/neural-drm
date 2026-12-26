from cause import linprog,sparse,np
def solve(q,e,N,grid=None):
 a=1-2*q
 if grid is None:grid=np.linspace(0,1,N+1)
 n=len(grid)
 # variables directed flow signed joint plus chosen orientation and report
 cost=[]; rows=[{} for _ in range(4*n+2)]
 obj=[];keys=[]
 for h,x in enumerate(grid):
  for i,d in enumerate([-1,1]):
   for l,y in enumerate(grid):
    for z in ([-y,y] if l else [0.]):
     k=len(obj);keys.append((h,d,l,z));obj.append(0)
     rows[h][k]=1;rows[l][k]=rows[l].get(k,0)-1
     rows[n+h][k]=z-a*x
     rows[2*n][k]=1
     rows[2*n+1][k]=(1-d*z)/2
     rows[2*n+2+h+i*n][k]=-1
 for h in range(n):
  k=len(obj);obj.append(-1)
  for i in (0,1):rows[2*n+2+h+i*n][k]=1
 M=sparse(rows,len(obj))
 sol=linprog(obj,A_ub=M[2*n+1:],b_ub=[e]+[0]*(2*n),A_eq=M[:2*n+1],b_eq=[0]*(2*n)+[1],options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not sol.success: print(sol.message);return
 flow=[(p,z) for p,z in zip(sol.x,keys) if p>1e-9]
 sub=sorted({z[0] for p,z in flow})
 print(q,e,N,round(-sol.fun,10),len(sub),len(flow),list(np.round(grid[sub],5)[:10]),flush=True)
 return flow,sol,rows,obj,keys,grid
if __name__=='__main__':
 for q,e in [(.05,.05),(.01,.01),(.01,.05),(.001,.05),(.05,.2),(.2,.2)]:
  for N in (10,20,40,80):
   z=solve(q,e,N)
   if len(z[0])<10 and N==20: print(z[0],flush=True)
