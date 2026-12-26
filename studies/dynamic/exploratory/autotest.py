from automaton import *
from solve_frontier import solve_rows,exact_sparse,lp
m=3;e=Q('.3');q=Q('.1')
sol,states,edges,M,b,c=opt(m,[(11,15)],float(e),float(q))
n=len(states);N=len(c);pivot=3+m*n
def guess(h,i):return 3+h*m+i
def pot(h,z):return pivot+h*m+z

def reconstruct():
 eq=[({i:1},0) for i,x in enumerate(sol.x) if abs(x)<1e-12]
 eq+= [(M[i],b[i]) for i in np.argsort(abs(sol.slack)) if abs(sol.slack[i])<1e-9]
 R=solve_rows(eq,N)
 assert all(sum(x*R[j] for j,x in row.items())<=z for row,z in zip(M,b))
 print('upper',R[:3],R[0]+e*R[1]+q*R[2],R[1]/R[2],flush=True)
 ds=-sol.ineqlin.marginals;cost=[1,e,q]+[0]*(N-3)
 cols=[{} for _ in range(N)]
 for i,row in enumerate(M):
  for j,x in row.items():
   if x:cols[j][i]=x
 eq=[(cols[j],-cost[j]) for j in range(N) if j>=pivot or abs(sol.lower.marginals[j])<1e-9]
 print('support',sum(ds>1e-13),flush=True)
 weights=exact_sparse(eq,ds)
 d={};ctr=0
 for h in range(n):
  ctr+=1
  for i in range(m):
   v=sum(weights[ctr:ctr+m*m]);ctr+=m*m
   if v: d[h,i]=v
 print('display',len(d),sum(d.values()),flush=True)
 return R,d

def back(R,d):
 active=sorted({h for h,i in d});freq={h:sum(d.get((h,i),0) for i in range(m)) for h in active}
 ranks={(h,y):m*k+y for k,h in enumerate(active) for y in range(m)}
 rows=[({ranks[h,y]:1 for y in range(m)},1) for h in active]
 outgoing={(h,y):{ranks[h,y]:-1} for h,y in ranks}
 mis={};sw={};tuples=[]
 for (h,i),f in d.items():
  t,perm=edges[h,i]
  for z in range(m):
   cl={ranks[t,z]:-1}
   for old in range(m):
    new=perm[z]
    if 1-R[guess(h,i)]+R[pot(t,z)]-R[pot(h,old)]!=R[0]+R[1]*(new!=i)+R[2]*(new!=old):
     continue
    k=len(ranks)+len(tuples)
    tuples.append((h,i,old,z))
    cl[k]=1;outgoing[h,old][k]=f/freq[h]
    if new!=i:mis[k]=f
    if new!=old:sw[k]=f
   rows.append((cl,0))
 rows.extend((v,0) for v in outgoing.values())
 rows.extend([(mis,e),(sw,q)])
 l=len(ranks)+len(tuples)
 mat=np.zeros((len(rows),l));rhs=[]
 for i,(v,rhs_i) in enumerate(rows):
  for j,x in v.items(): mat[i,j]=x
  rhs.append(float(rhs_i))
 print(mat.shape)
 ans=lp(np.zeros(l),A_eq=mat,b_eq=rhs)
 flow=exact_sparse(rows,ans.x)[len(ranks):]
 print('flow',len(flow))
 return [[h,i,y,z,str(w*d[h,i])] for (h,i,y,z),w in zip(tuples,flow) if w]
R,d=reconstruct()
rows=back(R,d)
