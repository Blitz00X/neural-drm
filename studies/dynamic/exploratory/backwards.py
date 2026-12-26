from surface import *
def build_back(m,A,B,e,q):
 value,h,s,t,mu,subs=support(m,A,B,e,q)
 d=-mu @ np.array([[int(i in u) for i in range(m)] for u in subs],float)
 p=d.sum(1)
 assert np.min(p)>-1e-10
 edges=[]
 ix=[]
 for r,row in enumerate(s):
  for i in range(m):
   if d[r,i]<1e-14:continue
   rt=t[r][i]
   z=[min(B,row[j]+A*(i!=j)-min(row[i],A)) for j in range(m)]
   perm=sorted(range(m),key=lambda j:z[j])
   for yd in range(m):
    idx=len(ix)
    ix.append((r,i,yd))
    for y in range(m):
     if row[y]+A*(i!=y)+B*(y!=perm[yd])==min(row[i],A)+s[rt][yd]:
      edges.append((r,i,yd,y,idx,int(i!=y),int(y!=perm[yd])))
 n=len(edges);active=np.flatnonzero(p>1e-14);offset={v:m*i for i,v in enumerate(active)};a=len(active)
 M=np.zeros((a*(m+1)+len(ix),a*m+n));b=np.zeros(len(M))
 for r in active:
  j=offset[r]//m;M[j,offset[r]:offset[r]+m]=1;b[j]=1
  for y in range(m):M[a+offset[r]+y,offset[r]+y]=-p[r]
 for k,(r,i,yd) in enumerate(ix):M[a*(m+1)+k,offset[t[r][i]]+yd]=-d[r,i]
 E=np.zeros(M.shape[1]);S=np.zeros_like(E)
 for j,(r,i,yd,y,idx,cost,sw) in enumerate(edges):
  c=a*m+j
  M[a+offset[r]+y,c]=1;M[a*(m+1)+idx,c]=1;E[c]=cost;S[c]=sw
 l=linprog(E,A_eq=M,b_eq=b)
 u=linprog(-E,A_eq=M,b_eq=b)
 print(m,A,B,e,q,'min,max',l.fun,-u.fun,'risk',value,'states,variables',len(active),M.shape)
 if l.fun<e+1e-8 and -u.fun>=e-1e-8:print('match')
 else: print('FAIL')
if __name__=='__main__':
 for c in [(3,1,1,2/9,2/9),(3,5,7,.3,.1),(3,1,2,.35,.05),(3,1,2,.45,.05),(3,3,2,.21,.26),(3,2,3,.05,.01),(3,1,1,.26,.20),(4,1,1,2/9,2/9)]:build_back(*c)
