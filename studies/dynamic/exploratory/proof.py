import numpy as np
from dp_probe import build
from probe2 import water
def upper(x,j):
 b=j+1;w=water(x,b)
 C=0.5*(1-1/len(x)) if x[1]==j else (0.25 if (w>1e-9).sum()==2 and (j-x[1])%2==0 else 0.0)
 return (0.5*b*b-0.5*w@w-x@w-C)/(2*j)
for m in range(2,10):
 for j in range(2,22):
  import math
  if math.comb((j if j%2 else j//2)+m-1,m-1)>140000: continue
  x,t=build(m,j)
  U=np.array([upper(row,j) for row in x])
  z=1+U[t]-U[:,None]-np.minimum(x,2)*(j+1)/(2*j)
  residues=np.maximum(0,z).sum(1)-1
  if max(residues)>1e-9 or min(U)<-1e-9:
   k=residues.argmax()
   print('BAD',m,j,x[k],z[k],U.min(),max(residues),flush=True); break
  print('OK',m,j,len(x),max(residues),flush=True)
