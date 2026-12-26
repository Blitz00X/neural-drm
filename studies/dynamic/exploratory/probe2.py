from dp_probe import run, np
def water(x,b):
  lam=min((sum(x[:k])+b)/k for k in range(1,len(x)+1))
  return np.maximum(0,lam-x)
def study(m,j):
 s,u,t=run(m,j)
 for x,v in sorted(zip(s,u),key=lambda r:tuple(r[0])):
  b=j+1;w=water(x,b)
  phi=0.5*b*b-0.5*w@w-x@w
  print(''.join(map(str,x)), np.round(w,3),round(phi,5),round(v*2*j,5),round(phi-v*2*j,6))
if __name__=='__main__':
 for j in [3,4,5]: study(3,j)
