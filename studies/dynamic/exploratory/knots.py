import numpy as np
def simulate(a,c,t,N=300):
 m=(a+c)/(1+a*c)
 x=np.array([t])
 count=[]
 for i in range(N):
  count.append(len(x))
  y=np.concatenate((np.abs((x-c)/(a*(1-c*x))),(x+c)/(a*(1+c*x))))
  x=y[(t<y)&(y<m)]
  if len(x)>100000 or len(x)==0:break
 print(a,c,t,len(count),sum(count),max(count), len(x))
for a,c in [(0.98,0.9),(0.98,0.6),(0.9,0.6),(0.6,0.5),(0.905,0.9),(0.6,0.1)]:
 for t in (.01,.1,.3,.5,.7,.9): simulate(a,c,t)
