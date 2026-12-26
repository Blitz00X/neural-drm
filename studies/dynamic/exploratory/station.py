from fractions import Fraction as Q
from math import log2
def summarize(a,c,t,N=500,n=40):
 A,C,T=a.numerator,c.numerator,t.numerator
 B,D,U=a.denominator,c.denominator,t.denominator
 lo={0:[U,T]}; hi={N:[1,1]}
 const=B*D
 for _ in range(n):
  for up in [False,True]:
   out={}
   for w,j in (hi if up else lo).values():
    for sign in (-1,1):
     p=const*w+sign*A*C*j
     x=abs(A*D*j+sign*B*C*w)
     p,x=U*p,max(U*x,T*p)
     k,h=divmod(x*N,p)
     if up:
      for pos, amt in ((k,p-h),(k+1,h)):
       if amt:
        row=out.setdefault(pos,[0,0]);row[0]+=N*amt;row[1]+=pos*amt
     else:
      row=out.setdefault(k,[0,0]); row[0]+=p;row[1]+=x
   if up: hi=out
   else: lo=out
 def H(z):
  p=(1-float(z))/2
  return 0. if p==0 else -p*log2(p)-(1-p)*log2(1-p)
 def g(x):
  return H(a*x)+H(c)-H(a*c*x)-H(x)
 def sums(s):
  total=sum(x for x,y in s.values())
  return (1+sum(y for x,y in s.values())/total)/2,sum(x/total*g(y/x) for x,y in s.values())
 l,v=sums(lo); u,w=sums(hi)
 return len(lo),len(hi), round(l,8),round(v,8), round((u-l)*1e9,3),round((w-v)*1e9,3)
if __name__=='__main__':
 for a,c in [(Q('.98'),Q('.9')),(Q('.98'),Q('.6')),(Q('.9'),Q('.6')),(Q('.905'),Q('.9'))]:
  for t in map(Q,['0','.1','.3','.5','.7','.9','.99']):
   print(float(a),float(c),float(t),summarize(a,c,t,8000,60),flush=True)
