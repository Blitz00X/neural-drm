"""Integer enclosures for binary stationary posterior thresholds.

The actual computation uses no floating-point probabilities or logarithms.
Every pair (mass, moment) represents one atom with magnitude moment / mass.
"""

from bisect import bisect_right
from functools import lru_cache
from fractions import Fraction as Q

UNIT = 1 << 84
TERMS = 28


def ceildiv(x,y):
    return -((-x)//y)


def ln_unit(n,d):
    """Lower approximation in UNITs to natural log on [1, 2], error <=256."""
    if not 0 < d <= n <= 2*d:
        raise ValueError("range reduction failed")
    r = (n-d)*UNIT//(n+d)
    r2 = r*r//UNIT
    total = 0
    for i in range(TERMS):
        total += 2*r//(2*i+1)
        r = r*r2//UNIT
    return total


LN2 = ln_unit(2,1)


def log_loss(n,d):
    """Integer bounds on -log2(n/d), scaled by UNIT. Use zero only inside entropy."""
    if not 0 < n <= d:
        raise ValueError("expected a positive probability")
    k = d.bit_length() - n.bit_length()
    if n<<k < d:
        k+=1
    base=ln_unit(n<<k,d)
    return max(0,k*UNIT-ceildiv(UNIT*(base+256),LN2)),k*UNIT-UNIT*base//(LN2+256)


def entropy_bounds(x,w):
    """Binary entropy at p=(1+x/w)/2 in UNITs. The complement is included."""
    if x==w:
        return (0,0)
    a,b=w-x,w+x
    lower_a,upper_a=log_loss(a,2*w)
    lower_b,upper_b=log_loss(b,2*w)
    return (a*lower_a+b*lower_b)//(2*w),ceildiv(a*upper_a+b*upper_b,2*w)


def cost_bounds(a,c,x,w):
    l0,h0=entropy_bounds(x,w)
    l1,h1=entropy_bounds(a.numerator*x,a.denominator*w)
    l2,h2=entropy_bounds(c.numerator,c.denominator)
    l3,h3=entropy_bounds(a.numerator*c.numerator*x,a.denominator*c.denominator*w)
    return l1+l2-h3-h0,h1+h2-l3-l0


grid_cost=lru_cache(maxsize=131072)(cost_bounds)


def grid(bits,bands):
    """Use dyadic cells with extra resolution near magnitude one."""
    length=1<<(bits+bands)
    step=1<<bands
    knots=[0]
    for _ in range(bands):
        while knots[-1] < length-step*(1<<(bits-1)):
            knots.append(knots[-1]+step)
        step//=2
    knots.extend(range(knots[-1]+1,length+1))
    return knots


def transport(law,model,tau,knots,up):
    """Propagate exactly and bound by merging down or spreading up in convex order."""
    a,c=model.a,model.c
    A,C,T=a.numerator,c.numerator,tau.numerator
    B,D,U=a.denominator,c.denominator,tau.denominator
    end=knots[-1]
    maxstep=knots[1]
    nxt={}
    for w,j in law.values():
        for sign in (-1,1):
            p=B*D*w+sign*A*C*j
            y=abs(A*D*j+sign*B*C*w)
            p,y=U*p,max(U*y,T*p)
            i=bisect_right(knots,(end*y)//p)-1
            if up:
                if i==len(knots)-1:
                    parts=((i,maxstep*p),)
                else:
                    step=knots[i+1]-knots[i]
                    right=(end*y-knots[i]*p)*(maxstep//step)
                    parts=((i,maxstep*p-right),(i+1,right))
                for k,v in parts:
                    if v:
                        r=nxt.setdefault(k,[0,0])
                        r[0]+=end*v
                        r[1]+=knots[k]*v
            else:
                r=nxt.setdefault(i,[0,0])
                r[0]+=p
                r[1]+=y
    oldsum=sum(w for w,j in law.values())
    factor=2*B*D*U*(maxstep*end if up else 1)
    if sum(w for w,j in nxt.values())!=oldsum*factor:
        raise ArithmeticError("mass conservation failed")
    return nxt


def evaluate(law,model,knots,up):
    total=sum(w for w,j in law.values())
    hit=Q(total+sum(j for w,j in law.values()),2*total)
    if up:
        bits=sum(w*grid_cost(model.a,model.c,knots[i],knots[-1])[1] for i,(w,j) in law.items())
    else:
        bits=sum(w*cost_bounds(model.a,model.c,j,w)[0] for w,j in law.values())
    return hit,Q(bits,total*UNIT)


def enclose(model,tau,bits=10,bands=10,steps=52):
    if model.m!=2 or not (0<model.a<1 and 0<model.c<1):
        raise ValueError("expected an interior binary model")
    tau=Q(tau)
    if not (0<=tau<=1 and bits>=1 and bands>=1 and steps>=1):
        raise ValueError("invalid parameter")
    knots=grid(bits,bands)
    lo={0:(tau.denominator,tau.numerator)}
    hi={len(knots)-1:(1,1)}
    for _ in range(steps):
        lo=transport(lo,model,tau,knots,False)
        hi=transport(hi,model,tau,knots,True)
    sl,rl=evaluate(lo,model,knots,False)
    sh,rh=evaluate(hi,model,knots,True)
    if rl>rh or sl>sh or rh<0:
        raise ArithmeticError("inconsistent bounds")
    rl=max(Q(0),rl)
    if tau==0:
        if rl:
            raise ArithmeticError("positive charge without a signal")
        rh=rl
        if model.q>=model.critical:
            if not sl<=model.d<=sh:
                raise ArithmeticError("last-report rule contradiction")
            sl=sh=model.d
    return sl,sh,rl,rh,len(lo),len(hi)


def outward(value,up,places=16):
    """Format a positive rational by rounding away from an enclosed interval."""
    scale=10**places
    num=value.numerator*scale
    z=ceildiv(num,value.denominator) if up else num//value.denominator
    return f"{z//scale}.{z%scale:0{places}d}"
