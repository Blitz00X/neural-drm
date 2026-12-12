"""Fit a 2D similarity transformation to synthetic landmarks on a public map.
This module has no input for a session key or hidden transformation.
"""
from time import perf_counter
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc
from source.keyed_world import _value_noise, _hash01

# Cached PUBLIC base heights on grid vertices; use the original function at evaluation.
IND = np.arange(-24,25)
TABLE = np.array([_hash01(IND[:,None],IND[None,:],0xB5E,i,3) for i in range(3)])
GRID = qmc.scale(qmc.Sobol(4, seed=7601).random_base2(11),
                 [-np.pi,.8,-.1,-.1],[np.pi,1.2,.1,.1])

def warp(x,p):
    angle,scale,tx,ty = p
    c = scale*np.cos(angle)
    s = scale*np.sin(angle)
    return c*x[:,0]-s*x[:,1]+tx, s*x[:,0]+c*x[:,1]+ty

def heights(x,y,grad=False):
    """Analytic derivatives of smoothstep interpolation on the public field."""
    h = gx = gy = 0.
    for i,tbl in enumerate(TABLE):
        freq = 2 << i
        amp = (.5**i)/1.75
        ix = np.floor(x*freq).astype(int)
        iy = np.floor(y*freq).astype(int)
        u = x*freq-ix
        v = y*freq-iy
        fu = u*u*(3-2*u)
        fv = v*v*(3-2*v)
        ix += 24
        iy += 24
        a = tbl[ix,iy]
        b = tbl[ix+1,iy]
        c = tbl[ix,iy+1]
        d = tbl[ix+1,iy+1]
        low = a+(b-a)*fu
        high = c+(d-c)*fu
        h = h+amp*(low+(high-low)*fv)
        if grad:
            gx = gx+amp*freq*6*u*(1-u)*((1-fv)*(b-a)+fv*(d-c))
            gy = gy+amp*freq*6*v*(1-v)*(high-low)
    return (h,gx,gy) if grad else h

def value_jac(x,p):
    u,v = warp(x,p)
    h,dx,dy = heights(u,v,True)
    u -= p[2]
    v -= p[3]
    return h, np.column_stack((dy*u-dx*v, (dx*u+dy*v)/p[1],dx,dy))

def starts(x,h,count=8):
    # Same input-independent initial candidates for every map. Rank by training loss.
    losses=[]
    for group in np.array_split(GRID,8):
        u,v = warp(x,group.T[:,:,None])
        losses.extend(np.mean((heights(u,v)-h)**2,axis=1))
    keep=[]
    for idx in np.argsort(losses):
        p = GRID[idx]
        if keep:
            delta = np.array(keep)-p
            delta[:,0] = (delta[:,0]+np.pi)%(2*np.pi)-np.pi
            if np.min(np.linalg.norm(delta/[.20,.12,.055,.055],axis=1)) < 1:
                continue
        keep.append(p)
        if len(keep)==count: break
    return keep

class PublicMap:
    def fit(self,x,h):
        self.calls=0
        self.tries=0
        self.loss=np.inf
        for p0 in starts(x,h):
            self.tries += 1
            def fun(p):
                self.calls+=1
                pred,self.jac=value_jac(x,p)
                return pred-h
            out=least_squares(fun,p0,jac=lambda p:self.jac,
                   bounds=([-4*np.pi,.8,-.1,-.1],[4*np.pi,1.2,.1,.1]),
                   max_nfev=64,xtol=1e-11,gtol=1e-11,ftol=1e-11)
            loss=float(np.mean(out.fun**2))
            if loss<self.loss: self.loss,self.p=loss,out.x
            if loss<1e-19: break
        return self
    def predict(self,x):
        u,v = warp(x,self.p)
        h=_value_noise(u,v,0xB5E,3,salt=3)
        m=_value_noise(u+.37,v+.61,0xB5E,3,salt=5)
        return h, 2*(h>=.5).astype(int)+(m>=.5).astype(int)

def geometry_rows(seed):
    from experiment import make_data,signature,merge,prefix,measure
    cur,hist,tests=make_data(seed)
    rows=[]
    sig=signature(cur,*tests.values())
    for n,arm,digits in [(10,'none',0),(25,'none',0),(100,'none',0),
                         (100,'fixed',0),(100,'none',8)]:
        train=prefix(cur,n) if arm=='none' else merge(cur,*hist[arm])
        x,h,b=train
        observed=h if digits==0 else np.rint(h*255)/255
        t=perf_counter()
        model=PublicMap().fit(x,observed)
        elapsed=perf_counter()-t
        rows+=measure(model,tests,seed=seed,model='geometry',layout='cross',history=arm,
                      n=len(x),bits=digits,fit_s=elapsed,train_rmse=np.sqrt(model.loss),
                      target_id=sig,train_id=signature((x,observed,b)),
                      starts=model.tries,calls=model.calls)
    return rows
