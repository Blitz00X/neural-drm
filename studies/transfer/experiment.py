"""Paired synthetic spatial transfer pilot. All arms observe only training labels."""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
import argparse
import csv
import hashlib
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from source.keyed_world import warped_world
from source.student import RFFStudent, r2_score

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "source/config.json").read_text())
REGIONS = 'ABCD'
NTEST = 2000
N = 100

def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([20261212, seed, stream]))

def coords(seed, region, stream, n):
    # Physical quadrants rotate in balanced order by seed. B,C adjacent, D opposite.
    q = (seed % 4) ^ REGIONS.index(region)
    return rng(seed, stream).uniform(0, .25, size=(n, 2)) + [.5*(q%2), .5*(q//2)]

def target(x, key):
    return (x, *warped_world(x[:, 0], x[:, 1], key, 3))

def make_data(seed, layout='cross'):
    keys = [int(v) for v in rng(seed, 0).bit_generator.random_raw(3)]
    assert len(set(keys)) == 3
    cur = target(coords(seed, 'A', 1, N), keys[0])
    tests = {r:target(coords(seed,r,100+i,NTEST),keys[0]) for i,r in enumerate(REGIONS)}
    locs = {'cross':'BC', 'local':'AA'}[layout]
    hist_x = [coords(seed, r, 2+i, N) for i,r in enumerate(locs)]
    hist = {'fixed':[target(x, keys[0]) for x in hist_x],
            'rotated':[target(x, keys[i+1]) for i,x in enumerate(hist_x)]}
    allx = np.vstack([cur[0], *hist_x, *(t[0] for t in tests.values())])
    assert len(np.unique(allx,axis=0)) == len(allx)
    return cur, hist, tests

def prefix(data, n, start=0):
    return tuple(a[start:n] for a in data)

def merge(*parts):
    return tuple(np.concatenate(col) for col in zip(*parts))

def signature(*data):
    h = hashlib.sha256()
    for part in data:
        for a in part: h.update(a.tobytes())
    return h.hexdigest()

class Matern:
    @staticmethod
    def kernel(x, y):
        d = cdist(x, y) * (np.sqrt(3)/.18)
        return (1+d)*np.exp(-d)
    def fit(self, x, h, b):
        self.x = x
        K = self.kernel(x,x)
        K.flat[::len(x)+1] += 1e-5
        self.weights = cho_solve(cho_factor(K), np.column_stack((h-.5, np.eye(4)[b])))
        return self
    def predict(self,x):
        y = self.kernel(x,self.x) @ self.weights
        return y[:,0]+.5, y[:,1:].argmax(axis=1)

def make_model(name, seed):
    if name == 'matern': return Matern()
    if name == 'rff':
        return RFFStudent(seed=seed, **{k:CONFIG[k] for k in ('n_features','gamma_grid','lam_grid')})
    raise ValueError(name)

def measure(fitted, tests, **fields):
    rows = []
    for r,(x,h,b) in tests.items():
        t = perf_counter()
        raw, labels = fitted.predict(x)
        elapsed = perf_counter()-t
        assert raw.shape == h.shape and labels.shape == b.shape
        assert np.isfinite(raw).all()
        y = np.clip(raw,0,1)
        rows.append(dict(**fields,region=r,ntest=len(x),rmse=np.sqrt(np.mean((y-h)**2)),
                         r2=r2_score(h,y),biome=np.mean(labels==b),r2_raw=r2_score(h,raw),
                         clipped=np.mean(raw!=y),predict_s=elapsed))
    return rows

def val_mse(model, val):
    x,h,_ = val
    return float(np.mean((np.clip(model.predict(x)[0],0,1)-h)**2))

def transfer(seed, name):
    rows=[]
    cur,hist,tests = make_data(seed)
    sig = signature(cur,*tests.values())
    # The validation slice is never in model fitting for the selector.
    cut = 80
    sub,val = prefix(cur,cut),prefix(cur,N,cut)
    t = perf_counter()
    base = make_model(name,seed).fit(*cur)
    fit_s = perf_counter()-t
    t = perf_counter()
    base_loss = val_mse(make_model(name,seed).fit(*sub), val)
    val_s = perf_counter()-t
    ref = measure(base,tests,seed=seed,model=name,layout='both',history='none',n=N,
                  fit_s=fit_s,validation_s=val_s,val_mse=base_loss,use_history=0,
                  target_id=sig,train_id=signature(cur))
    rows += ref
    for layout in ['cross','local']:
        other, histories, other_test = make_data(seed,layout)
        assert signature(other,*other_test.values()) == sig
        assert all(np.array_equal(a[0],b[0]) for a,b in zip(*histories.values()))
        for arm,past in histories.items():
            full=merge(cur,*past)
            t=perf_counter()
            pooled = make_model(name,seed).fit(*full)
            fit_s=perf_counter()-t
            t=perf_counter()
            pool_loss=val_mse(make_model(name,seed).fit(*merge(sub,*past)),val)
            val_s=perf_counter()-t
            rows += measure(pooled,tests,seed=seed,model=name,layout=layout,history=arm,
                            n=len(full[0]),fit_s=fit_s,validation_s=val_s,val_mse=pool_loss,
                            use_history=int(pool_loss<base_loss),target_id=sig,train_id=signature(full))
    return rows

def save_csv(path,rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix('.part').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.part').replace(path)

def one(job):
    name,seed,directory = job
    start=perf_counter()
    if name == 'geometry':
        from geometry import geometry_rows
        rows=geometry_rows(seed)
    else:
        rows=transfer(seed,name)
    save_csv(directory/name/f'{seed:03}.csv',rows)
    return name,seed,len(rows),round(perf_counter()-start,2)

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    ap=argparse.ArgumentParser()
    ap.add_argument('--models',nargs='+',default=['matern','rff','geometry'])
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--end',type=int,default=48)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--output',type=Path,default=ROOT/'results')
    a=ap.parse_args()
    jobs=[(m,s,a.output) for m in a.models for s in range(a.start,a.end)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for out in pool.map(one,jobs): print(*out,flush=True)
