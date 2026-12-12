"""Independent application control on UCI PenDigits. Requires gzip for .Z."""
import sys,zipfile,hashlib,subprocess
import numpy as np
from itertools import combinations
from exact import write
from application import predict

def load_pen(path):
    assert hashlib.sha256(open(path,'rb').read()).hexdigest()=='1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64'
    with zipfile.ZipFile(path) as z:
        train,test=[np.loadtxt(z.open('pendigits.'+s),delimiter=',') for s in ('tra','tes')]
        meta=subprocess.run(['gzip','-dc'],input=z.read('pendigits-orig.tes.Z'),stdout=subprocess.PIPE,check=True).stdout
    assert train.shape==(7494,17) and test.shape==(3498,17)
    comments=np.array([line.split()[1:] for line in meta.splitlines() if line.startswith(b'.COMMENT')],int)
    assert np.array_equal(comments[:,0],test[:,16])
    groups=comments[:,1]
    assert len(np.unique(groups))==14
    return train[:,:16]/100,train[:,16].astype(int),test[:,:16]/100,test[:,16].astype(int),groups

def run(path):
    x,y,z,w,g=load_pen(path)
    results=[]; detail=[]
    for model in ['svm','knn']:
        for chosen in combinations(range(8),4):
            if 0 not in chosen:continue
            name=''.join(map(str,chosen))
            if model=='svm' and name not in ['0123','0246']:continue
            keep=np.repeat(np.isin(np.arange(8),chosen),2)
            assert keep.sum()==8
            scores=np.stack([predict(model,x[:,mask],y,z[:,mask])==w for mask in (keep,~keep)]).mean(axis=0)
            results.append(dict(model=model,points=name,changes=int(np.diff(keep).astype(int).sum()),accuracy=scores.mean()))
            if name in ['0123','0246']:
                print(model,name,scores.mean(),flush=True)
                for val in np.unique(g):
                    detail.append(dict(model=model,points=name,group=val,n=(g==val).sum(),accuracy=scores[g==val].mean()))
    write('pen.csv',results);write('pen_groups.csv',detail)
if __name__=='__main__':run(sys.argv[1])
