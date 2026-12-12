"""UCI Optical Recognition of Handwritten Digits. No model selection on test."""
import sys,hashlib,zipfile
import numpy as np
from itertools import permutations
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from exact import write,laws,bits,labels

def load(filename):
    assert hashlib.sha256(open(filename,'rb').read()).hexdigest()=='0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0'
    with zipfile.ZipFile(filename) as z:
        train,test=[np.loadtxt(z.open('optdigits.'+s),delimiter=',') for s in ('tra','tes')]
    assert train.shape==(3823,65) and test.shape==(1797,65)
    return train[:,:64]/16,train[:,64].astype(int),test[:,:64]/16,test[:,64].astype(int)

def predict(kind,x,y,z):
    if x.shape[1]==0:return np.full(len(z),np.bincount(y).argmax())
    clf=SVC(C=10,gamma='scale') if kind=='svm' else KNeighborsClassifier(n_neighbors=3,algorithm='brute',n_jobs=1)
    return clf.fit(x,y).predict(z)
def transmit(X,Y,Z,W):
    # Predicted class index is encoded as three bits. Identity decoder.
    x,y,z,w=X[Y<8],Y[Y<8],Z[W<8],W[W<8]
    perm=np.asarray(list(permutations(range(8))))
    rows=[]
    for model in ['svm','knn']:
        pred=predict(model,x,y,z)
        cm=np.bincount(8*w+pred,minlength=64).reshape(8,8)/len(w)
        for k,p in laws.items():
            acc=p[pred^w].mean()
            allcodes=np.einsum('ijk,jk->i',p[perm[:,:,None]^perm[:,None,:]],cm)
            assert abs(allcodes[0]-acc)<1e-12
            rows.append(dict(model=model,train=len(y),test=len(w),clean=np.mean(pred==w),law=k,
                accuracy=acc,worst=allcodes.min(),best=allcodes.max()))
    write('transmit.csv',rows);print(rows,flush=True)
def images(x,y,z,w):
    rows=[];detail=[];classes=[]
    i,j=np.indices((8,8))
    setups={'columns':np.where(j<3,0,np.where(j<5,1,2)),
            'stripes':j%3,'rows':np.where(i<3,0,np.where(i<5,1,2)),
            'woven':(i+j)%3}
    for model in ['svm','knn']:
        full=predict(model,x,y,z)
        for name,assignment in setups.items():
            valid=[]
            for m in labels:
                kept=bits(m)[assignment.ravel()]==0
                guessed=full if m==0 else predict(model,x[:,kept],y,z[:,kept])
                right=guessed==w
                valid.append(right)
                detail.append(dict(model=model,layout=name,mask=int(m),pixels=int(kept.sum()),accuracy=right.mean()))
            v=np.array(valid,dtype=float)
            a,b=[p@v for p in laws.values()]
            for k,p in laws.items():
                assert np.allclose(p@bits(labels)[:,assignment.ravel()],.25)
            rows.append(dict(model=model,layout=name,clean=v[0].mean(),A=a.mean(),B=b.mean(),delta_B_A=(b-a).mean(),
                A_min_class=min(a[w==j].mean() for j in range(10)),B_min_class=min(b[w==j].mean() for j in range(10))))
            for digit in range(10):
                classes.append(dict(model=model,layout=name,digit=digit,n=(w==digit).sum(),
                    A=a[w==digit].mean(),B=b[w==digit].mean()))
            print(model,name,'A B diff',a.mean(),b.mean(),(b-a).mean(),flush=True)
    write('images.csv',rows);write('masks.csv',detail);write('classes.csv',classes)
if __name__=='__main__':
    data=load(sys.argv[1]);transmit(*data);images(*data)
