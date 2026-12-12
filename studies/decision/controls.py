"""Post hoc controls. Same image count, matched visible area and no blank images."""
from application import load,predict
from exact import write,OUT
from itertools import product
from collections import defaultdict
import numpy as np
import sys,csv

def patterns():
    masks=defaultdict(dict)
    for row in csv.DictReader((OUT/'masks.csv').open()):
        masks[row['model'],row['layout']][int(row['mask'])]=float(row['accuracy'])
    result=[]
    for law in csv.DictReader((OUT/'matched.csv').open()):
        p=np.fromstring(law['counts'],sep=' ')/8
        for (model,layout),acc in masks.items():
            score=sum(p[m]*acc[m] for m in range(8))
            result.append(dict(model=model,layout=layout,counts=law['counts'],p_blank=p[7],accuracy=score))
    write('all_laws.csv',result)

def fixed_budget(data):
    x,y,z,w=data
    i,j=np.indices((8,8))
    layouts={'vertical':j<4,'horizontal':i<4,'diagonal':(i<4)==(j<4),
             'alternate columns':j%2==0,'alternate rows':i%2==0,'checkerboard':(i+j)%2==0}
    rows=[];details=[];classes=[]
    for name,region in layouts.items():
        assert region.sum()==32
        for model in ('svm','knn'):
            predictions=[]
            for side in (0,1):
                kept=region.ravel()==side
                pred=predict(model,x[:,kept],y,z[:,kept])
                predictions.append(pred)
            ok=(np.array(predictions)==w)
            avg=ok.mean(axis=0)
            rows.append(dict(layout=name,model=model,first=ok[0].mean(),second=ok[1].mean(),
                             accuracy=avg.mean(),both=ok.all(axis=0).sum(),neither=(~ok.any(axis=0)).sum()))
            for digit in range(10):
                classes.append(dict(layout=name,model=model,digit=digit,n=(w==digit).sum(),accuracy=avg[w==digit].mean()))
            for k,score in enumerate(avg):
                details.append(dict(layout=name,model=model,index=k,correct_halves=int(2*score)))
            print(name,model,avg.mean(),flush=True)
    write('fixed_pixels.csv',rows);write('fixed_classes.csv',classes);write('fixed_pairs.csv',details)
if __name__=='__main__':
    patterns()
    fixed_budget(load(sys.argv[1]))
