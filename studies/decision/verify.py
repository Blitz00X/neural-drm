"""Independent finite counts, sequential integer checks and paired result audits."""
from collections import Counter, defaultdict
from pathlib import Path
from math import isclose,log2
import csv
import numpy as np
folder=Path(__file__).resolve().parent/'results'
def load(file):
    with (folder/(file+'.csv')).open() as f:
        return list(csv.DictReader(f))
def close(x,y):
    assert isclose(float(x),float(y),abs_tol=1e-11),(x,y)
def accuracy(c):
    vals=sorted(c,reverse=True)
    return sum(vals[:1]),sum(vals[:4])
def verify():
    seq={(row['law'],row['mode'],int(row['step'])):row for row in load('dynamics')}
    for name,c in [('A',[2,2,2,0,2,0,0,0]),('B',[4,1,1,0,1,0,0,1])]:
        table=Counter()
        for s in range(65536):
            a,b,d=[sum((s>>j)&1 for j in range(i,16,3))%2 for i in [3,4,5]]
            flips=(a*b, (1-b)*d, (1-d)*(1-a)) if name=='A' else (a*b,b*d,d*a)
            y=s%8
            obs=y^(flips[0]+2*flips[1]+4*flips[2])
            table[obs,y]+=1
        assert all(table[o,y]==1024*c[o^y] for o in range(8) for y in range(8))
        for mode in ['fresh','reset','frozen']:
            states=Counter({(1,)*8:1})
            for t in range(1,7):
                if t==1 or mode!='frozen':
                    nxt=Counter()
                    for vec,mult in states.items():
                        if t>1 and mode=='reset':
                            vec=tuple(24*v+sum(vec) for v in vec)
                        for o in range(8):
                            new=tuple(v*c[i^o] for i,v in enumerate(vec))
                            if any(new):nxt[new]+=mult
                    states=nxt
                totals=[0,0,0,0,0]
                for vec,mult in states.items():
                    n=sum(vec)
                    totals[0]+=mult*n
                    for j,count in enumerate(accuracy(vec)):totals[1+j]+=mult*count
                    for j in range(3):
                        one=sum(w for i,w in enumerate(vec) if (i>>j)&1)
                        totals[3]+=mult*min(one,n-one)
                    totals[4]+=mult*sum(w*log2(n/w) for w in vec if w)
                n,top,lists,bad,h=totals
                row=seq[name,mode,t]
                for field,expected in [('top1',top/n),('top4',lists/n),('bit_error',bad/(3*n)),('information',3-h/n)]:close(row[field],expected)
    assert len(seq)==36
    assert [len(load(k)) for k in ['orientations','linear','matched','neural']]==[64,216,5,30]
    for r in load('neural'):
        assert float(r['mlp'])<=float(r['optimal'])+1e-12
        if r['mode'] in ['A','B']:
            close(r['optimal'],seq[r['mode'],'fresh',int(r['t'])]['top1'])
    for r in load('fixed_pixels'):
        values=[int(s['correct_halves'])/2 for s in load('fixed_pairs') if (s['model'],s['layout'])==(r['model'],r['layout'])]
        assert len(values)==1797
        close(sum(values)/1797,r['accuracy'])
    for r in load('images'):
        p=[float(s['accuracy']) for s in load('masks') if (s['model'],s['layout'])==(r['model'],r['layout'])]
        close((p[0]+p[1]+p[2]+p[4])/4,r['A'])
        close((4*p[0]+p[1]+p[2]+p[4]+p[7])/8,r['B'])
    for r in load('pen'):
        if r['points'] in ['0123','0246']:
            subset=[s for s in load('pen_groups') if (s['model'],s['points'])==(r['model'],r['points'])]
            assert sum(int(s['n']) for s in subset)==3498
            close(sum(int(s['n'])*float(s['accuracy']) for s in subset)/3498,r['accuracy'])
    print('PASS: 2 x 65536 states, 36 sequential conditions, neural ceilings, paired image and pen summaries.')
if __name__=='__main__':verify()
