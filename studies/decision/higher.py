"""Stronger matching control found after the primary runs. All arithmetic is finite."""
from itertools import combinations
from math import prod
import numpy as np
from exact import write,labels,bits,metrics,channel
def run():
    a=np.array([3,2,3,0,2,2,2,2])
    b=a+(-1)**bits(labels).sum(axis=1)
    assert a.sum()==b.sum()==16
    # Equality of entropy exactly, independent of rounded logs
    assert prod(int(k)**int(k) for k in a)==prod(int(k)**int(k) for k in b)
    for r in [1,2]:
        for subset in combinations(range(3),r):
            ids=bits(labels)[:,subset]@(2**np.arange(r))
            assert np.array_equal(np.bincount(ids,weights=a),np.bincount(ids,weights=b))
    rows=[]
    for name,c in zip('CD',[a,b]):
        m=metrics(channel(c/16)/8)
        print(name,c,m,flush=True)
        rows.append(dict(law=name,counts=' '.join(map(str,c)),**m))
    write('pairwise.csv',rows)
if __name__=='__main__':run()
