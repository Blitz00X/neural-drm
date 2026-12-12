"""Regenerate a deterministic sample from each study, without replacing any stored results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import math
import experiment
import sensitivity
import route_control
import landscapes
import numpy as np

def compare(a,b):
    def read(p):
        with p.open() as f:return list(csv.DictReader(f))
    x,y=read(a),read(b)
    assert len(x)==len(y)
    for r,s in zip(x,y):
        assert r.keys()==s.keys()
        for k,u in r.items():
            if k in ('fit_s','validation_s','predict_s'):continue
            v=s[k]
            if u!=v:assert math.isclose(float(u),float(v),abs_tol=1e-9,rel_tol=1e-8),(a,k,u,v)
    print('Replayed',a,len(x))
if __name__=='__main__':
    with TemporaryDirectory(dir='.') as tmp:
        tmp=Path(tmp)
        for model in ['matern','rff','geometry']:
            experiment.one((model,29,tmp))
            compare(Path('results')/model/'029.csv',tmp/model/'029.csv')
        sensitivity.one((1040,tmp/'sensitivity'))
        compare(Path('results/sensitivity/1040.csv'),tmp/'sensitivity/1040.csv')
        route_control.run((2045,tmp/'coverage'))
        compare(Path('results/coverage/2045.csv'),tmp/'coverage/2045.csv')
        landscapes.run((2045,tmp))
        compare(Path('results/landscapes/2045.csv'),tmp/'landscapes/2045.csv')
