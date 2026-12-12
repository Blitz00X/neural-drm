"""Post hoc sensitivity to thresholds for the separate 96-map route experiment."""
from pathlib import Path
import numpy as np
import pandas as pd

def analyze(root=Path('results')):
    rows=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted((root/'coverage').glob('*.csv'))])
    def stats(v):
        v=v.to_numpy()
        ids=np.random.default_rng(477).integers(0,96,(10000,96))
        lo,hi=np.quantile(v[ids].mean(axis=1),[.025,.975])
        return {'effect':v.mean(),'lo':lo,'hi':hi,'wins':(v>0).sum(),'losses':(v<0).sum()}
    summary=[]
    diagnostics=[]
    for area in ['D','full']:
        d=rows[rows.region==area]
        p=d.pivot(index='seed',columns='arm',values=['rmse','biome','r2'])
        for h in [.8,.9,.95,.99]:
            for b in [.90,.95,.98,.99]:
                ok=((p.r2>=h)&(p.biome>=b)).astype(int)
                summary.append(dict(region=area,min_r2=h,min_biome=b,**ok.sum().to_dict(),
                                    **stats(ok.three100-ok.one300)))
        for name,x in [('rmse_reduction',p.rmse.one300-p.rmse.three100),
                       ('biome_gain',p.biome.three100-p.biome.one300)]:
            diagnostics.append(dict(region=area,metric=name,**stats(x)))
    s=pd.DataFrame(summary)
    s.to_csv(root/'thresholds.csv',index=False)
    z=pd.DataFrame(diagnostics)
    z.to_csv(root/'continuous.csv',index=False)
    print(s[s.region=='D'].round(4).to_string(index=False))
    print(z.round(6).to_string(index=False))
if __name__=='__main__':analyze()
