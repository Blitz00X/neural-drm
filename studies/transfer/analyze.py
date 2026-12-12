"""Clean, validate, expand the policy table, then measure paired map-level effects."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
import argparse

ROOT = Path(__file__).resolve().parent
NMAPS = 48

def load_data(root):
    out = []
    for model in ['matern','rff','geometry']:
        files = sorted((root/model).glob('*.csv'))
        assert len(files)==NMAPS
        for i,f in enumerate(files):
            d=pd.read_csv(f,float_precision='round_trip')
            assert (d.model==model).all() and (d.seed==i).all() and len(d)==20
            assert (d.ntest==2000).all()
            assert d.region.value_counts().to_dict()==dict.fromkeys('ABCD',5)
            assert np.isfinite(d.select_dtypes('number')).all().all()
            assert (d.rmse.between(0,1)&d.biome.between(0,1)&(d.r2<=1)).all()
            out.append(d)
    raw=pd.concat(out,ignore_index=True)
    assert (raw.groupby('seed').target_id.nunique()==1).all() and raw.target_id.nunique()==NMAPS
    assert (raw.groupby(['seed','model']).train_id.nunique()==5).all()
    assert (raw[raw.train_id.notna() & raw.bits.fillna(0).eq(0)].groupby(
        ['seed','history','n','layout']).train_id.nunique()==1).all()
    for _,s in raw.groupby('seed'):
        assert s[(s.history=='none') & (s.n==100) & (s.bits.fillna(0)==0)].train_id.nunique()==1
    return raw

def expand(raw):
    # All non-none rows are unconditional pooled fits. The flag denotes selection
    # on current validation only. Materialize the three distinct policies here.
    frames=[]
    keys=['seed','region']
    for m in ['matern','rff']:
        d=raw[raw.model==m]
        base=d[d.history=='none'].set_index(keys).sort_index()
        for loc in ['cross','local']:
            for arm in ['fixed','rotated']:
                pool=d[(d.layout==loc)&(d.history==arm)].set_index(keys).sort_index()
                assert pool.index.equals(base.index) and base.index.is_unique
                assert (pool.use_history==(pool.val_mse<base.val_mse).astype(int)).all()
                use=pool.use_history.astype(bool)
                for policy,active in [('ignore',np.zeros(len(use),bool)),('pool',np.ones(len(use),bool)),
                                     ('select',use.to_numpy())]:
                    table=base.copy()
                    table.loc[active,:]=pool.loc[active,:]
                    table['layout']=loc
                    table['history']=arm
                    table['policy']=policy
                    table['used']=active
                    assert (table.n==100+200*active).all()
                    if policy=='select':
                        assert (table.loc[~active,'rmse']==base.loc[~active,'rmse']).all()
                        assert (table.loc[active,'rmse']==pool.loc[active,'rmse']).all()
                    table['total_fit_s']=table.fit_s
                    if policy=='select': table['total_fit_s']+=base.validation_s+pool.validation_s
                    frames.append(table.reset_index())
    policies=pd.concat(frames,ignore_index=True)
    assert len(policies)==NMAPS*2*2*2*3*4
    return policies[['model','layout','history','policy','seed','region','n','used','rmse','r2','biome',
                     'r2_raw','clipped','total_fit_s','predict_s','train_id','target_id']]

def boot(diff):
    v=np.array(diff,float)
    assert v.shape==(NMAPS,)
    ids=np.random.default_rng(793).integers(0,len(v),size=(10000,len(v)))
    lo,hi=np.quantile(v[ids].mean(axis=1),[.025,.975])
    return dict(mean=float(v.mean()),lo=float(lo),hi=float(hi),positive=int((v>0).sum()))

def analyze(root):
    raw=load_data(root)
    g=raw[raw.model=='geometry'].copy()
    g['ok']=(g.r2>=.90)&(g.biome>=.95)
    g['bits']=g.bits.astype(int)
    t=expand(raw)
    t['ok']=(t.r2>=.90)&(t.biome>=.95)
    t.to_csv(root/'policy.csv',index=False)
    g.to_csv(root/'map_fit.csv',index=False)
    groups=['model','layout','policy','history','region']
    summary=t.groupby(groups).agg(rmse=('rmse','mean'),r2_med=('r2','median'),biome=('biome','mean'),
                    joint_count=('ok','sum'),used_count=('used','sum'),fit_ms=('total_fit_s','median'),
                    clip_frac=('clipped','mean')).reset_index()
    summary['fit_ms']*=1000
    summary.to_csv(root/'transfer_summary.csv',index=False)
    geom=g.groupby(['history','n','bits','region']).agg(rmse=('rmse','mean'),r2_med=('r2','median'),
                    biome=('biome','mean'),joint_count=('ok','sum'),fit_ms=('fit_s','median'),
                    worst_r2=('r2','min'),worst_biome=('biome','min')).reset_index()
    geom['fit_ms']*=1000
    geom.to_csv(root/'geometry_summary.csv',index=False)
    paired=[]
    for m in ['matern','rff']:
        for layout in ['cross','local']:
            for area in ['A','BC','D']:
                s=t[(t.model==m)&(t.layout==layout)&(t.region.isin(list(area)))]
                pivot=s.groupby(['seed','policy','history']).rmse.mean().unstack(['policy','history'])
                assert pivot['ignore','fixed'].equals(pivot['ignore','rotated'])
                base=pivot['ignore','fixed']
                for pol in ['pool','select']:
                    a,b=pivot[pol,'fixed'],pivot[pol,'rotated']
                    row=dict(model=m,layout=layout,area=area,policy=pol,ignore=float(base.mean()),
                             fixed=float(a.mean()),rotated=float(b.mean()))
                    for name,values in [('delta',b-a),('gain_fixed',base-a),('gain_rot',base-b)]:
                        row.update({name+'_'+k:v for k,v in boot(values).items()})
                    paired.append(row)
    effects=pd.DataFrame(paired)
    effects.to_csv(root/'paired.csv',index=False)
    d=g[g.region=='D']
    current=d[(d.n==100)&(d.bits==0)].sort_values('seed')
    fixed=d[d.n==300].sort_values('seed')
    assert len(current)==len(fixed)==NMAPS
    c,f=int(current.ok.sum()),int(fixed.ok.sum())
    verdict='STOP_AFFINE' if c>=43 else ('TRANSFER_ONLY' if f>=43 and f-c>=12 else 'UNCLEAR')
    result={'worlds':NMAPS,'raw_region_rows':len(raw),'first_metric':paired[2],
            'current_D_success':c,'fixed_D_success':f,'decision':verdict}
    assert paired[2]['area']=='BC' and paired[2]['policy']=='pool' and paired[2]['model']=='matern'
    (root/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    print(geom[geom.region=='D'].round(5).to_string(index=False))
    print(effects[effects.layout.eq('cross')].iloc[:,:11].round(5).to_string(index=False))
    print('all regions pass:',g.groupby(['history','n','bits','seed']).ok.all().groupby(level=[0,1,2]).sum())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',nargs='?',type=Path,default=ROOT/'results')
    analyze(p.parse_args().root)
