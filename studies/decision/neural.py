"""Train on random samples, score the complete finite distribution."""
import numpy as np
import warnings
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from exact import laws, bits, labels, channel, metrics, write

def experiment(mode,t,seed):
    p=laws.get(mode,np.eye(8)[0] if mode=='clean' else np.ones(8)/8)
    rng=np.random.default_rng(2920+seed)
    n=8192
    y=rng.integers(0,8,n)
    x=y[:,None]^rng.choice(8,(n,t),p=p)
    weights=np.full((1,8),1/8)
    for _ in range(t):
        weights=(weights[:,None,:]*channel(p)[None,:,:]).reshape(-1,8)
    all_codes=np.arange(8**t)
    # Index histories most significant symbol first, least significant bit first inside each.
    history=all_codes[:,None]//(8**np.arange(t)[::-1])%8
    encode=lambda a: bits(a).reshape(len(a),3*t)*2.-1.
    index=x@(8**np.arange(t)[::-1])
    assert np.array_equal(history[index],x)
    table=np.bincount(8*index+y,minlength=len(history)*8).reshape(-1,8)
    mlp=MLPClassifier(hidden_layer_sizes=(32,32),batch_size=256,max_iter=40,
                      learning_rate_init=.003,n_iter_no_change=41,random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        mlp.fit(encode(x),y)
    assert mlp.n_iter_==40
    top=mlp.predict_proba(encode(history)).argsort(axis=1)[:,::-1]
    chosen=np.take_along_axis(weights,top,axis=1)
    opt=metrics(weights)
    score=chosen[:,0].sum()
    assert score<=opt['top1']+1e-10
    return dict(mode=mode,t=t,seed=seed,optimal=opt['top1'],mlp=score,
                count=weights[all_codes,table.argmax(axis=1)].sum(),gap=opt['top1']-score,
                top4=chosen[:,:4].sum(),optimal4=opt['top4'])
def run():
    rows=[]
    for mode,t in [('clean',1),('uninformative',1),('A',1),('B',1),('A',3),('B',3)]:
        subset=[experiment(mode,t,s) for s in range(5)]
        print(mode,t,[(k,round(np.mean([r[k] for r in subset]),6)) for k in ['optimal','mlp','count','gap','top4','optimal4']],flush=True)
        rows.extend(subset)
    write('neural.csv',rows)
if __name__=='__main__':run()
