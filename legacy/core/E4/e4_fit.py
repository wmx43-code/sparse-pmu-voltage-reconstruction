"""One shared nonlinear calibrator; source, operating-point, and meter held-out checks."""
from e4_data import *
sys.path.insert(0,'F:/claude1/tmp/e4_ml')
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor
import pickle,argparse

CONFIGS=[dict(max_leaf_nodes=7,max_depth=3,max_iter=120),dict(max_leaf_nodes=15,max_depth=4,max_iter=200),dict(max_leaf_nodes=15,max_depth=4,max_iter=400)]

def make_inputs(f,event_features):
    scale=np.maximum(abs(f[:,:,5])+f[:,:,6]+abs(f[:,:,7]),1e-12)
    ev=np.broadcast_to(event_features[:,None,:],(*f.shape[:2],3))
    x=np.concatenate([np.arcsinh(f/scale[:,:,None]),np.log10(scale[:,:,None]),np.arcsinh(ev)],axis=-1)
    return x,scale

def model(config):
    return HistGradientBoostingRegressor(**config,learning_rate=.05,l2_regularization=10,min_samples_leaf=500,
        early_stopping=False,random_state=4004)

def run_cv(job):
    ci,regime=job;d=read_npz(HERE4/'E4_development.npz');x,scale=make_inputs(d['features'],d['event_features'])
    g=2*d['target'][:,:,0]-d['target'][:,:,1];y=g/scale;nr,nm=x.shape[:2];xx=x.reshape(-1,x.shape[-1]);yy=y.ravel()
    catalog=json.loads((e2.HERE/'E2_catalog.json').read_text(encoding='utf-8'))
    if regime=='source':
        vals=sorted(set(d['source']));folds=np.broadcast_to(np.array([vals.index(v)%3 for v in d['source']])[:,None],(nr,nm))
    elif regime=='schedule':
        vals=sorted(set(d['schedule']));folds=np.broadcast_to(np.array([vals.index(v)%3 for v in d['schedule']])[:,None],(nr,nm))
    else:
        # All configurations of a meter stay together, including Q noise levels.
        labs=list(dict.fromkeys(r['label'] for r in catalog));folds=np.broadcast_to(np.array([labs.index(r['label'])%3 for r in catalog])[None,:],(nr,nm))
    pred=np.zeros_like(y);train_noise=(np.arange(nr)%NREPS)<8
    for fold in range(3):
        tr=(folds!=fold)&train_noise[:,None];va=folds==fold
        m=model(CONFIGS[ci]);m.fit(xx[tr.ravel()],yy[tr.ravel()]);pred[va]=m.predict(xx[va.ravel()])
        print('CV',ci,regime,fold,flush=True)
    pred*=scale;rows=[]
    for kind in ('V','I','Q'):
        ids=[j for j,r in enumerate(catalog) if r['kind']==kind and r['q_sigma']==.05]
        expected=pred[:,ids].mean(0);actual=g[:,ids].mean(0)
        rows.append(dict(config=ci,regime=regime,kind=kind,sign_accuracy=float(np.mean(np.sign(expected)==np.sign(actual))),
            spearman=float(spearmanr(expected,actual).statistic),record_accuracy=float(np.mean(np.sign(pred[:,ids])==np.sign(g[:,ids]))),
            normalized_mse=float(np.mean(((pred[:,ids]-g[:,ids])/scale[:,ids])**2))))
    np.savez_compressed(HERE4/f'E4_oof_{ci}_{regime}.npz',gain=pred)
    return rows

def main():
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in pool.map(run_cv,[(i,k) for i in range(len(CONFIGS)) for k in ('source','schedule','meter')]):rows+=r
    write_csv(HERE4/'E4_grouped_cv.csv',rows)
    ranking=[]
    for ci in range(len(CONFIGS)):
        r=[a for a in rows if a['config']==ci]
        ranking.append(dict(config=ci,passes=sum(a['sign_accuracy']>=.8 and a['spearman']>=.5 for a in r),
            minimum_rho=min(a['spearman'] for a in r),minimum_sign=min(a['sign_accuracy'] for a in r),loss=float(np.mean([a['normalized_mse'] for a in r]))))
    ranking.sort(key=lambda r:(-r['passes'],-r['minimum_rho'],-r['minimum_sign'],r['loss']))
    write_json(HERE4/'E4_selection.json',dict(ranking=ranking,configs=CONFIGS))
    print(json.dumps(rows,indent=2));print('SELECTION',json.dumps(ranking),flush=True)

if __name__=='__main__':main()
