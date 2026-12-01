"""Shared residual-to-physics learning, augmented by label-invariant port geometry."""
from pathlib import Path
import sys
HERE5=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE5.parent/'E4'))
from e4_fit import *
from scipy.sparse.csgraph import shortest_path

CONFIGS5=[dict(max_leaf_nodes=7,max_depth=3,max_iter=120),dict(max_leaf_nodes=15,max_depth=4,max_iter=200)]

def geometry(st,source):
    buses=list(st['bus_ids']);n=len(buses);s=buses.index(source)
    edges=np.array([[buses.index(i),buses.index(j)] for i,j in zip(st['edge_from'],st['edge_to'])])
    incidence=np.zeros((len(edges),n));incidence[np.arange(len(edges)),edges[:,0]]=1;incidence[np.arange(len(edges)),edges[:,1]]=-1
    L=incidence.T@(incidence/np.maximum(abs(st['line_x']),1e-8)[:,None]);G=np.linalg.pinv(L,hermitian=True)
    resistance=np.diag(G)[:,None]+np.diag(G)[None,:]-2*G;resistance/=max(float(np.mean(resistance)),1e-15)
    cat=json.loads((e2.HERE/'E2_catalog.json').read_text(encoding='utf-8'));out=[]
    for r in cat:
        label=r['label']
        if r['kind']=='I':ends=[int(x) for x in label[1:].split('@')[0].split('-')]
        else:ends=[int(label[1:])]*2
        a,b=[buses.index(v) for v in ends]
        out.append([float(s==a),float(s==b),resistance[s,a],resistance[s,b],float(source in st['pmu']),float(source in st['gen_bus'])])
    return np.array(out)

def inputs5(f,ev,geo,anchor,geom):
    x,scale=make_inputs(f,ev)
    if geom:x=np.concatenate([x,geo],axis=-1)
    prior=f[:,:,7] if anchor else np.zeros_like(scale)
    return x,scale,prior

def development():
    d=read_npz(HERE4/'E4_development.npz');meta=json.loads((HERE4/'E4_development_manifest.json').read_text(encoding='utf-8'))['event_manifest']
    st,_=old.old_data();geo=[]
    for r in meta:geo.extend([geometry(st,r['source'])]*NREPS)
    np.savez_compressed(HERE5/'E5_geometry.npz',geometry=np.array(geo))

def cv5(job):
    ci,anchor,geom,regime=job;d=read_npz(HERE4/'E4_development.npz');geo=read_npz(HERE5/'E5_geometry.npz')['geometry']
    x,scale,prior=inputs5(d['features'],d['event_features'],geo,anchor,geom);g=2*d['target'][:,:,0]-d['target'][:,:,1];y=(g-prior)/scale
    nr,nm=x.shape[:2];xx=x.reshape(-1,x.shape[-1]);yy=y.ravel();catalog=json.loads((e2.HERE/'E2_catalog.json').read_text(encoding='utf-8'))
    if regime in ('source','schedule'):
        vals=sorted(set(d[regime]));folds=np.broadcast_to(np.array([vals.index(v)%3 for v in d[regime]])[:,None],(nr,nm))
    else:
        labs=list(dict.fromkeys(r['label'] for r in catalog));folds=np.broadcast_to(np.array([labs.index(r['label'])%3 for r in catalog])[None,:],(nr,nm))
    pred=np.zeros_like(y);noise=(np.arange(nr)%NREPS)<8
    for fold in range(3):
        tr=(folds!=fold)&noise[:,None];va=folds==fold;m=model(CONFIGS5[ci]);m.fit(xx[tr.ravel()],yy[tr.ravel()]);pred[va]=m.predict(xx[va.ravel()])
    pred=pred*scale+prior;rows=[]
    for kind in ('V','I','Q'):
        ids=[j for j,r in enumerate(catalog) if r['kind']==kind and r['q_sigma']==.05];pp=pred[:,ids].mean(0);aa=g[:,ids].mean(0)
        rows.append(dict(config=ci,anchor=anchor,geometry=geom,regime=regime,kind=kind,sign_accuracy=float(np.mean(np.sign(pp)==np.sign(aa))),
            spearman=float(spearmanr(pp,aa).statistic),record_accuracy=float(np.mean(np.sign(pred[:,ids])==np.sign(g[:,ids]))),normalized_mse=float(np.mean(((pred[:,ids]-g[:,ids])/scale[:,ids])**2))))
    print('E5 CV',ci,anchor,geom,regime,flush=True)
    np.savez_compressed(HERE5/f'E5_oof_{ci}_{int(anchor)}_{int(geom)}_{regime}.npz',gain=pred)
    return rows

def main():
    development();jobs=[(ci,anchor,geom,regime) for ci in (0,1) for anchor,geom in ((True,False),(False,True),(True,True)) for regime in ('source','schedule','meter')]
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in pool.map(cv5,jobs):rows+=r
    write_csv(HERE5/'E5_cv.csv',rows);ranking=[]
    for ci,anchor,geom in dict.fromkeys(j[:3] for j in jobs):
        rr=[r for r in rows if r['config']==ci and r['anchor']==anchor and r['geometry']==geom]
        ranking.append(dict(config=ci,anchor=anchor,geometry=geom,passes=sum(r['sign_accuracy']>=.8 and r['spearman']>=.5 for r in rr),
            min_rho=min(r['spearman'] for r in rr),min_sign=min(r['sign_accuracy'] for r in rr),loss=float(np.mean([r['normalized_mse'] for r in rr]))))
    ranking.sort(key=lambda r:(-r['passes'],-r['min_rho'],-r['min_sign'],r['loss']))
    write_json(HERE5/'E5_selection.json',ranking);print(json.dumps(ranking,indent=2),flush=True)
if __name__=='__main__':main()
