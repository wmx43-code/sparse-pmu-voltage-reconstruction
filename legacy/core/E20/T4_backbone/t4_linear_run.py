"""Nested core-PMU selection and cross-fitted linear predictions; no hidden scoring."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from t4_linear import *
import argparse,csv

def load_hyb(n,fold,op,cal=False):
 with np.load(OUT/f'{"calbg" if cal else "hybrid"}_{n}_{fold}_{op}.npz',allow_pickle=False) as z:h={k:z[k] for k in z.files}
 h['zero_time_constants']=int(np.sum(h['mass']==0));return h

def loss(pred,target):
 e=pred-target
 return [float(np.mean(np.sum((e@Q.T)**2,axis=-1)/NT)),float(np.mean(e*e)),float(np.mean(e[:,:16]**2))]

def run(n):
 st,d=load_data(n);ff,mp=folds(d);si,holds,ob=obs(st,d,n);nb=n;ne=len(d['op'])
 names=['BB-PMU','CalBG','LSE-Graph','BB-GLS','C02-36','C02','C01']
 preds={k:np.zeros((ne,4,NT,n)) for k in names};loo={k:np.zeros((ne,3)) for k in names}
 graphfull=graph_operator(st,si);gr={h:graph_operator(st,np.delete(si,h)) for h in holds}
 grids={o:s1.operating_grid(st,o)[0] for o in (0,1)}
 diagnostics=[];choices=[]
 for fold in range(4):
  tr=np.flatnonzero(ff!=fold);te=np.flatnonzero(ff==fold);trainset=set(tr.tolist())
  if not (OUT/f'fit_{n}_{fold}.json').exists():
   log(f'linear grid {n} deferred at unavailable training fold {fold}; completed folds preserved');return
  cache=OUT/f'linear_fold_{n}_{fold}.npz';meta=OUT/f'linear_fold_{n}_{fold}.json'
  cachekey=dict(fit_sha=sha(OUT/f'fit_{n}_{fold}.json'),solver_sha=sha(OUT/'t4_linear.py'),runner_sha=sha(__file__),prereg_sha=sha(OUT/'T4_protocol.json'))
  if cache.exists() and meta.exists():
   cm=json.loads(meta.read_text(encoding='utf-8'))
   if cm['cachekey']==cachekey:
    with np.load(cache) as z:
     for k in names:preds[k][te]=z['pred_'+k];loo[k][te]=z['loo_'+k]
    diagnostics.extend(cm['diagnostics']);choices.append(cm['choice']);log(f'linear grid {n} fold {fold} restored complete prefix');continue
  fold_diag_start=len(diagnostics)
  log(f'linear grid {n} fold {fold} build dictionaries')
  hybs={};solvers={};Xs={};Xb={}
  for op in (0,1):
   h=load_hyb(n,fold,op);hb=load_hyb(n,fold,op,True)
   sol=s1.dp.trapezoid_solver(h,.005);sb=s1.dp.trapezoid_solver(hb,.005)
   for source in np.unique(d['source_bus']):
    ib=list(st['bus_ids']).index(source);Xs[(op,int(source))]=build_basis(h,sol,grids[op],ib,n)
    Xb[(op,int(source))]=build_basis(hb,sb,grids[op],ib,n)
  score2={edf:[] for edf in C02_GRID};score1={cfg:[] for cfg in C01_GRID}
  # Each train event equal weight, holds and replicas averaged inside the event.
  for i in tr:
   op,src,yv,ya,_=ob[i];X=Xs[(op,src)]
   l2={edf:[] for edf in C02_GRID};l1={cfg:[] for cfg in C01_GRID}
   for h in holds:
    kp=np.delete(np.arange(len(si)),h);keep=si[kp]
    base=LinearEstimator(X,keep)
    au=base.diagnostics([si[h]]);au.update(grid=n,fold=fold,event=int(i),source=src,hold=int(si[h]),stage='inner-design',model='BB-PMU')
    diagnostics.append(au)
    for edf in C02_GRID:
     m=LinearEstimator(X,keep,'C02',edf);p=m.predict(yv[:,:,kp],ya[:,:,kp],[si[h]])[:,:,0]
     l2[edf].append(loss(p,yv[:,:,h])[0])
    for cfg in C01_GRID:
     m=c01(X,keep,st,*cfg);p=m.predict(yv[:,:,kp],ya[:,:,kp],[si[h]])[:,:,0]
     l1[cfg].append(loss(p,yv[:,:,h])[0])
   for edf in C02_GRID:score2[edf].append(float(np.mean(l2[edf])))
   for cfg in C01_GRID:score1[cfg].append(float(np.mean(l1[cfg])))
  cfg2=min(C02_GRID,key=lambda e:(np.mean(score2[e]),-e))
  cfg1=min(C01_GRID,key=lambda c:(np.mean(score1[c]),c[2],c[0]*c[1]))
  choice=dict(grid=n,fold=fold,C02=cfg2,C01=cfg1,C02_scores={str(e):float(np.mean(v)) for e,v in score2.items()},C01_scores={str(c):float(np.mean(v)) for c,v in score1.items()},train_events=tr,heldout_events=te)
  choices.append(choice);save_json(f'choice_{n}_{fold}.json',choice)
  log(f'linear grid {n} fold {fold} selected C02={cfg2} C01={cfg1}')
  for i in te:
   op,src,yv,ya,_=ob[i];X=Xs[(op,src)];XB=Xb[(op,src)]
   def models(keep):
    return {'BB-PMU':LinearEstimator(X,keep),'CalBG':LinearEstimator(XB,keep),'BB-GLS':LinearEstimator(X,keep,'BB-GLS'),
            'C02-36':LinearEstimator(X,keep,'C02',36),'C02':LinearEstimator(X,keep,'C02',cfg2),'C01':c01(X,keep,st,*cfg1)}
   for key,m in models(si).items():
    preds[key][i]=m.predict(yv,ya,np.arange(n))
    au=m.diagnostics(np.setdiff1d(np.arange(n),si));au.update(grid=n,fold=fold,event=int(i),source=src,hold=-1,stage='outer-all-core',model=key);diagnostics.append(au)
   preds['LSE-Graph'][i]=np.einsum('rts,ns->rtn',yv,graphfull)
   errs={k:[] for k in names}
   for h in holds:
    kp=np.delete(np.arange(len(si)),h);keep=si[kp]
    for key,m in models(keep).items():
     p=m.predict(yv[:,:,kp],ya[:,:,kp],[si[h]])[:,:,0];errs[key].append(loss(p,yv[:,:,h]))
     au=m.diagnostics([si[h]]);au.update(grid=n,fold=fold,event=int(i),source=src,hold=int(si[h]),stage='outer-loo',model=key);diagnostics.append(au)
    gp=np.einsum('rts,s->rt',yv[:,:,kp],gr[h][si[h]])
    errs['LSE-Graph'].append(loss(gp,yv[:,:,h]))
   for k in names:loo[k][i]=np.mean(errs[k],axis=0)
  # Checkpoint complete folds only; caches bind the fitted fold, solver and protocol hashes.
  np.savez_compressed(cache,**{'pred_'+k:preds[k][te] for k in names},**{'loo_'+k:loo[k][te] for k in names})
  save_json(meta.name,dict(cachekey=cachekey,choice=choice,diagnostics=diagnostics[fold_diag_start:]))
  save_json(f'linear_progress_{n}.json',dict(completed_fold=fold,choices=choices))
 np.savez_compressed(OUT/f'linear_predictions_{n}.npz',**preds)
 np.savez_compressed(OUT/f'linear_loo_{n}.npz',**loo)
 save_json(f'linear_diagnostics_{n}.json',diagnostics)
 save_json(f'linear_complete_{n}.json',dict(grid=n,choices=choices,input_sha256=sha(s1.R4/f'events_{n}.npz'),prereg_sha256=sha(OUT/'T4_protocol.json')))
 log(f'linear grid {n} complete')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--grid',type=int,required=True,choices=[14,39,118]);a=p.parse_args();run(a.grid)
