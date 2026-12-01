"""C04 runner: full paired four-replica evaluation or explicitly limited mechanism pilot.
Pilot subset is deterministic by source-fold and event index, never by hidden error/depth.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from t4_linear import *
from t4_linear_run import load_hyb,loss
from t4_ac import *
import argparse

def run(n,pilot=False):
 st,d=load_data(n);ff,mp=folds(d);si,holds,ob=obs(st,d,n)
 if pilot:
  # Two op strata per outer fold, lowest-index held-out event; one paired replica,
  # one static LOO station. This pilot is NOT a substitute for full development LOO.
  indices=[]
  for fold in range(4):
   for op in (0,1):indices.append(int(np.flatnonzero((ff==fold)&(d['op']==op))[0]))
  hs=[holds[0]];reps=[0]
 else:indices=list(range(len(d['op'])));hs=holds;reps=list(range(4))
 save_json(f'ac_design_{n}.json',dict(grid=n,pilot=pilot,event_indices=indices,hold_indices=hs,noise_replicas=reps,selection='predefined indices only; never outcome-based',max_gn=5,prereg_sha256=sha(OUT/'T4_protocol.json')))
 grids={o:s1.operating_grid(st,o)[0] for o in (0,1)}
 records=[];pred=np.full((len(d['op']),4,NT,n),np.nan);base=np.full_like(pred,np.nan);loos=[]
 for i in indices:
  fold=int(ff[i]);op,src,yv,ya,_=ob[i]
  if not (OUT/f'fit_{n}_{fold}.json').exists():log(f'C04 grid {n} deferred at unavailable fold {fold}; completed event prefixes preserved');return
  cache=OUT/f'ac_event_{n}_{i}.npz';meta=OUT/f'ac_event_{n}_{i}.json'
  key=dict(fit_sha=sha(OUT/f'fit_{n}_{fold}.json'),solver_sha=sha(OUT/'t4_ac.py'),runner_sha=sha(__file__),pilot=pilot,holds=hs,replicas=reps)
  if cache.exists() and meta.exists():
   cm=json.loads(meta.read_text(encoding='utf-8'))
   if cm['cachekey']==key:
    with np.load(cache) as z:pred[i]=z['C04'];base[i]=z['BB_PMU']
    records.extend(cm['records']);loos.extend(cm['loo']);log(f'C04 grid {n} event {i} restored complete prefix');continue
  start_records=len(records);start_loo=len(loos)
  h=load_hyb(n,fold,op);solver=s1.dp.trapezoid_solver(h,.005)
  ib=list(st['bus_ids']).index(src);X=build_basis(h,solver,grids[op],ib,n);scale=.04/abs(grids[op].z[ib,ib]*grids[op].v0[ib])
  replay=ACReplay(h,st,op,src,scale);m=LinearEstimator(X,si);coef=m.coefficients(yv,ya)
  for r in reps:
   pp,rec=fit_ac(replay,X,si,yv[r],ya[r],coef[r]);rec.update(grid=n,event=i,fold=fold,source=src,replica=r,hold=-1)
   records.append(rec);pred[i,r]=pp[:,:n];base[i,r]=m.predict(yv[r:r+1],ya[r:r+1],np.arange(n))[0]
  for hh in hs:
   kp=np.delete(np.arange(len(si)),hh);keep=si[kp];m=LinearEstimator(X,keep);coef=m.coefficients(yv[:,:,kp],ya[:,:,kp])
   for r in reps:
    pp,rec=fit_ac(replay,X,keep,yv[r][:,kp],ya[r][:,kp],coef[r]);rec.update(grid=n,event=i,fold=fold,source=src,replica=r,hold=int(si[hh]))
    records.append(rec)
    basep=m.predict(yv[r:r+1][:,:,kp],ya[r:r+1][:,:,kp],[si[hh]])[0,:,0]
    loos.append(dict(event=i,hold=int(si[hh]),replica=r,C04=loss(pp[None,:,si[hh]],yv[r:r+1,:,hh]),BB_PMU=loss(basep[None],yv[r:r+1,:,hh])))
  np.savez_compressed(cache,C04=pred[i],BB_PMU=base[i])
  save_json(meta.name,dict(cachekey=key,records=records[start_records:],loo=loos[start_loo:]))
  save_json(f'ac_progress_{n}.json',dict(last_event=i,records=records,loo=loos))
  log(f'C04 grid {n} event {i} completed; fallback {sum(x["fallback"] for x in records)}/{len(records)}')
 np.savez_compressed(OUT/f'ac_predictions_{n}.npz',C04=pred,BB_PMU=base)
 save_json(f'ac_complete_{n}.json',dict(grid=n,pilot=pilot,records=records,loo=loos,event_indices=indices))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--grid',type=int,required=True,choices=[14,39,118]);p.add_argument('--pilot',action='store_true');a=p.parse_args();run(a.grid,a.pilot)
