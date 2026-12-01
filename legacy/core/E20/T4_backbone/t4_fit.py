"""Refit all background/blackbox/node-selection inside source-group training folds.
Run python -I t4_fit.py --grid 14 (or39/118). Never reads stored fitted R4 models.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
import argparse

def fit(n):
 st,d=load_data(n); ff,mp=folds(d); opack=obs(st,d,n)
 log(f'grid {n}: loading public descriptors')
 desc=uh.load_descriptors(st,n)
 # Immutable pre-event network descriptor caches contain no event target information.
 for op,(s,fd) in desc.items():
  np.savez_compressed(OUT/f'public_descriptor_{n}_{op}.npz',**{k:v for k,v in fd.items() if isinstance(v,np.ndarray)})
 sn={int(b):float(r) for b,r in zip(st['gen_bus'],st['model_ratings'])}
 for fold in range(4):
  name=f'fit_{n}_{fold}.json'
  if (OUT/name).exists(): log(f'grid {n} fold {fold} cached complete'); continue
  tr=np.flatnonzero(ff!=fold); te=np.flatnonzero(ff==fold); dt=subset(d,tr)
  pack=(opack[0],opack[1],[opack[2][i] for i in tr])
  bgname=f'bg_{n}_{fold}.json'
  if (OUT/bgname).exists():
   bgr=json.loads((OUT/bgname).read_text(encoding='utf-8')); bg=bgr['params']
  else:
   log(f'grid {n} fold {fold} background calibration on {len(tr)} events')
   bg,sc=uh.calibrate_bg_loo_pmu(st,dt,NOISE_SEED+[fold],n,desc)
   save_json(bgname,dict(params=bg,score=sc,train_events=tr,heldout_events=te))
  ports={}
  for op in (0,1):
   pn=f'ports_{n}_{fold}_{op}.json'
   if (OUT/pn).exists(): ports[op]={int(b):v for b,v in json.loads((OUT/pn).read_text(encoding='utf-8')).items()}; continue
   log(f'grid {n} fold {fold} op {op} blackbox fitting')
   raw=bb.identify_generator_blackbox_ports(st,dt,op,noise_spec=(.001,.001,.004,.004),seed=20261130+n+fold*1000,use_eiv=True,n_harmonics=6,r2_min=.65)
   for b,info in raw.items():
    if not info['accepted']: continue
    try:
     h=bb.build_blackbox_hybrid_descriptor(*desc[op],st,op,[b],raw,bg)
     audit=s1.audit_index1_jacobian(h); ok,_=bb.verify_closed_loop_stability(h,st,list(st['bus_ids']).index(b))
     if not audit['nonsingular'] or not ok: info['accepted']=False; info['reject_reason']='index1-or-cl'
    except Exception as e: info['accepted']=False; info['reject_reason']=type(e).__name__
   ports[op]=raw; save_json(pn,raw)
  base=s1.eval_r4_loo_pmu_rmse(st,desc,pack,{0:{},1:{}},bg,fixed_buses=[])
  cand=sorted([int(b) for b in st['gen_bus'] if any(ports[o][int(b)]['accepted'] for o in (0,1))],key=lambda b:(-sn[b],b))[:25]
  indiv=[]
  for b in cand:
   sc=s1.eval_r4_loo_pmu_rmse(st,desc,pack,ports,bg,fixed_buses=[b])
   indiv.append(dict(bus=b,score=sc if np.isfinite(sc) else None,gain=(base-sc)/base if np.isfinite(sc) else None))
  pool=[x['bus'] for x in sorted(indiv,key=lambda x:x['score'] if x['score'] is not None else np.inf) if x['score'] is not None and x['score']<base][:12]
  buses=[]; cur=base; steps=[]
  while len(buses)<10 and pool:
   bs=None; bsc=cur
   for b in pool:
    sc=s1.eval_r4_loo_pmu_rmse(st,desc,pack,ports,bg,fixed_buses=buses+[b])
    if sc<bsc: bs=b; bsc=sc
   if bs is not None and (cur-bsc)/cur>=.005:
    buses.append(bs);pool.remove(bs);cur=bsc;steps.append(dict(bus=bs,score=cur))
   else:break
  audits={}
  for op in (0,1):
   h,_,au=make_hyb(st,desc,op,ports,bg,buses); audits[str(op)]=au
   np.savez_compressed(OUT/f'hybrid_{n}_{fold}_{op}.npz',**{k:v for k,v in h.items() if isinstance(v,np.ndarray)})
   hb=bb.build_blackbox_hybrid_descriptor(*desc[op],st,op,[],{},bg)
   np.savez_compressed(OUT/f'calbg_{n}_{fold}_{op}.npz',**{k:v for k,v in hb.items() if isinstance(v,np.ndarray)})
  save_json(name,dict(grid=n,fold=fold,source_fold=mp,train_events=tr,heldout_events=te,bg=bg,ports=ports,buses=buses,indiv=indiv,steps=steps,baseline_train_loo=base,selected_train_loo=cur,audits=audits))
  log(f'grid {n} fold {fold} complete selected {buses} loo {base:.6g}->{cur:.6g}')
 save_json(f'fit_complete_{n}.json',dict(grid=n,folds=4,prereg_sha256=sha(OUT/'T4_protocol.json')))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--grid',type=int,required=True,choices=[14,39,118]);a=p.parse_args();fit(a.grid)
