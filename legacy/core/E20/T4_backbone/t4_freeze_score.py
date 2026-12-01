"""Freeze visible-only decisions first, then independently score hidden R4 voltages.
Two explicit commands: --freeze (no hidden truth) then --score (hash-verified).
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from collections import Counter
from scipy.stats import wilcoxon
import argparse,csv,itertools

def csv_out(name,rows):
 if not rows:return
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def paired(a,b,src,seed=204040):
 # a-b MSE: negative means method a is better.
 diff=np.asarray(a)-np.asarray(b);src=np.asarray(src);u=np.unique(src)
 ds=np.array([diff[src==s].mean() for s in u]);N=len(ds)
 if N==0:return dict(clusters=0,p_one_sided=None,delta_mse=None,ci_low=None,ci_high=None,wilcoxon_event_p=None)
 if N<=16:
  signs=1-2*((np.arange(2**N)[:,None]>>np.arange(N))&1)
  vals=signs@ds/N;p=float(np.mean(vals<=ds.mean()+1e-20))
 else:
  rng=np.random.default_rng(seed);vals=(rng.choice([-1,1],size=(100000,N))@ds)/N;p=float((1+np.sum(vals<=ds.mean()))/(len(vals)+1))
 rng=np.random.default_rng(seed);boots=ds[rng.integers(0,N,size=(10000,N))].mean(1);lo,hi=np.quantile(boots,[.025,.975])
 wp=1. if np.allclose(diff,0,atol=1e-18) else float(wilcoxon(diff,alternative='less',zero_method='wilcox').pvalue)
 return dict(clusters=N,p_one_sided=p,delta_mse=float(ds.mean()),ci_low=float(lo),ci_high=float(hi),wilcoxon_event_p=wp)

def freeze():
 # No score results are read in this function. Decisions depend only on noisy core PMU LOO.
 rec=dict(version='T4-frozen-v1',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),prereg_sha256=sha(OUT/'T4_protocol.json'),allowed_data='R4 only; D_mis not needed; R6/R7 excluded',grids={},final={},prediction_commit={},code_sha256={},reason='Deep-fault SG protection cannot be established from authorized shallow development coverage; deployment stays exactly original. Candidate recipes retained for research only.')
 for n in (14,39,118):
  st,d=load_data(n); choices=[json.loads((OUT/f'choice_{n}_{f}.json').read_text(encoding='utf-8')) for f in range(4)]
  with np.load(OUT/f'linear_loo_{n}.npz') as z:ll={k:z[k] for k in z.files}
  tests={m:paired(ll[m][:,0],ll['BB-PMU'][:,0],d['source_bus']) for m in ('C02','C01')}
  counts2=Counter(c['C02'] for c in choices);cfg2=min(counts2,key=lambda k:(-counts2[k],-k))
  counts1=Counter(tuple(c['C01']) for c in choices);cfg1=min(counts1,key=lambda k:(-counts1[k],k[2],k[0]*k[1],k))
  rec['grids'][str(n)]=dict(inner_choices=choices,research_modal_C02=cfg2,research_modal_C01=cfg1,outer_visible_core_tests=tests,final_refit_performed=False)
  for name in (f'linear_predictions_{n}.npz',f'linear_loo_{n}.npz',f'ac_predictions_{n}.npz',f'ac_complete_{n}.json'):
   if (OUT/name).exists():rec['prediction_commit'][name]=sha(OUT/name)
  ap=OUT/f'ac_complete_{n}.json'
  if ap.exists():
   ac=json.loads(ap.read_text(encoding='utf-8')); rec['grids'][str(n)]['C04_scope']='mechanism-pilot' if ac['pilot'] else 'full-outer'
  else:rec['grids'][str(n)]['C04_scope']='not-executed'
 family_p={m:max(rec['grids'][str(n)]['outer_visible_core_tests'][m]['p_one_sided'] for n in (14,39,118)) for m in ('C02','C01')}
 family_p['C04']=1.0  # Incomplete/pilot C04 cannot pass the planned full-LOO gate.
 adjusted={};running=0.
 for j,m in enumerate(sorted(family_p,key=family_p.get)):
  running=max(running,min(1.,(3-j)*family_p[m]));adjusted[m]=running
 rec['gate_statistics']=dict(rule='conservative intersection-union across networks, then Holm across3 conjectures; C04 incomplete=>p1',raw_p=family_p,holm_p=adjusted,alpha=.05)
 for m in ('C02','C01','C04'):
  rec['final'][m]=dict(status='no_change',deployment='original BB-PMU reconstruction, unchanged coefficients/prior/graph/physics; do not replace existing files',research_only=True,holm_p=adjusted[m],coverage_gate_passed=False)
 rec['protocol_clarifications']={'C04':'Exact Ybus network remainder only; existing descriptor local load derivative retained. It matches constant-impedance derivative, despite constant-power static ZIP labels. No load-physics correction was made.','modal_ties':'C02 higher df first; C01 lower residual df then smaller basis; only research summary, not deployed final refit.','original_deployment':'Keep the pre-existing SG model and all its fitted files; do not deploy the cross-fitted audit models from this directory.'}
 rec['code_sha256']={p.name:sha(p) for p in OUT.glob('*.py')}
 p=save_json('T4_frozen_config.json',rec);(OUT/'T4_frozen_config.sha256').write_text(sha(p)+'  T4_frozen_config.json\n',encoding='utf-8')
 log('frozen visible-only configuration; hidden scoring not run')

def band(depth):
 if depth<.02:return 'Mild'
 if depth<.08:return 'Moderate'
 if depth<.15:return 'Transition'
 return 'Fault'

def score():
 path=OUT/'T4_frozen_config.json';expected=(OUT/'T4_frozen_config.sha256').read_text(encoding='utf-8').split()[0]
 assert sha(path)==expected
 lock=json.loads(path.read_text(encoding='utf-8'))
 for name,digest in lock['prediction_commit'].items():assert sha(OUT/name)==digest,name
 # Immutable score-start record establishes freeze preceded any hidden evaluation.
 save_json('score_started.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),freeze_sha256=expected))
 events=[];summary=[];tests=[];coverage=[];loostats=[]
 for n in (14,39,118):
  st,d=load_data(n,selection=False);si=np.array([list(st['bus_ids']).index(b) for b in st['pmu']]);ui=np.setdiff1d(np.arange(n),si)
  loadset=set(map(int,st['load_bus']));genset=set(map(int,st['gen_bus']))
  loadui=np.array([b for b in ui if int(st['bus_ids'][b]) in loadset and int(st['bus_ids'][b]) not in genset],dtype=int)
  truth=d['V'][:,PRE:]-d['V'][:,:PRE].mean(1,keepdims=True)
  depth=np.max(np.maximum(-truth,0),axis=(1,2));groups=np.array([band(v) for v in depth]);src=d['source_bus']
  coverage.append(dict(grid=n,n_events=len(depth),n_sources=len(np.unique(src)),depth_min=float(depth.min()),depth_median=float(np.median(depth)),depth_max=float(depth.max()),mild=int(np.sum(groups=='Mild')),moderate=int(np.sum(groups=='Moderate')),transition=int(np.sum(groups=='Transition')),fault=int(np.sum(groups=='Fault'))))
  with np.load(OUT/f'linear_predictions_{n}.npz') as z:pred={k:z[k] for k in z.files}
  mse={};lmse={}
  for m,p in pred.items():
   e=p-truth[:,None];mse[m]=np.mean(e[:,:,:,ui]**2,axis=(1,2,3));lmse[m]=np.mean(e[:,:,:,loadui]**2,axis=(1,2,3))
   for i in range(len(depth)):
    events.append(dict(grid=n,event=i,source=int(src[i]),band=groups[i],depth=float(depth[i]),model=m,hidden_mse=float(mse[m][i]),hidden_rmse=float(np.sqrt(mse[m][i])),load_rmse=float(np.sqrt(lmse[m][i])),peak_error=float(np.mean(np.max(abs(e[i][:,:,ui]),axis=(1,2))))))
  with np.load(OUT/f'linear_loo_{n}.npz') as z:loo={k:z[k] for k in z.files}
  for g in ('ALL','Mild','Moderate','Transition','Fault'):
   ix=np.arange(len(depth)) if g=='ALL' else np.flatnonzero(groups==g)
   for m in pred:
    row=dict(grid=n,band=g,model=m,n=len(ix),hidden_rmse=None,load_rmse=None,rel_BB_pct=None,rel_CalBG_pct=None,rel_LSE_pct=None)
    if len(ix):
     rr=float(np.sqrt(mse[m][ix].mean()));row.update(hidden_rmse=rr,load_rmse=float(np.sqrt(lmse[m][ix].mean())),rel_BB_pct=100*(rr/np.sqrt(mse['BB-PMU'][ix].mean())-1),rel_CalBG_pct=100*(rr/np.sqrt(mse['CalBG'][ix].mean())-1),rel_LSE_pct=100*(rr/np.sqrt(mse['LSE-Graph'][ix].mean())-1))
    summary.append(row)
    loostats.append(dict(grid=n,band=g,model=m,n=len(ix),lowfreq_rmse=float(np.sqrt(loo[m][ix,0].mean())) if len(ix) else None,fullfreq_rmse=float(np.sqrt(loo[m][ix,1].mean())) if len(ix) else None,onset_rmse=float(np.sqrt(loo[m][ix,2].mean())) if len(ix) else None))
   for m in ('C02','C01'):
    for ref in ('BB-PMU','CalBG','LSE-Graph'):
     tests.append(dict(grid=n,band=g,model=m,reference=ref,metric='hidden_MSE_score_only',**paired(mse[m][ix],mse[ref][ix],src[ix])))
     tests.append(dict(grid=n,band=g,model=m,reference=ref,metric='core_LOO_lowfreq_MSE',**paired(loo[m][ix,0],loo[ref][ix,0],src[ix])))
  ap=OUT/f'ac_predictions_{n}.npz'
  if ap.exists():
   with np.load(ap) as z:apred=z['C04'];abase=z['BB_PMU']
   rows=[]
   for i in range(len(depth)):
    reps=np.flatnonzero(np.isfinite(apred[i]).all(axis=(1,2)))
    if len(reps)==0:continue
    e=apred[i,reps]-truth[i];eb=abase[i,reps]-truth[i]
    ec=pred['CalBG'][i,reps]-truth[i];eg=pred['LSE-Graph'][i,reps]-truth[i]
    rows.append(dict(grid=n,event=i,source=int(src[i]),band=groups[i],replicas=len(reps),C04_rmse=float(np.sqrt(np.mean(e[:,:,ui]**2))),paired_BB_rmse=float(np.sqrt(np.mean(eb[:,:,ui]**2))),paired_CalBG_rmse=float(np.sqrt(np.mean(ec[:,:,ui]**2))),paired_LSE_rmse=float(np.sqrt(np.mean(eg[:,:,ui]**2))),C04_load_rmse=float(np.sqrt(np.mean(e[:,:,loadui]**2)))))
   csv_out(f'ac_scored_{n}.csv',rows)
   ar=[]
   for g in ('ALL','Mild','Moderate','Transition','Fault'):
    sub=rows if g=='ALL' else [r for r in rows if r['band']==g]
    rr=dict(grid=n,band=g,n=len(sub),C04_rmse=None,paired_BB_rmse=None,paired_CalBG_rmse=None,paired_LSE_rmse=None,rel_BB_pct=None,rel_CalBG_pct=None,rel_LSE_pct=None)
    if sub:
     for k in ('C04_rmse','paired_BB_rmse','paired_CalBG_rmse','paired_LSE_rmse'):rr[k]=float(np.sqrt(np.mean([r[k]**2 for r in sub])))
     for ref in ('BB','CalBG','LSE'):rr['rel_'+ref+'_pct']=100*(rr['C04_rmse']/rr['paired_'+ref+'_rmse']-1)
    ar.append(rr)
   csv_out(f'ac_summary_{n}.csv',ar)
 csv_out('T4_per_event_scores.csv',events);csv_out('T4_hidden_score_summary.csv',summary);csv_out('T4_paired_test.csv',tests);csv_out('T4_core_pmu_loo_summary.csv',loostats)
 save_json('T4_dev_coverage.json',coverage);save_json('score_complete.json',dict(freeze_sha256=expected,n_event_method_rows=len(events),coverage=coverage))
 log('independent hidden scoring complete; no model changes allowed')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--score',action='store_true');a=p.parse_args()
 if a.freeze and a.score:raise ValueError('run freeze and score as separate processes')
 if a.freeze:freeze()
 elif a.score:score()
 else:p.error('choose --freeze or --score')
