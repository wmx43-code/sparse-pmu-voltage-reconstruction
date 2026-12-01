"""Separate visible-only freeze and hash-verified hidden development scoring."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t6_common import *
from t6_pal import PortSpace
import argparse,csv

def csvout(name,rows):
    if not rows:return
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def paired(a,b,sources):
    a,b,sources=np.asarray(a),np.asarray(b),np.asarray(sources)
    u=np.unique(sources);dif=a-b
    ds=np.array([dif[sources==s].mean() for s in u]);nn=len(ds)
    if not nn:return dict(clusters=0,p_one_sided=None,delta_mse=None,ci_low=None,ci_high=None)
    signs=1-2*((np.arange(2**nn)[:,None]>>np.arange(nn))&1)
    vals=signs@ds/nn;observed=ds.mean()
    tol=32*np.finfo(float).eps*max(np.sum(abs(ds))/nn,np.finfo(float).tiny)
    p=float(np.mean(vals<=observed+tol))
    rng=np.random.default_rng([20261130,20606,nn]);boots=ds[rng.integers(0,nn,size=(10000,nn))].mean(1)
    lo,hi=np.quantile(boots,[.025,.975])
    return dict(clusters=nn,p_one_sided=p,delta_mse=float(observed),ci_low=float(lo),ci_high=float(hi))

def band(dep):
    return 'Mild' if dep<.02 else 'Moderate' if dep<.08 else 'Transition' if dep<.15 else 'Fault'

def dependencies_ok():
    oldn=assert_old_unchanged()
    dep=readj(BASE/'T4_dependency_hashes.json')
    bad=[p for p,h in dep.items() if sha(p)!=h]
    assert not bad,('old34 changed',bad)
    return dict(snapshot_files=oldn,old_dependency_files=len(dep),unchanged=True)

def freeze(cohorts):
    assert all(c in ROOTS for c in cohorts)
    assert set(cohorts)>={'R4','D_mis'}
    path=OUT/'T6_frozen_config.json';assert not path.exists(),'refuse overwrite'
    run=readj(OUT/'run_lock_v2.json')
    assert sha(OUT/'T6_protocol.json')==run['hashes']['protocol']
    for p,h in run['hashes']['code'].items():assert sha(OUT/p)==h
    rec=dict(version='T6-PAL-v1-frozen',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        cohorts=cohorts,protocol_sha=sha(OUT/'T6_protocol.json'),run_lock_sha=sha(OUT/'run_lock_v2.json'),
        final_status='no_change',deployment='Keep original deployed SG implementation and fitted parameters exactly unchanged.',
        status_reason='Development candidate only; no untouched confirmation; IBR absent; finite-depth invariant is conditional on constant-Z and known ports.',
        commits={},choices={},visible_tests={},old_integrity=dependencies_ok(),
        evidence='R4/D_mis grouped development; any D_deep is already-seen pressure test with unchanged R4 choices, not a blind test.')
    for cohort in cohorts:
        for n in (14,39,118):
            comp=readj(OUT/f'{cohort}_complete_{n}.json')
            assert comp['run_lock_sha']==rec['run_lock_sha']
            rec['choices'][f'{cohort}/{n}']=comp['choices']
            for suffix in (f'predictions_{n}.npz',f'loo_{n}.npz',f'complete_{n}.json'):
                f=f'{cohort}_{suffix}';rec['commits'][f]=sha(OUT/f)
            st,d=load(cohort,n)
            with np.load(OUT/f'{cohort}_loo_{n}.npz',allow_pickle=False) as z:
                rec['visible_tests'][f'{cohort}/{n}']={m:paired(z[m][:,0],z['BB-PMU'][:,0],d['source_bus']) for m in ('N01-PAL','N01-PAL-R4-fixed')}
    rec['code_sha']={p.name:sha(p) for p in OUT.glob('*.py')}
    if 'D_deep' in cohorts:rec['deep_authorization']=readj(OUT/'D_deep_authorization.json')
    save(path.name,rec,exclusive=True)
    (OUT/'T6_frozen_config.sha256').write_text(sha(path)+'  T6_frozen_config.json\n',encoding='utf-8')
    log('all choices and predictions frozen BEFORE hidden scoring')

def score():
    path=OUT/'T6_frozen_config.json';expected=(OUT/'T6_frozen_config.sha256').read_text(encoding='utf-8').split()[0]
    assert sha(path)==expected;lock=readj(path)
    for p,h in lock['commits'].items():assert sha(OUT/p)==h
    for p,h in lock['code_sha'].items():assert sha(OUT/p)==h
    dependencies_ok()
    save('score_started.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),freeze_sha=expected),exclusive=True)
    events=[];summary=[];tests=[];loos=[];coverage=[];c04rows=[];phys=[]
    for cohort in lock['cohorts']:
        for n in (14,39,118):
            st,d=load(cohort,n,hidden=True)
            si=np.array([list(st['bus_ids']).index(int(b)) for b in st['pmu']]);ui=np.setdiff1d(np.arange(n),si)
            loadset=set(map(int,st['load_bus']))-set(map(int,st['gen_bus']));lui=np.array([b for b in ui if int(st['bus_ids'][b]) in loadset],dtype=int)
            truth=d['V'][:,PRE:]-d['V'][:,:PRE].mean(1,keepdims=True)
            depth=np.maximum(-truth,0).max(axis=(1,2));groups=np.array([band(x) for x in depth]);sources=d['source_bus']
            coverage.append(dict(cohort=cohort,grid=n,events=len(depth),sources=len(np.unique(sources)),depth_min=float(depth.min()),depth_max=float(depth.max()),**{b:int(np.sum(groups==b)) for b in ('Mild','Moderate','Transition','Fault')}))
            with np.load(OUT/f'{cohort}_predictions_{n}.npz',allow_pickle=False) as z:pred={k:z[k] for k in z.files}
            with np.load(OUT/f'{cohort}_loo_{n}.npz',allow_pickle=False) as z:loo={k:z[k] for k in z.files}
            mse={};lmse={};peaks={};slope_num={};slope_den={}
            for model,p in pred.items():
                err=p-truth[:,None]
                mse[model]=np.mean(err[...,ui]**2,axis=(1,2,3))
                lmse[model]=np.mean(err[...,lui]**2,axis=(1,2,3))
                peaks[model]=np.mean(np.max(abs(err[...,ui]),axis=(2,3)),axis=1)
                slope_num[model]=np.sum(p[...,ui]*truth[:,None][...,ui],axis=(1,2,3))
                slope_den[model]=4*np.sum(truth[...,ui]**2,axis=(1,2))
                for i in range(len(depth)):
                    events.append(dict(cohort=cohort,grid=n,event=i,source=int(sources[i]),band=groups[i],depth=float(depth[i]),model=model,hidden_mse=float(mse[model][i]),load_mse=float(lmse[model][i]),peak_abs_error=float(peaks[model][i])))
            for b in ('ALL','Mild','Moderate','Transition','Fault'):
                ix=np.arange(len(depth)) if b=='ALL' else np.flatnonzero(groups==b)
                for model in pred:
                    row=dict(cohort=cohort,grid=n,band=b,model=model,events=len(ix),sources=len(np.unique(sources[ix])),hidden_rmse=None,load_rmse=None,rel_BB_pct=None,rel_LSE_pct=None,rel_CalBG_pct=None,rel_C02_pct=None,rel_C01_pct=None,through_origin_slope=None,point_protection=None)
                    if len(ix):
                        rr=float(np.sqrt(mse[model][ix].mean()))
                        row.update(hidden_rmse=rr,load_rmse=float(np.sqrt(lmse[model][ix].mean())),through_origin_slope=float(slope_num[model][ix].sum()/max(slope_den[model][ix].sum(),1e-300)))
                        for key,ref in [('BB','BB-PMU'),('LSE','LSE-Graph'),('CalBG','CalBG'),('C02','T4-C02'),('C01','T4-C01')]:row['rel_'+key+'_pct']=float(100*(rr/np.sqrt(mse[ref][ix].mean())-1))
                        if n in (39,118) and b in ('Mild','Moderate') and model.startswith('N01'):row['point_protection']=bool(row['rel_BB_pct']<=2.)
                    summary.append(row)
                    loos.append(dict(cohort=cohort,grid=n,band=b,model=model,events=len(ix),lowfreq_rmse=float(np.sqrt(loo[model][ix,0].mean())) if len(ix) else None,fullfreq_rmse=float(np.sqrt(loo[model][ix,1].mean())) if len(ix) else None,onset_rmse=float(np.sqrt(loo[model][ix,2].mean())) if len(ix) else None))
                for model in ('N01-PAL','N01-PAL-R4-fixed'):
                    for ref in ('BB-PMU','LSE-Graph','T4-C02','T4-C01'):
                        tests.append(dict(cohort=cohort,grid=n,band=b,model=model,reference=ref,metric='hidden_MSE_score_only',**paired(mse[model][ix],mse[ref][ix],sources[ix])))
            # Strict same-replica/same-event comparison to frozen C04 limited scope.
            ap=BASE/f'ac_predictions_{n}.npz' if cohort=='R4' else EXT/f'{cohort}_ac_predictions_{n}.npz'
            with np.load(ap,allow_pickle=False) as z:
                ac=z['C04'];ab=z['BB_PMU'] if cohort=='R4' else z['BB-PMU']
            if ac.ndim==4:ac=ac[:,0];ab=ab[:,0]
            valid=np.isfinite(ac).all(axis=(1,2))
            assert np.max(abs(ab[valid]-pred['BB-PMU'][valid,0]))<1e-10
            for b in ('ALL','Mild','Moderate','Transition','Fault'):
                ix=np.flatnonzero(valid & (True if b=='ALL' else groups==b))
                if not len(ix):continue
                arms={'C04':ac[ix],'BB-PMU':ab[ix],'LSE-Graph':pred['LSE-Graph'][ix,0],'N01-PAL':pred['N01-PAL'][ix,0],'N01-PAL-R4-fixed':pred['N01-PAL-R4-fixed'][ix,0]}
                rms={m:float(np.sqrt(np.mean((pp-truth[ix])[...,ui]**2))) for m,pp in arms.items()}
                for m in arms:
                    c04rows.append(dict(cohort=cohort,grid=n,band=b,model=m,events=len(ix),replica=0,hidden_rmse=rms[m],rel_C04_pct=100*(rms[m]/rms['C04']-1),rel_BB_pct=100*(rms[m]/rms['BB-PMU']-1),rel_LSE_pct=100*(rms[m]/rms['LSE-Graph']-1)))
            # Truth KCL is score-only falsification of the claimed physical invariant.
            for i in range(len(depth)):
                sp=PortSpace(st,int(d['op'][i]),int(sources[i]))
                uu=d['V'][i,PRE:]*np.exp(1j*d['theta'][i,PRE:])
                physical=float(np.max(abs(uu@sp.K.T)))
                phys.append(dict(cohort=cohort,grid=n,event=i,source=int(sources[i]),band=groups[i],absolute_true_kcl_max=physical))
    csvout('T6_per_event_scores.csv',events);csvout('T6_hidden_score_summary.csv',summary);csvout('T6_source_cluster_paired_test.csv',tests)
    csvout('T6_core_pmu_loo_summary.csv',loos);csvout('T6_strict_pairing_vs_C04.csv',c04rows);csvout('T6_truth_invariant_diag_scoring_only.csv',phys)
    save('T6_dev_coverage.json',coverage)
    save('score_complete.json',dict(freeze_sha=expected,event_method_rows=len(events),coverage=coverage,old_integrity=dependencies_ok()))
    log('hidden scores finished; no post-score model changes permitted')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--score',action='store_true');p.add_argument('--cohorts',nargs='+',default=['R4','D_mis'],choices=list(ROOTS));a=p.parse_args()
    assert a.freeze != a.score,'choose one separate phase'
    freeze(a.cohorts) if a.freeze else score()
