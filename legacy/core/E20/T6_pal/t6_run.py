"""Source-group outer / core-PMU inner PAL development. No hidden scoring."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t6_pal import *
import argparse

NAMES=['BB-PMU','CalBG','LSE-Graph','T4-C02','T4-C01','N01-PAL','N01-PAL-R4-fixed']

def prior_paths(cohort,n):
    if cohort=='R4':
        return BASE/f'linear_predictions_{n}.npz',BASE/f'linear_loo_{n}.npz'
    return EXT/f'{cohort}_linear_predictions_{n}.npz',EXT/f'{cohort}_linear_loo_{n}.npz'

def run(cohort,n):
    assert not (OUT/'T6_frozen_config.json').exists(),'already frozen: use a new version/output directory'
    assert readj(OUT/'tests.json')['passed']
    snapshot()
    lockpath=OUT/'run_lock_v2.json'
    current=dict(protocol=sha(OUT/'T6_protocol.json'),code={p:sha(OUT/p) for p in ('t6_common.py','t6_pal.py','t6_run.py')})
    if lockpath.exists():
        assert readj(lockpath)['hashes']==current,'implementation changed after run lock'
    else:
        save(lockpath.name,dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),hashes=current),exclusive=True)
    st,d=load(cohort,n);ff,mapping=folds(n,d);si,holds,ob=observations(st,d,n,cohort);ne=len(ob)
    grids={op:s1.operating_grid(st,op)[0] for op in (0,1)}
    predictions={name:np.zeros((ne,4,NT,n)) for name in NAMES}
    looss={name:np.zeros((ne,3)) for name in NAMES}
    opred,oloo=prior_paths(cohort,n)
    with np.load(opred,allow_pickle=False) as z:
        prior={k:z[k] for k in z.files}
    with np.load(oloo,allow_pickle=False) as z:
        priorloo={k:z[k] for k in z.files}
    for name in ('BB-PMU','CalBG','LSE-Graph'):
        predictions[name]=prior[name];looss[name]=priorloo[name]
    if cohort=='R4':
        predictions['T4-C02']=prior['C02'];looss['T4-C02']=priorloo['C02']
        predictions['T4-C01']=prior['C01'];looss['T4-C01']=priorloo['C01']
    else:
        predictions['T4-C01']=prior['C01-R4-fixed'];looss['T4-C01']=priorloo['C01-R4-fixed']
    choices=[];diagnostics=[];fallbacks=[];max_base_diff=0.
    for fold in range(4):
        tr=np.flatnonzero(ff!=fold);te=np.flatnonzero(ff==fold)
        assert len(tr) and len(te)
        # Every training-source fit was made without ALL sources assigned to fold.
        r4fit=readj(BASE/f'fit_{n}_{fold}.json')
        fitted_sources={int(k) for k,v in r4fit['source_fold'].items() if int(v)!=fold}
        assert not (set(map(int,d['source_bus'][te])) & fitted_sources)
        fc=OUT/f'{cohort}_v2_fold_{n}_{fold}.npz';fm=OUT/f'{cohort}_v2_fold_{n}_{fold}.json'
        if fc.exists() and fm.exists():
            mr=readj(fm);assert mr['run_lock_sha']==sha(lockpath)
            with np.load(fc,allow_pickle=False) as z:
                for name in NAMES:
                    predictions[name][te]=z['pred_'+name];looss[name][te]=z['loo_'+name]
            choices.append(mr['choice']);diagnostics+=mr['diagnostics'];fallbacks+=mr['fallbacks'];max_base_diff=max(max_base_diff,mr['max_base_diff'])
            log(f'{cohort}/{n}/fold{fold} restored');continue
        log(f'{cohort}/{n}/fold{fold}: dictionaries')
        X={};spaces={};modelcache={};palcache={}
        for op in (0,1):
            h=hybrid(cohort,n,fold,op);solver=s1.dp.trapezoid_solver(h,.005)
            for src in np.unique(d['source_bus']):
                ib=list(st['bus_ids']).index(src)
                X[(op,int(src))]=common.build_basis(h,solver,grids[op],ib,n)
                spaces[(op,int(src))]=PortSpace(st,op,int(src))
        def get(op,src,keep):
            key=(op,src,tuple(map(int,keep)))
            if key not in modelcache:
                modelcache[key]=linear.LinearEstimator(X[(op,src)],keep)
                palcache[key]=PAL(spaces[(op,src)],keep)
            return modelcache[key],palcache[key]
        fixed=(0.,0)
        if cohort!='R4':
            r4choice=readj(OUT/f'R4_v2_fold_{n}_{fold}.json')['choice']
            fixed=tuple(r4choice['selected'])
        cand=CONFIGS if cohort!='D_deep' else [fixed]
        losses=np.full((ne,len(cand),3),np.nan)
        ds=[];fs=[];fdiff=0.
        # For D_deep this is fixed-model outer LOO only, no training/selection.
        indices=range(ne) if cohort!='D_deep' else te
        for i in indices:
            op,src,yv,ya,_=ob[i];errs=[[] for _ in cand]
            for hold in holds:
                kp=np.delete(np.arange(len(si)),hold);keep=si[kp]
                base,pm=get(op,src,keep)
                bb=base.predict(yv[:,:,kp],ya[:,:,kp])
                prep=pm.prepare(bb,yv[:,:,kp],ya[:,:,kp])
                for j,cfg in enumerate(cand):
                    pp,rec=pm.predict(bb,yv[:,:,kp],ya[:,:,kp],cfg,prepared=prep)
                    errs[j].append(loss(pp[:,:,si[hold]],yv[:,:,hold]))
                    if rec['fallback']:
                        fs.append(dict(stage='inner' if i in tr else 'outer-loo',event=int(i),hold=int(hold),cfg=cfg,**rec))
            for j in range(len(cand)):
                losses[i,j]=np.mean(errs[j],axis=0)
        if cohort=='D_deep':
            jbest=0;selected=fixed;scores=None
        else:
            scores=losses[tr,:,0].mean(0)
            jbest=min(range(len(cand)),key=lambda j:(scores[j],j))
            selected=cand[jbest]
        if cohort=='R4':fixed=selected
        choice=dict(cohort=cohort,grid=n,fold=fold,train_events=tr,heldout_events=te,
                    selected=selected,R4_fixed=fixed,inner_scores=None if scores is None else {str(c):float(scores[j]) for j,c in enumerate(cand)},
                    selection='none, unchanged R4 transfer' if cohort=='D_deep' else 'training-source core-PMU LOO only')
        cfg2=readj(BASE/f'choice_{n}_{fold}.json')['C02']
        for i in te:
            op,src,yv,ya,_=ob[i];base,pm=get(op,src,si)
            bb=base.predict(yv,ya);diff=float(np.max(abs(bb[...,:n]-prior['BB-PMU'][i])))
            fdiff=max(fdiff,diff);assert diff<1e-10,('paired baseline mismatch',cohort,n,i,diff)
            for name,cfg in (('N01-PAL',selected),('N01-PAL-R4-fixed',fixed)):
                pp,rec=pm.predict(bb,yv,ya,cfg)
                predictions[name][i]=pp
                ds.append(dict(event=int(i),fold=fold,model=name,config=cfg,**(pm.space.audit|rec)))
                if rec['fallback']:fs.append(dict(stage='outer-full',event=int(i),model=name,**rec))
                if cfg in cand:
                    looss[name][i]=losses[i,cand.index(cfg)]
                else:
                    es=[]
                    for hold in holds:
                        kp=np.delete(np.arange(len(si)),hold);bas,pl=get(op,src,si[kp]);bo=bas.predict(yv[:,:,kp],ya[:,:,kp])
                        pred,rr=pl.predict(bo,yv[:,:,kp],ya[:,:,kp],cfg)
                        es.append(loss(pred[:,:,si[hold]],yv[:,:,hold]))
                        if rr['fallback']:fs.append(dict(stage='fixed-outer-loo',event=int(i),hold=int(hold),model=name,**rr))
                    looss[name][i]=np.mean(es,axis=0)
            if cohort!='R4':
                predictions['T4-C02'][i]=linear.LinearEstimator(X[(op,src)],si,'C02',cfg2).predict(yv,ya,np.arange(n))
                es=[]
                for hold in holds:
                    kp=np.delete(np.arange(len(si)),hold);mod=linear.LinearEstimator(X[(op,src)],si[kp],'C02',cfg2)
                    pp=mod.predict(yv[:,:,kp],ya[:,:,kp],[si[hold]])[:,:,0];es.append(loss(pp,yv[:,:,hold]))
                looss['T4-C02'][i]=np.mean(es,axis=0)
        np.savez_compressed(fc,**{'pred_'+k:v[te] for k,v in predictions.items()},**{'loo_'+k:v[te] for k,v in looss.items()},candidate_loo=losses)
        save(fm.name,dict(run_lock_sha=sha(lockpath),choice=choice,diagnostics=ds,fallbacks=fs,max_base_diff=fdiff))
        choices.append(choice);diagnostics+=ds;fallbacks+=fs;max_base_diff=max(max_base_diff,fdiff)
        log(f'{cohort}/{n}/fold{fold} selected={selected} fixed={fixed}, fallback={len(fs)}')
    for p in predictions.values():assert np.isfinite(p).all()
    for p in looss.values():assert np.isfinite(p).all()
    np.savez_compressed(OUT/f'{cohort}_predictions_{n}.npz',**predictions)
    np.savez_compressed(OUT/f'{cohort}_loo_{n}.npz',**looss)
    save(f'{cohort}_complete_{n}.json',dict(cohort=cohort,grid=n,events=ne,replicas=4,holds=holds,choices=choices,
        source_fold=mapping,run_lock_sha=sha(lockpath),diagnostics=diagnostics,fallbacks=fallbacks,max_base_diff=max_base_diff,
        input_hashes={k:sha(ROOTS[cohort]/f'{k}_{n}.npz') for k in ('events','static')}))
    log(f'{cohort}/{n} complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--grid',required=True,type=int,choices=[14,39,118]);p.add_argument('--cohort',required=True,choices=list(ROOTS));a=p.parse_args();run(a.cohort,a.grid)
