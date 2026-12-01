from e5_model import *
import argparse

def lock5():
    lock=json.loads((HERE5/'E5_lock.json').read_text(encoding='utf-8'))
    for f,h in lock['files'].items():assert sha(HERE5/f)==h,f
    for f,h in lock['dependencies'].items():assert sha(f)==h,f
    old.lock_check();e2.load_lock();return lock

def inference(f,event_features,models):
    x,scale=make_inputs(f,event_features);flat=x.reshape(-1,x.shape[-1])
    gain=f[:,:,7]+models['gain'].predict(flat).reshape(scale.shape)*scale
    h=np.expm1(models['log_h'].predict(flat)).reshape(scale.shape).clip(0)*scale
    b=(gain+h)/2
    alpha=np.divide(b,h,out=np.zeros_like(b),where=h>1e-30).clip(0,1)
    return gain,h,alpha

def predictions5():
    lock5();data=read_npz(HERE5/'E5_new_events.npz');st=read_npz(HERE5/'E5_new_static.npz')
    models=pickle.loads((HERE5/'E5_models.pkl').read_bytes());last=None;out=[]
    for i,s in enumerate(data['source_bus']):
        key=(int(data['op'][i]),int(s))
        if key!=last:
            c,adds=get_context(st,*key);S,_=spatial(st,key[0]);p=prepare_posterior(c,S,8,.01);last=key
        ix=c['basecols'][:10];base=np.column_stack([data['V'][i][:,ix],np.unwrap(data['theta'][i][:,ix],axis=0)])
        obs=e2.base_observe(c,base,[20261129,5005,i]);f=predict_components(c,p,obs['yc'][None]+obs['z'],adds);ev=original_features(c,obs)
        g,h,a=inference(f,ev,models);out.append(dict(gain=g,H=h,alpha=a,features=f,event_features=ev))
        print('E5 predicted',i+1,flush=True)
    np.savez_compressed(HERE5/'E5_blind_predictions.npz',**{k:np.stack([r[k] for r in out]) for k in out[0]})
    write_json(HERE5/'E5_prediction_commit.json',dict(prediction_sha256=sha(HERE5/'E5_blind_predictions.npz'),waveform_sha256=sha(HERE5/'E5_new_events.npz'),lock_sha256=sha(HERE5/'E5_lock.json')))

def scoring5():
    lock5();commit=json.loads((HERE5/'E5_prediction_commit.json').read_text(encoding='utf-8'))
    assert sha(HERE5/'E5_blind_predictions.npz')==commit['prediction_sha256']
    assert sha(HERE5/'E5_new_events.npz')==commit['waveform_sha256']
    data=read_npz(HERE5/'E5_new_events.npz');st=read_npz(HERE5/'E5_new_static.npz');pr=read_npz(HERE5/'E5_blind_predictions.npz')
    moments=[];basemse=[];exact=[];last=None;maxerr=0.
    for i,s in enumerate(data['source_bus']):
        key=(int(data['op'][i]),int(s))
        if key!=last:c,adds=get_context(st,*key);last=key
        raw=old.channel_array(data,i);obs=e2.base_observe(c,raw[:,c['basecols']],[20261129,5005,i]);truth=diff(data['V'][i][:,c['hidden']]).ravel()
        bh,_,b,err=score_event(c,obs,raw,truth,adds);moments.append(bh);basemse.append(b);maxerr=max(maxerr,err)
        yc=obs['yc'];z0=c['L']@(c['J']@yc);e0=truth-z0;eg=[]
        for spec,a in zip(specs_for(c),adds):
            _,kind,q,cols=spec;ya=(diff(raw[:,cols])/old.sigmas(kind,q)).ravel();delta=c['L']@(a['Jb']@yc+a['Je']@ya)-z0
            eg.append(float(2*np.mean(e0*delta)-np.mean(delta**2)+2*a['Bnoise']-a['Hnoise']))
        exact.append(eg);print('E5 scored',i+1,flush=True)
    bh=np.array(moments);base=np.array(basemse);exact=np.array(exact);actual=2*bh[:,:,:,0]-bh[:,:,:,1];alpha=pr['alpha']
    corrected=2*alpha*bh[:,:,:,0]-alpha**2*bh[:,:,:,1]
    np.savez_compressed(HERE5/'E5_scored.npz',moments=bh,base_mse=base,exact_gain=exact,actual_gain=actual,corrected_gain=corrected)
    cat=json.loads((e2.HERE/'E2_catalog.json').read_text(encoding='utf-8'));rows=[];meters=[];events=[];rng=np.random.default_rng(5006)
    sign=lambda x:np.where(x>TOL,1,np.where(x<-TOL,-1,0))
    for cohort in ('primary','unseen_source_ratio'):
        ei=np.flatnonzero(data['source_stratum']==cohort);sources=np.unique(data['source_bus'][ei])
        bootstrap=[np.concatenate([ei[data['source_bus'][ei]==s] for s in rng.choice(sources,len(sources),replace=True)]) for _ in range(2000)]
        for kind,q in [('V',.05),('I',.05),('Q',.05),('Q',.01)]:
            ids=[j for j,r in enumerate(cat) if r['kind']==kind and r['q_sigma']==q]
            p=pr['gain'][ei][:,:,ids].mean((0,1));a=exact[ei][:,ids].mean(0)
            rho=float(spearmanr(p,a).statistic);acc=float(np.mean(sign(p)==sign(a)))
            rhos=[float(spearmanr(pr['gain'][ix][:,:,ids].mean((0,1)),exact[ix][:,ids].mean(0)).statistic) for ix in bootstrap]
            gate=base[ei,:,None]-corrected[ei][:,:,ids];baseline=base[ei].mean();harm=actual[ei][:,:,ids]<-TOL;use=pr['gain'][ei][:,:,ids]>TOL
            rows.append(dict(cohort=cohort,kind=kind,q_sigma=q,events=len(ei),sources=len(sources),sign_accuracy=acc,spearman=rho,
                rho_lower=float(np.nanquantile(rhos,.025)),rho_upper=float(np.nanquantile(rhos,.975)),passes=bool(acc>=.8 and rho>=.5),
                record_sign_accuracy=float(np.mean(sign(pr['gain'][ei][:,:,ids])==sign(actual[ei][:,:,ids]))),
                harmful_recall=float(np.sum(harm&~use)/np.sum(harm)) if harm.any() else None,
                base_rmse=float(np.sqrt(baseline)),corrected_rmse=float(np.sqrt(gate.mean())),corrected_rmse_improvement=float(1-np.sqrt(gate.mean()/baseline)),
                full_rmse=float(np.sqrt((base[ei,:,None]-actual[ei][:,:,ids]).mean()))))
            for j,pv,av in zip(ids,p,a):meters.append(dict(cohort=cohort,**cat[j],predicted_gain=float(pv),actual_gain=float(av),sign_correct=bool(sign(pv)==sign(av))))
    for i in range(len(base)):
        for j,r in enumerate(cat):events.append(dict(event=i,source=int(data['source_bus'][i]),op=int(data['op'][i]),cohort=str(data['source_stratum'][i]),**r,predicted_gain=float(pr['gain'][i,:,j].mean()),actual_gain=float(exact[i,j]),mean_alpha=float(alpha[i,:,j].mean()),corrected_gain=float(corrected[i,:,j].mean())))
    write_csv(HERE5/'E5_metrics.csv',rows);write_csv(HERE5/'E5_meter_results.csv',meters);write_csv(HERE5/'E5_event_results.csv',events)
    write_json(HERE5/'E5_results.json',dict(metrics=rows,identity_max=maxerr,primary_all_pass=all(r['passes'] for r in rows if r['cohort']=='primary' and r['q_sigma']==.05),
        unseen_all_pass=all(r['passes'] for r in rows if r['cohort']=='unseen_source_ratio' and r['q_sigma']==.05),scored_sha256=sha(HERE5/'E5_scored.npz')))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['predict','score']);a=p.parse_args();{'predict':predictions5,'score':scoring5}[a.stage]()
