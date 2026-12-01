from cross_model import *
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import argparse
sys.path.insert(0,str(CROSS/'ieee118'))
import ieee118_interface as ext118
OUT=CROSS/'E5_cross_lock'
ON_CROSS,OFF_CROSS=1.33,2.03

def protocol():return json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
def configure(n):
    md.ON,md.OFF=ON_CROSS,OFF_CROSS
    md.MW_SHIFT[n]={int(k):v for k,v in protocol()['shifts'][str(n)].items()}
def create_grid(n,op,event=None):
    configure(n)
    if n==118:return ext118.create(op,event,shift=md.MW_SHIFT[n],on=md.ON,off=md.OFF)
    s=md.create(n,op,None if event is None else event[:3])
    if event is not None:s.Shunt.b.v[s.Shunt.idx.v.index('test_mixed_pulse')]=-event[2]*event[3]
    return s
def lock_check():
    from e5_confirm import lock5
    lock5();lock=json.loads((OUT/'lock.json').read_text(encoding='utf-8'))
    for f,h in lock['files'].items():assert sha(f)==h,f
    return lock
def freeze():
    assert not (OUT/'lock.json').exists();OUT.mkdir(exist_ok=True)
    from reconstruct import placement
    shifts={};pmus={};jobs=[];rejections=[];surrogates={}
    for n in (14,39,118):
        ss=ext118.create(-1) if n==118 else md.create(n,-1)
        if n==14:
            rates={int(b):max(1.,float(p)) for mod in (ss.PV,ss.Slack) for b,p in zip(mod.bus.v,mod.pmax.v)}
            eligible=sorted(int(b) for b,p in zip(ss.PV.bus.v,ss.PV.p0.v) if p>0)
            surrogates[n]=(rates,eligible[::3])
        else:
            paper=Grid(n);surrogates[n]=(dict(zip(paper.ids[paper.gen],.25*abs(paper.yg))),paper.ids[paper.bus_dyn][paper.gfm])
        headroom=np.minimum(ss.PV.pmax.v-ss.PV.p0.v,ss.PV.p0.v-ss.PV.pmin.v)
        from itertools import combinations
        for pair in combinations(np.argsort(-headroom),2):
            ix=np.array(pair);amount=.2*min(float(headroom[ix].min()),.02*float(np.sum(ss.PQ.p0.v)))
            if amount<=0:continue
            trial={int(ss.PV.bus.v[ix[0]]):amount,int(ss.PV.bus.v[ix[1]]):-amount}
            md.MW_SHIFT[n]=trial
            try:
                for op in (0,1):
                    if n==118:ext118.static_state(op,shift=trial)
                    else:md.static_state(n,op)
            except Exception as ex:
                rejections.append(dict(grid=n,shift=trial,reason=repr(ex)));continue
            shifts[str(n)]=trial;break
        assert str(n) in shifts,'No bidirectionally feasible static redispatch'
        pmus[str(n)]=list(md.PMU[n]) if n!=118 else [int(v) for v in Grid(n).ids[placement(Grid(n))[0]]]
    write_json(OUT/'protocol.json',dict(grids=[14,39,118],shifts=shifts,pmu=pmus,on=ON_CROSS,off=OFF_CROSS,
        frozen_model='E5 only trained on IEEE39 development',sources='six evenly spaced bus indices per grid',
        source_known=True,noise='same per-channel physical noise as E1',pre_frames=PRE,window_frames=NT,
        primary_Q_sigma=.05,sensitivity_Q_sigma=.01,thresholds=dict(sign=.8,spearman=.5),
        scope='Each grid and each primary meter class must pass; no pooling hides failures',
        ieee118_dynamics=ext118.LABEL,engineering_preflight_excluded=True,
        dispatch_rule='First capacity-headroom-ranked pair passing both static dynamic-initialization checks; no event scores used',
        rejected_static_schedules=rejections))
    for n in (14,39,118):
        states=[];configure(n)
        for op in (0,1):
            common,st=ext118.static_state(op,pmu=pmus[str(n)],shift=md.MW_SHIFT[n]) if n==118 else md.static_state(n,op)
            states.append(st)
        common.update(model_ratings=np.array([surrogates[n][0][int(b)] for b in common['gen_bus']]),model_gfm_bus=np.array(surrogates[n][1]))
        np.savez_compressed(OUT/f'static_{n}.npz',**common,**{k:np.stack([r[k] for r in states]) for k in states[0]})
        sources=common['bus_ids'][np.round(np.linspace(0,n-1,6)).astype(int)]
        for op in (0,1):
            for source in sources:
                ib=list(common['bus_ids']).index(source);meanload=float(np.sum(states[op]['Pload0']))/n
                for level,(kind,factor,ratio) in enumerate((('hold',.4,.5),('pulse',.9,.65))):
                    g=factor*meanload/states[op]['V0'][ib]**2
                    jobs.append((n,op,int(source),'cross_grid',level,kind,g,ratio))
        c,_=context({**common,**{k:np.stack([r[k] for r in states]) for k in states[0]}},0,int(sources[0]))
        print('preflight',n,'targets',len(c['hidden']),'candidates',len(specs_for(c)),flush=True)
    write_json(OUT/'jobs.json',jobs)
    files=[CROSS/'cross_model.py',CROSS/'cross_run.py',ext118.CASE,Path(ext118.__file__),CROSS/'adapter_audit.json',
        OUT/'protocol.json',OUT/'jobs.json']+[OUT/f'static_{n}.npz' for n in (14,39,118)]
    write_json(OUT/'lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),files={str(f):sha(f) for f in files},E5_model_sha=sha(HERE5/'E5_models.pkl')))
    print('CROSS LOCKED',sha(OUT/'lock.json'),flush=True)

def simulate(job):
    n,op,source,layer,level,kind,g,ratio=job;configure(n)
    key=dict(grid=n,op=op,source_bus=source,source_stratum=layer,level=level,kind=kind,g=g,q_p_ratio=ratio,
        event_id=f'cross{n}_d{op}_b{source}_{kind}_g{round(g*100)}_r{round(ratio*100)}')
    s=create_grid(n,op,(source,kind,g,ratio));idx=s.Shunt.idx.v.index('test_mixed_pulse')
    status=[]
    for stop in (1.60,3.56):
        s.TDS.config.tf=stop
        assert s.TDS.run() and s.TDS.test_ok,'TDS failed'
        status.append(int(s.Shunt.u.v[idx]))
    ts=np.asarray(s.dae.ts.t);assert status==[1,int(kind=='hold')] and ts[-1]>3.54
    yy=np.asarray(s.dae.ts.y)
    sample=lambda a:np.stack([np.interp(md.TIMES,ts,c) for c in a.T],axis=1)
    v=sample(yy[:,s.Bus.v.a]);theta=sample(np.unwrap(yy[:,s.Bus.a.a],axis=0));order=np.argsort(s.GENROU.bus.v)
    gen=np.array(s.GENROU.bus.v,int)[order];pg=sample(yy[:,s.GENROU.Pe.a[order]]);qg=sample(yy[:,s.GENROU.Qe.a[order]])
    assert np.isfinite(np.column_stack([v,theta,pg,qg])).all()
    i1,i2,network=md.network_fields(s,v,theta);loads=md.load_fields(s,v);fixed=md.fixed_shunts(s,v)
    switched=np.zeros_like(loads);on=(md.TIMES>md.ON)&((md.TIMES<md.OFF) if kind=='pulse' else True);ib=md.bus_index(s,[source])[0]
    switched[:,ib]=(g+1j*g*ratio)*v[:,ib]**2*on
    injected=(pg+1j*qg)@md.scatter(s,gen)-loads-fixed-switched
    residual=injected-network;vc=v*np.exp(1j*theta)
    err_i=float(abs((injected/vc).conj()-(i1@md.scatter(s,s.Line.bus1.v)+i2@md.scatter(s,s.Line.bus2.v))).max())
    ep=float(abs(residual.real).max());eq=float(abs(residual.imag).max());branch=md.independent_line_check(s,v,theta,i1,i2)
    drift=float(max(abs(v[:PRE]-v[:1]).max(),abs(theta[:PRE]-theta[:1]).max()));peak=float(abs(v[PRE:]-v[:PRE].mean(0)).max())
    assert max(ep,eq,err_i)<2e-4 and branch<5e-9 and drift<1e-4 and peak>1e-7,(key,ep,eq,err_i,branch,drift,peak)
    audit=dict(**key,status='valid',kcl_P_max=ep,kcl_Q_max=eq,kcl_I_max=err_i,terminal_PQ_max=branch,pre_va_drift=drift,peak_voltage_change=peak,final_time=float(ts[-1]))
    arrays=dict(V=v,theta=theta,Qg=qg,Pg=pg,I_from=i1,I_to=i2,Qnet=network.imag,Pnet=network.real)
    return key,audit,arrays
def job_run(job):
    try:return job,simulate(job),None
    except Exception as e:return job,None,repr(e)
def generate():
    lock_check();jobs=protocol_jobs();records={n:[] for n in (14,39,118)};audit=[]
    assert not any((OUT/f'events_{n}.npz').exists() for n in records)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for job,result,error in pool.map(job_run,jobs):
            if error:audit.append(dict(grid=job[0],status='failed',error=error,event=str(job)))
            else:
                key,a,arrays=result;records[job[0]].append({**key,**arrays});audit.append(a)
            print('cross generated',len(audit),'/',len(jobs),audit[-1]['status'],flush=True)
    keys=list(dict.fromkeys(k for a in audit for k in a));write_csv(OUT/'solver_audit.csv',[{k:a.get(k,'') for k in keys} for a in audit])
    assert len(audit)==len(jobs) and all(a['status']=='valid' for a in audit),'Preserve failures; do not score selectively'
    for n,rs in records.items():
        out={k:np.stack([r[k] for r in rs]) for k in rs[0]};st=read_npz(OUT/f'static_{n}.npz')
        for k in ('bus_ids','gen_bus','edge_from','edge_to'):out[k]=st[k]
        out['t']=md.TIMES;np.savez_compressed(OUT/f'events_{n}.npz',**out)
def protocol_jobs():return json.loads((OUT/'jobs.json').read_text(encoding='utf-8'))
def predict(n):
    lock_check();st=read_npz(OUT/f'static_{n}.npz');data=read_npz(OUT/f'events_{n}.npz');models=pickle.loads((HERE5/'E5_models.pkl').read_bytes())
    out=[];last=None
    for i,source in enumerate(data['source_bus']):
        key=(int(data['op'][i]),int(source))
        if key!=last:
            c,adds=context(st,*key);S,_=spatial(st,key[0]);p=posterior(c,S);last=key
        ix=c['basecols'][:c['ns']];base=np.column_stack([data['V'][i][:,ix],np.unwrap(data['theta'][i][:,ix],axis=0)])
        obs=observe(c,base,[20261129,5100,n,i]);r=decide(c,p,obs['yc'][None]+obs['z'],adds,models);out.append(r)
        print('cross predicted',n,i+1,flush=True)
    np.savez_compressed(OUT/f'predictions_{n}.npz',**{k:np.stack([r[k] for r in out]) for k in out[0]})
    write_json(OUT/f'prediction_commit_{n}.json',dict(prediction_sha=sha(OUT/f'predictions_{n}.npz'),event_sha=sha(OUT/f'events_{n}.npz'),lock_sha=sha(OUT/'lock.json')))
def score(n):
    lock_check();commit=json.loads((OUT/f'prediction_commit_{n}.json').read_text(encoding='utf-8'))
    assert sha(OUT/f'predictions_{n}.npz')==commit['prediction_sha'] and sha(OUT/f'events_{n}.npz')==commit['event_sha']
    st=read_npz(OUT/f'static_{n}.npz');data=read_npz(OUT/f'events_{n}.npz');pr=read_npz(OUT/f'predictions_{n}.npz')
    last=None;exact=[];moments=[];bases=[];maxerr=0
    for i,source in enumerate(data['source_bus']):
        key=(int(data['op'][i]),int(source))
        if key!=last:c,adds=context(st,*key);last=key
        raw=old.channel_array(data,i);obs=observe(c,raw[:,c['basecols']],[20261129,5100,n,i]);truth=diff(data['V'][i][:,c['hidden']]).ravel()
        bh,_,base,err=score_event(c,obs,raw,truth,adds);moments.append(bh);bases.append(base);maxerr=max(maxerr,err)
        z0=c['L']@(c['J']@obs['yc']);e0=truth-z0;eg=[]
        for spec,a in zip(specs_for(c),adds):
            _,kind,q,cols=spec;ya=(diff(raw[:,cols])/old.sigmas(kind,q)).ravel()
            delta=c['L']@(a['Jb']@obs['yc']+a['Je']@ya)-z0
            eg.append(float(2*np.mean(e0*delta)-np.mean(delta**2)+2*a['Bnoise']-a['Hnoise']))
        exact.append(eg);print('cross scored',n,i+1,flush=True)
    exact=np.array(exact);bh=np.array(moments);base=np.array(bases);alpha=pr['alpha'];cg=2*alpha*bh[:,:,:,0]-alpha**2*bh[:,:,:,1]
    rows=[];meters=[];sign=lambda a:np.where(a>TOL,1,np.where(a<-TOL,-1,0));cat=specs_for(c)
    for kind,q in [('V',.05),('I',.05),('Q',.05),('Q',.01)]:
        ids=[j for j,r in enumerate(cat) if r[1]==kind and r[2]==q];pred=pr['gain'][:,:,ids].mean((0,1));actual=exact[:,ids].mean(0)
        acc=float(np.mean(sign(pred)==sign(actual)));rho=float(spearmanr(pred,actual).statistic)
        rows.append(dict(grid=n,kind=kind,q_sigma=q,events=len(base),targets=len(c['hidden']),meters=len(ids),sign_accuracy=acc,spearman=rho,passes=acc>=.8 and rho>=.5,
            base_rmse=float(np.sqrt(base.mean())),full_rmse=float(np.sqrt((base[:,:,None]-(2*bh[:,:,ids,0]-bh[:,:,ids,1])).mean())),corrected_rmse=float(np.sqrt((base[:,:,None]-cg[:,:,ids]).mean()))))
        for j,pv,av in zip(ids,pred,actual):meters.append(dict(grid=n,label=cat[j][0],kind=kind,q_sigma=q,predicted_gain=pv,actual_gain=av))
    np.savez_compressed(OUT/f'scored_{n}.npz',moments=bh,base_mse=base,exact_gain=exact,corrected_gain=cg)
    write_csv(OUT/f'metrics_{n}.csv',rows);write_csv(OUT/f'meters_{n}.csv',meters);write_json(OUT/f'results_{n}.json',dict(metrics=rows,identity_max=maxerr))
    print(json.dumps(rows,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','generate','predict','score']);p.add_argument('--grid',type=int);a=p.parse_args()
    if a.stage in ('predict','score'):globals()[a.stage](a.grid)
    else:globals()[a.stage]()
