"""Fresh mixed-channel ANDES datasets and public, pre-event-only network manifests.

Run 'static' to build the whitelisted AC power-flow records. 'events' generates new
motor/generator and network records after the study protocol has been locked.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
LOCAL=PROJECT.parent/"tmp/review4/runtime"
if LOCAL.is_dir():sys.path.insert(0,str(LOCAL))
import numpy as np

PRE=48
TIMES=np.arange(176)*.02
ON,OFF=1.27,1.91
CASES={39:"9c2048dc94201ee48ffe816de65d53831fa1f4b0e7fdf32f24c50f1017edcfe5",
       14:"ed5a7551ca9258fba9988fc8bdf9d66842f786141d607b99f389a1b6c52bc137"}
PMU={39:(16,38,39,12,37,31,36,32,30,34),14:(4,14,12,11)}
FRESH={39:(12,30,32,37,38),14:(4,11,12,14)}
EXTRA={39:((33,"extra_gen"),(35,"extra_gen"),(2,"extra_nongen"),(3,"extra_nongen")),
       14:((5,"extra_PQ"),(9,"extra_PQ"))}
MW_SHIFT={39:{30:.45,37:-.45,38:.15,33:-.15},14:{2:.06,3:-.06}}
EVENTS=(("hold",.2),("pulse",.5),("pulse",.9))
BLOCKED=("Fault","Alter","TimeSeries","ShuntTD","Motor3","Motor5","StaticGen_ext")


def jobs(n):
    return [(n,op,int(bus),str(layer),k,kind,g)
            for op in (0,1) for bus,layer in [(b,"strict_new") for b in FRESH[n]]+list(EXTRA[n])
            for k,(kind,g) in enumerate(EVENTS)]


def create(n,op,event=None):
    import andes
    if andes.__version__!="1.10.1":raise RuntimeError("ANDES 1.10.1 expected")
    logging.getLogger("andes").setLevel(logging.ERROR)
    case=Path(andes.get_case(f"ieee{n}/ieee{n}_full.xlsx"))
    if sha256(case.read_bytes()).hexdigest()!=CASES[n]:raise RuntimeError("Case hash mismatch")
    s=andes.load(str(case),setup=False,no_output=True,default_config=True,
                 pycode_path=str(PROJECT/"aux_trend/ANDES_pycode"))
    if any(getattr(s,k).n for k in BLOCKED if hasattr(s,k)):raise ValueError("unexpected externally active model")
    s.Toggle.u.v=[0]*s.Toggle.n
    schedule=dict(MW_SHIFT[n])
    if abs(sum(schedule.values()))>1e-10:raise ArithmeticError("Net redispatch must be zero")
    for bus,shift in schedule.items():
        i=s.PV.bus.v.index(bus)
        s.PV.p0.v[i]+={0:1,1:-1,-1:0}[op]*shift
        if not s.PV.pmin.v[i]<=s.PV.p0.v[i]<=s.PV.pmax.v[i]:raise ValueError("PV redispatch outside limits")
    if event:
        bus,kind,g=event
        s.add("Shunt",dict(idx="test_mixed_pulse",bus=bus,u=0,Sn=s.config.mva,
                           Vn=s.Bus.Vn.v[s.Bus.idx.v.index(bus)],g=g,b=-g/2))
        for t in ((ON,OFF) if kind=="pulse" else (ON,)):
            s.add("Toggle",dict(model="Shunt",dev="test_mixed_pulse",t=t))
    s.setup()
    s.PFlow.config.tol=1e-9
    if not s.PFlow.run():raise ValueError("ANDES power flow did not converge")
    s.TDS.config.tstep=.01; s.TDS.config.fixt=1;s.TDS.config.no_tqdm=1
    return s


def bus_index(s,labels):
    idx={b:i for i,b in enumerate(s.Bus.idx.v)}
    return np.array([idx[b] for b in labels],int)


def scatter(s,source_bus):
    incidence=np.zeros((len(source_bus),s.Bus.n))
    incidence[np.arange(len(source_bus)),bus_index(s,source_bus)]=1
    return incidence


def lines(s):
    e=s.Line
    y=e.yhk.v
    tap=e.tap.v*np.exp(1j*e.phi.v)
    # ANDES TDS residual uses the from-end diagonal shunt on both ends in 1.10.1.
    # For these two benchmark workbooks the two end shunt admittances are identical.
    if np.max(abs(e.yh.v-e.yk.v))>1e-10:raise ValueError("unequal shunts require explicit terminal check")
    return (y+e.yh.v)/abs(tap)**2,-y/tap.conj(),-y/tap,y+e.yk.v


def network_fields(s,v,a,coeff=None):
    coeff=lines(s) if coeff is None else coeff
    yf,yt,tf,tt=coeff
    me=v*np.exp(1j*a)
    i,j=bus_index(s,s.Line.bus1.v),bus_index(s,s.Line.bus2.v)
    v1,v2=me[...,i],me[...,j]
    i1=yf*v1+yt*v2;i2=tf*v1+tt*v2
    S=v1*i1.conj()@scatter(s,s.Line.bus1.v)+v2*i2.conj()@scatter(s,s.Line.bus2.v)
    return i1,i2,S


def load_fields(s,v):
    q=s.PQ;u=q.u.v;V=v[...,bus_index(s,q.bus.v)]
    p=u*(q.config.p2p*q.Ppf.v + q.config.p2i*q.Ipeq.v*V + q.config.p2z*q.Req.v*V**2)
    reactive=u*(q.config.q2q*q.Qpf.v + q.config.q2i*q.Iqeq.v*V + q.config.q2z*q.Xeq.v*V**2)
    return (p+1j*reactive)@scatter(s,q.bus.v)


def fixed_shunts(s,v):
    model=s.Shunt
    static=np.array([name!="test_mixed_pulse" for name in model.idx.v])
    if len(static)==0:return np.zeros_like(v,dtype=complex)
    y=model.u.v*(model.g.v+1j*model.b.v)
    y=np.where(static,y,0)@scatter(s,model.bus.v)
    return abs(v)**2*y.conj()


def static_state(n,op):
    s=create(n,op)
    pv_p=s.PV.p0.v.copy()
    slack_id=int(s.Slack.bus.v[0])
    sha=CASES[n]
    s.TDS.init()
    if not s.TDS.test_ok:raise ValueError("ANDES TDS initialization failed")
    if any(model.u.v.any() for model in (s.PV,s.Slack)):
        raise ValueError("unmatched static injection concurrent with GENROU")
    if np.any(s.GENROU.u.v==0):raise ValueError("offline machine")
    if len(np.unique(s.GENROU.bus.v))!=s.GENROU.n:raise ValueError("device-to-bus aggregation required")
    sorted_g=np.argsort(s.GENROU.bus.v)
    buses=np.array(s.Bus.idx.v,int)
    v=s.Bus.v.v.copy();a=s.Bus.a.v.copy()
    yf,yt,tf,tt=lines(s)
    f,t=scatter(s,s.Line.bus1.v),scatter(s,s.Line.bus2.v)
    Ynet=f.T@(yf[:,None]*f+yt[:,None]*t)+t.T@(tf[:,None]*f+tt[:,None]*t)
    i1,i2,S=network_fields(s,v,a,(yf,yt,tf,tt))
    PQ=load_fields(s,v);sh=fixed_shunts(s,v)
    pg,qg=s.GENROU.Pe.v[sorted_g],s.GENROU.Qe.v[sorted_g]
    gen=np.asarray(s.GENROU.bus.v,int)[sorted_g]
    err=float(np.max(abs((pg+1j*qg)@scatter(s,gen)-PQ-sh-S)))
    if err>2e-6:raise ArithmeticError(f"pre-event KCL check {err}")
    common=dict(bus_ids=buses,gen_bus=gen,gen_ids=np.array(s.GENROU.idx.v,str)[sorted_g],
        edge_ids=np.array(s.Line.idx.v,str),edge_row=np.arange(1,s.Line.n+1,dtype=int),
        edge_from=np.array(s.Line.bus1.v,int),edge_to=np.array(s.Line.bus2.v,int),
        pmu=np.array(PMU[n]),pmu_bus=np.array(PMU[n]),base_mva=float(s.config.mva),case_sha256=sha,
        op_ids=np.array([0,1]),op=np.array([0,1]),op_labels=np.array(["plus","minus"]),reference_bus=slack_id,
        pre_frames=PRE,t=TIMES.copy(),pv_bus=np.array(s.PV.bus.v,int),
        load_bus=np.array(s.PQ.bus.v,int),fixed_shunt_bus=np.array(s.Shunt.bus.v,int),
        fixed_shunt_admittance=np.array(s.Shunt.u.v*(s.Shunt.g.v+1j*s.Shunt.b.v)),
        line_r=s.Line.r.v.copy(),line_x=s.Line.x.v.copy(),tap=s.Line.tap.v.copy(),phase_shift=s.Line.phi.v.copy(),
        line_u=s.Line.u.v.copy(),Yff=yf,Yft=yt,Ytf=tf,Ytt=tt,Ybus_line=Ynet,
        Ybus=Ynet+np.diag(sh.conj()/v**2),p_load_zip=np.array([s.PQ.config.p2p,s.PQ.config.p2i,s.PQ.config.p2z]),
        q_load_zip=np.array([s.PQ.config.q2q,s.PQ.config.q2i,s.PQ.config.q2z]))
    state=dict(V0=v,theta0=a,Qg0=qg,Pg0=pg,Qnet0=S.imag,Pnet0=S.real,
               Pload0=PQ.real,Qload0=PQ.imag,Pshunt_fixed0=sh.real,Qshunt_fixed0=sh.imag,
               I_from0=i1,I_to0=i2,pv_schedule_p=pv_p,kcl_pre_max=err,
               dynamic_load_Req=s.PQ.Req.v.copy(),dynamic_load_Xeq=s.PQ.Xeq.v.copy())
    return common,state


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def export_static():
    plan=[]
    for n in CASES:
        states=[]
        for op in (0,1):
            common,st=static_state(n,op);states.append(st)
        arrays={k:np.stack([st[k] for st in states]) for k in states[0]}
        np.savez_compressed(HERE/f"mixed_static_{n}.npz",**common,**arrays)
        plan.extend(dict(grid=k,op=op,source_bus=bus,source_stratum=layer,level=level,
                         kind=kind,g=g,b=-g/2,on_s=ON,off_s=(OFF if kind=="pulse" else ""))
                    for k,op,bus,layer,level,kind,g in jobs(n))
        print("public initialized operating points",n,len(states),len(jobs(n)),flush=True)
    common,st=static_state(39,-1)
    common.update(op_ids=np.array([-1]),op=np.array([-1]),op_labels=np.array(["old_nominal"]))
    np.savez_compressed(HERE/"mixed_static_old39.npz",**common,**{k:np.stack([v]) for k,v in st.items()})
    write_csv(HERE/"mixed_event_plan.csv",plan)


def independent_line_check(s,v,a,i1,i2):
    """Evaluate the four nonlinear ANDES branch residual formulas separately from Y matrices."""
    e=s.Line
    f,t=bus_index(s,e.bus1.v),bus_index(s,e.bus2.v)
    v1,v2=v[:,f],v[:,t]
    ang=a[:,f]-a[:,t]-e.phi.v
    co,si=np.cos(ang),np.sin(ang)
    scale=v1*v2/e.tap.v
    gy,by=e.ghk.v,e.bhk.v
    p1=v1**2*(e.gh.v+gy)/e.tap.v**2 - scale*(gy*co+by*si)
    q1=-v1**2*(e.bh.v+by)/e.tap.v**2 - scale*(gy*si-by*co)
    p2=v2**2*(e.gh.v+gy) - scale*(gy*co-by*si)
    q2=-v2**2*(e.bh.v+by) + scale*(gy*si+by*co)
    vcomplex=v*np.exp(1j*a)
    err1=abs(vcomplex[:,f]*i1.conj()-(p1+1j*q1)*e.u.v)
    err2=abs(vcomplex[:,t]*i2.conj()-(p2+1j*q2)*e.u.v)
    return float(max(err1.max(),err2.max()))


def simulate_event(job):
    n,op,source,layer,level,kind,g=job
    key=dict(grid=n,op=op,source_bus=source,source_stratum=layer,level=level,kind=kind,g=g,
             event_id=f"andes{n}_d{op}_b{source}_{kind}_g{round(100*g):03d}")
    s=create(n,op,(source,kind,g))
    readstatus=[]
    for stop in (1.60,3.56):
        s.TDS.config.tf=stop
        if not s.TDS.run() or not s.TDS.test_ok:raise ValueError(f"ANDES TDS fail {key}")
        readstatus.append(int(s.Shunt.u.v[s.Shunt.idx.v.index("test_mixed_pulse")]))
    ts=np.asarray(s.dae.ts.t)
    if readstatus!=[1,int(kind=="hold")] or len(ts)==0 or ts[-1]<3.54:
        raise ValueError(f"switch/time coverage invalid {key}")
    yy=np.asarray(s.dae.ts.y)
    def sample(a):
        return np.stack([np.interp(TIMES,ts,c) for c in a.T],axis=1)
    v=sample(yy[:,s.Bus.v.a])
    a=sample(np.unwrap(yy[:,s.Bus.a.a],axis=0))
    machine=np.argsort(s.GENROU.bus.v)
    genbus=np.asarray(s.GENROU.bus.v,int)[machine]
    pg=sample(yy[:,s.GENROU.Pe.a[machine]])
    qg=sample(yy[:,s.GENROU.Qe.a[machine]])
    if not np.isfinite(np.hstack((v,a,pg,qg))).all():raise ValueError(f"nonfinite trajectory {key}")
    i1,i2,network=network_fields(s,v,a)
    loads=load_fields(s,v)
    fixed=fixed_shunts(s,v)
    switched=np.zeros_like(loads)
    event_on=(TIMES>ON) & ((TIMES<OFF) if kind=="pulse" else True)
    ix=bus_index(s,[source])[0]
    switched[:,ix]=(g+1j*g/2)*v[:,ix]**2*event_on
    injected=(pg+1j*qg)@scatter(s,genbus)-loads-fixed-switched
    residual=injected-network
    vc=v*np.exp(1j*a)
    device_current=(injected/vc).conj()
    branch_current=i1@scatter(s,s.Line.bus1.v)+i2@scatter(s,s.Line.bus2.v)
    err_i=float(abs(device_current-branch_current).max())
    err_p=float(abs(residual.real).max());err_q=float(abs(residual.imag).max())
    branch_error=independent_line_check(s,v,a,i1,i2)
    drift=float(max(abs(v[:PRE]-v[:1]).max(),abs(a[:PRE]-a[:1]).max()))
    qpre=float(abs(qg[:PRE]-qg[:1]).max())
    peak=float(abs(v[PRE:]-v[:PRE].mean(0)).max())
    # event switches are halfway between reporting times; there is no boundary-frame exclusion.
    if max(err_i,err_p,err_q)>2e-4 or branch_error>5e-9 or drift>1e-4 or peak<1e-7:
        raise ArithmeticError(f"mixed-network identity or event acceptance failed {key}: "
                              f"KCL {(err_p,err_q,err_i)} terminal {branch_error} pre {drift} peak {peak}")
    audit=dict(**key,status="valid",pre_va_drift=drift,pre_qg_drift=qpre,peak_voltage_change=peak,
               kcl_P_max=err_p,kcl_Q_max=err_q,kcl_I_max=err_i,terminal_PQ_max=branch_error,
               min_v=float(v.min()),max_v=float(v.max()),final_time=float(ts[-1]),
               mid_status=readstatus[0],final_status=readstatus[-1],raw_steps=len(ts))
    data=dict(V=v,theta=a,Pg=pg,Qg=qg,I_from=i1,I_to=i2,Pnet=network.real,Qnet=network.imag,
              Pload=loads.real,Qload=loads.imag,Pshunt_fixed=fixed.real,Qshunt_fixed=fixed.imag,
              Pevent=switched.real,Qevent=switched.imag,device_on=event_on,
              V_pre=v[:PRE].mean(0),theta_pre=a[:PRE].mean(0),Qg_pre=qg[:PRE].mean(0))
    return key,audit,data


def run_record(job):
    try:
        return job,simulate_event(job),""
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
        return job,None,str(exc)


def export_events(workers,lock=None):
    statics={}
    audits=[];manifest={}
    for n in CASES:
        with np.load(HERE/f"mixed_static_{n}.npz",allow_pickle=False) as s:
            statics[n]={k:s[k] for k in ("bus_ids","gen_bus","gen_ids","edge_from","edge_to","edge_ids","edge_row",
                                         "Yff","Yft","Ytf","Ytt","base_mva","case_sha256","pmu","reference_bus")}
    alljobs=[j for n in CASES for j in jobs(n)]
    def consume(results):
        for job,result,error in results:
            n,op,b,layer,level,kind,g=job
            if result is None:
                audits.append(dict(grid=n,op=op,source_bus=b,source_stratum=layer,level=level,kind=kind,g=g,
                                   status="failed",reason=error))
                continue
            key,audit,data=result
            audits.append(audit)
            for k,v in {**key,**data}.items():buffers[n].setdefault(k,[]).append(v)
    buffers={n:{} for n in CASES}
    if workers==1:consume(map(run_record,alljobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            consume(pool.map(run_record,alljobs,chunksize=1))
    write_csv(HERE/"mixed_solver_audit.csv",audits)
    for n,stack in buffers.items():
        count=len(stack.get("event_id",[]))
        if not count:raise ValueError(f"No valid events {n}; see mixed_solver_audit.csv")
        b={k:np.stack(v) for k,v in stack.items()}
        destination=HERE/f"mixed_test_{n}.npz"
        np.savez_compressed(destination,**statics[n],**b,t=TIMES,pre_frames=PRE,
                            level_g=np.array([v[1] for v in EVENTS]),
                            prior_sha256=sha256((HERE/f"mixed_static_{n}.npz").read_bytes()).hexdigest())
        manifest[str(n)]=dict(attempted=len(jobs(n)),accepted=count,
                              sha256=sha256(destination.read_bytes()).hexdigest())
    manifest["generator_sha256"]=sha256(Path(__file__).read_bytes()).hexdigest()
    if lock is not None:
        manifest["analysis_lock_file"]=lock.name
        manifest["analysis_lock_sha256"]=sha256(lock.read_bytes()).hexdigest()
    (HERE/"mixed_result_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf8")
    print("Finished independent ANDES generation; acceptance by grid",[(n,manifest[str(n)]["accepted"]) for n in CASES])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("static","events"))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--lock",type=Path,help="optional frozen analysis manifest to identify in run metadata")
    args=p.parse_args()
    if args.stage=="static":
        export_static()
    else:
        export_events(args.workers,args.lock)


if __name__=="__main__":
    main()

