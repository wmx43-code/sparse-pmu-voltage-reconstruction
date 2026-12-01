"""IEEE 118 MATPOWER topology with EXPLICITLY SYNTHETIC high-order dynamics.

This is not an official IEEE 118 dynamic benchmark. The network data are the
existing locked MATPOWER case118.m; all synchronous machines use ANDES GENROU
defaults with specified nonzero damping, TGOV1 governors and SEXS exciters.
Neither parameter values nor topology are learned from validation outcomes.
"""
from pathlib import Path
import os,sys,hashlib,json,logging
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
HERE118=Path(__file__).resolve().parent
PROJECT=Path(__file__).resolve().parents[3]
sys.path.insert(0,'F:/claude1/tmp/review4/runtime')
sys.path.insert(0,str(PROJECT/'aux_mixed/recompute'))
import numpy as np
import mixed_andes_data as md
import andes

CASE=PROJECT/'aux_base/ieee_cases/data/case118.m'
CASE_SHA='bc2e6f22b4b9e776572885ee4b50e4f4ab2ee0c5577e9126e86d906f14c4b5f7'
LABEL='IEEE118 MATPOWER topology + synthetic GENROU/TGOV1/SEXS dynamics'

def create(op=0,event=None,*,shift=None,on=1.29,off=1.95):
    assert andes.__version__=='1.10.1'
    assert hashlib.sha256(CASE.read_bytes()).hexdigest()==CASE_SHA
    logging.getLogger('andes').setLevel(logging.ERROR)
    s=andes.load(str(CASE),setup=False,no_output=True,default_config=True,
                 pycode_path=str(PROJECT/'aux_trend/ANDES_pycode'))
    shift={} if shift is None else dict(shift)
    assert abs(sum(shift.values()))<1e-10
    for bus,delta in shift.items():
        i=s.PV.bus.v.index(bus);s.PV.p0.v[i]+={0:1,1:-1,-1:0}[op]*delta
        assert s.PV.pmin.v[i]<=s.PV.p0.v[i]<=s.PV.pmax.v[i]
    for model in (s.PV,s.Slack):
        for i,(gid,bus) in enumerate(zip(model.idx.v,model.bus.v)):
            ib=s.Bus.idx.v.index(bus)
            # A single public rule sets the device rating, independent of trajectories.
            rating=max(100.,float(model.pmax.v[i])*s.config.mva)
            idx=f'SG_{bus}'
            s.add('GENROU',dict(idx=idx,bus=bus,gen=gid,Sn=rating,
                  Vn=s.Bus.Vn.v[ib],D=2.,M=6.,ra=0.,xl=.15,xd=1.9,xq=1.7,
                  xd1=.302,xd2=.2,xq1=.5,xq2=.2,Td10=8.,Td20=.04,Tq10=.8,Tq20=.02,
                  S10=0.,S12=1.))
            s.add('TGOV1',dict(idx=f'GOV_{bus}',syn=idx,R=.05,T1=.5,T2=2.,T3=5.,
                              VMAX=1.5,VMIN=0.,Dt=0.))
            s.add('SEXS',dict(idx=f'AVR_{bus}',syn=idx,TATB=.1,TB=1.,K=20.,TE=.1,
                             EMIN=-10.,EMAX=10.))
    if event is not None:
        bus,kind,g,*tail=event;ratio=tail[0] if tail else .5
        s.add('Shunt',dict(idx='test_mixed_pulse',bus=bus,u=0,Sn=s.config.mva,
              Vn=s.Bus.Vn.v[s.Bus.idx.v.index(bus)],g=g,b=-g*ratio))
        for t in ((on,off) if kind=='pulse' else (on,)):
            s.add('Toggle',dict(model='Shunt',dev='test_mixed_pulse',t=t))
    s.setup();s.PFlow.config.tol=1e-9
    if not s.PFlow.run():raise ValueError('ANDES 118 power flow failed')
    s.TDS.config.tstep=.01;s.TDS.config.fixt=1;s.TDS.config.no_tqdm=1
    return s

def static_state(op=0,*,pmu=None,shift=None):
    s=create(op,shift=shift);pv_p=s.PV.p0.v.copy();slack_id=int(s.Slack.bus.v[0])
    s.TDS.init()
    assert s.TDS.test_ok
    assert not any(model.u.v.any() for model in (s.PV,s.Slack))
    assert np.all(s.GENROU.u.v!=0) and len(np.unique(s.GENROU.bus.v))==s.GENROU.n
    order=np.argsort(s.GENROU.bus.v);buses=np.array(s.Bus.idx.v,int)
    v=s.Bus.v.v.copy();a=s.Bus.a.v.copy();yf,yt,tf,tt=md.lines(s)
    f,t=md.scatter(s,s.Line.bus1.v),md.scatter(s,s.Line.bus2.v)
    Ynet=f.T@(yf[:,None]*f+yt[:,None]*t)+t.T@(tf[:,None]*f+tt[:,None]*t)
    i1,i2,S=md.network_fields(s,v,a,(yf,yt,tf,tt));PQ=md.load_fields(s,v);sh=md.fixed_shunts(s,v)
    pg,qg=s.GENROU.Pe.v[order],s.GENROU.Qe.v[order];gen=np.asarray(s.GENROU.bus.v,int)[order]
    err=float(np.max(abs((pg+1j*qg)@md.scatter(s,gen)-PQ-sh-S)))
    if err>2e-6:raise ArithmeticError(f'IEEE118 initial KCL {err}')
    pmu=np.array([] if pmu is None else pmu,int)
    common=dict(bus_ids=buses,gen_bus=gen,gen_ids=np.array(s.GENROU.idx.v,str)[order],
        edge_ids=np.array(s.Line.idx.v,str),edge_row=np.arange(1,s.Line.n+1,dtype=int),
        edge_from=np.array(s.Line.bus1.v,int),edge_to=np.array(s.Line.bus2.v,int),
        pmu=pmu,pmu_bus=pmu,base_mva=float(s.config.mva),case_sha256=CASE_SHA,
        op_ids=np.array([0,1]),op=np.array([0,1]),op_labels=np.array(['plus','minus']),reference_bus=slack_id,
        pre_frames=md.PRE,t=md.TIMES.copy(),pv_bus=np.array(s.PV.bus.v,int),
        load_bus=np.array(s.PQ.bus.v,int),fixed_shunt_bus=np.array(s.Shunt.bus.v,int),
        fixed_shunt_admittance=np.array(s.Shunt.u.v*(s.Shunt.g.v+1j*s.Shunt.b.v)),
        line_r=s.Line.r.v.copy(),line_x=s.Line.x.v.copy(),tap=s.Line.tap.v.copy(),phase_shift=s.Line.phi.v.copy(),
        line_u=s.Line.u.v.copy(),Yff=yf,Yft=yt,Ytf=tf,Ytt=tt,Ybus_line=Ynet,
        Ybus=Ynet+np.diag(sh.conj()/v**2),p_load_zip=np.array([s.PQ.config.p2p,s.PQ.config.p2i,s.PQ.config.p2z]),
        q_load_zip=np.array([s.PQ.config.q2q,s.PQ.config.q2i,s.PQ.config.q2z]),dynamics_label=LABEL)
    state=dict(V0=v,theta0=a,Qg0=qg,Pg0=pg,Qnet0=S.imag,Pnet0=S.real,
        Pload0=PQ.real,Qload0=PQ.imag,Pshunt_fixed0=sh.real,Qshunt_fixed0=sh.imag,
        I_from0=i1,I_to0=i2,pv_schedule_p=pv_p,kcl_pre_max=err,
        dynamic_load_Req=s.PQ.Req.v.copy(),dynamic_load_Xeq=s.PQ.Xeq.v.copy())
    return common,state

def preflight():
    common,state=static_state()
    sys.path.insert(0,str(PROJECT/'aux_base/ieee_cases'))
    from ieee_cases import PowerFlow
    from andes.io.matpower import m2mpc
    independent=PowerFlow(118)
    pf_voltage_error=float(abs(state['V0']*np.exp(1j*state['theta0'])-independent.v0).max())
    network_error=float(abs(common['Ybus']-independent.y).max())
    # Native ANDES Line 1.10.1 uses r+1e-8 and x+1e-8. Account for this
    # declared numerical regularization in the independent primitive assembly.
    raw=m2mpc(str(CASE));Yreg=np.zeros_like(independent.y)
    for br in raw['branch']:
        if br[10]<=0:continue
        i,j=independent.ix[int(br[0])],independent.ix[int(br[1])]
        y=1/complex(br[2]+1e-8,br[3]+1e-8);tap=(br[8] or 1)*np.exp(1j*np.deg2rad(br[9]))
        Yreg[i,i]+=(y+1j*br[4]/2)/abs(tap)**2;Yreg[j,j]+=y+1j*br[4]/2
        Yreg[i,j]-=y/tap.conjugate();Yreg[j,i]-=y/tap
    Yreg[np.diag_indices(118)]+=(raw['bus'][:,4]+1j*raw['bus'][:,5])/raw['baseMVA']
    regularized_error=float(abs(common['Ybus']-Yreg).max())
    assert pf_voltage_error<1e-6 and regularized_error<1e-9
    # Engineering smoke test only; never include it in any formal validation panel.
    bus,kind,g,ratio=49,'pulse',.24,.5;on,off=1.29,1.95
    s=create(0,(bus,kind,g,ratio),on=on,off=off)
    for stop in (1.60,3.56):
        s.TDS.config.tf=stop
        assert s.TDS.run() and s.TDS.test_ok
    ts=np.asarray(s.dae.ts.t);yy=np.asarray(s.dae.ts.y)
    sample=lambda x:np.stack([np.interp(md.TIMES,ts,c) for c in x.T],axis=1)
    v=sample(yy[:,s.Bus.v.a]);theta=sample(np.unwrap(yy[:,s.Bus.a.a],axis=0));order=np.argsort(s.GENROU.bus.v)
    gen=np.array(s.GENROU.bus.v,int)[order];pg=sample(yy[:,s.GENROU.Pe.a[order]]);qg=sample(yy[:,s.GENROU.Qe.a[order]])
    i1,i2,network=md.network_fields(s,v,theta);loads=md.load_fields(s,v);fixed=md.fixed_shunts(s,v)
    switched=np.zeros_like(loads);active=(md.TIMES>on)&(md.TIMES<off);ib=md.bus_index(s,[bus])[0]
    switched[:,ib]=(g+1j*g*ratio)*v[:,ib]**2*active
    inj=(pg+1j*qg)@md.scatter(s,gen)-loads-fixed-switched;res=inj-network;vc=v*np.exp(1j*theta)
    current=float(abs((inj/vc).conj()-(i1@md.scatter(s,s.Line.bus1.v)+i2@md.scatter(s,s.Line.bus2.v))).max())
    branch=md.independent_line_check(s,v,theta,i1,i2)
    audit=dict(label=LABEL,engineering_only=True,formal_validation=False,case_sha256=CASE_SHA,
        buses=s.Bus.n,generators=s.GENROU.n,branches=s.Line.n,states=s.dae.n,
        kcl_pre=float(state['kcl_pre_max']),kcl_P=float(abs(res.real).max()),kcl_Q=float(abs(res.imag).max()),
        kcl_I=current,terminal_PQ=float(branch),quiet_drift=float(abs(v[:md.PRE]-v[0]).max()),
        independent_PowerFlow_voltage_max=pf_voltage_error,independent_Ybus_max=network_error,
        independent_ANDES_regularized_Ybus_max=regularized_error,
        peak_voltage_change=float(abs(v[md.PRE:]-v[:md.PRE].mean(0)).max()),min_voltage=float(v.min()),
        max_voltage=float(v.max()),final_time=float(ts[-1]),source=bus,g=g,q_p_ratio=ratio)
    assert max(audit[k] for k in ('kcl_P','kcl_Q','kcl_I'))<2e-4,audit
    assert audit['terminal_PQ']<5e-9 and audit['quiet_drift']<1e-4,audit
    (HERE118/'preflight.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    common.update(op_ids=np.array([-1]),op=np.array([-1]),op_labels=np.array(['nominal_engineering_only']))
    np.savez_compressed(HERE118/'engineering_static118.npz',**common,**{k:np.stack([v]) for k,v in state.items()})
    print(json.dumps(audit,indent=2))

if __name__=='__main__':preflight()
