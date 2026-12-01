"""Assess the ORIGINAL water-model estimator using a public-dynamics conditional proxy.
The added information is a known full device/control model, not future trajectories.
"""
from pathlib import Path
import sys
_ROOT11=Path(__file__).resolve().parent
sys.path.insert(0,str(_ROOT11.parent/'cross_grid'))
from cross_model import *
import dae_ports as dp
sys.path.insert(0,str(CROSS/'ieee118'))
import ieee118_interface as ext118
RISK11=_ROOT11

def public_descriptor(st,op):
    n=len(st['bus_ids']);oi=int(np.flatnonzero(st['op_ids']==op)[0])
    s=ext118.create(-1) if n==118 else md.create(n,-1)
    # Static dispatch is part of the information available before the event.
    dispatch={int(b):p for b,p in zip(st['pv_bus'],st['pv_schedule_p'][oi])}
    s.PV.p0.v[:]=[dispatch[int(b)] for b in s.PV.bus.v]
    if not s.PFlow.run():raise RuntimeError('Public dispatch PFlow failed')
    d=dp.export_descriptor(s)
    assert np.array_equal(d['bus_ids'],st['bus_ids']) and np.array_equal(d['gen_bus'],st['gen_bus'])
    actual=d['base_output'][:n]*np.exp(1j*d['base_output'][n:2*n])
    expected=st['V0'][oi]*np.exp(1j*st['theta0'][oi])
    discrepancy=float(np.max(abs(actual-expected)))
    if discrepancy>2e-6:raise ArithmeticError(('Public operating point mismatch',discrepancy))
    return d,discrepancy

def response_design(c,st,op,source,d,width=8,substeps=4):
    n=len(st['bus_ids']);ng=len(st['gen_bus']);ne=len(st['edge_from']);i=list(st['bus_ids']).index(source)
    k,audit=dp.triangle_kernel(d,nt=NT+2,columns=[i,n+i],width_steps=width,substeps=substeps,return_audit=True)
    # Same physical input normalization as the original water dictionary.
    grid,_=operating_grid(st,op);input_scale=.04/abs(grid.z[i,i]*grid.v0[i])
    shifts=list(range(0,NT,width));nb=len(shifts);pdim=2*nb+4
    Z=np.zeros((NT,k.shape[1],pdim))
    for part in range(2):
        for j,delay in enumerate(shifts):Z[delay:,:,part*nb+j]=k[:NT-delay,:,part]*input_scale
    Z[:,n:2*n,-4:]=wd.PHASE[:,None,:]
    oi=int(np.flatnonzero(st['op_ids']==op)[0]);i0=st['I_from0'][oi]
    Z[:,2*n+ng:2*n+ng+ne,-4:]=-i0.imag[None,:,None]*wd.PHASE[:,None,:]
    Z[:,2*n+ng+ne:2*n+ng+2*ne,-4:]=i0.real[None,:,None]*wd.PHASE[:,None,:]
    D=np.diff(np.eye(nb),axis=0);R=block_diag(np.kron(np.eye(2),.35*np.eye(nb)+5*D.T@D),1e-6*np.eye(4))
    assert Z.shape[1]==2*n+ng+2*ne
    return Z,R,audit

def conditional_posterior(c,Z,R,multiplier=1.):
    ns=len(c['basecols'])//2;sd=np.repeat([old.SIGMA_V,old.SIGMA_A],ns)
    O=(Z[:,c['basecols']]/sd[None,:,None]).reshape(-1,Z.shape[-1]);iv=tinv(O,2*ns)
    reg=R.copy();reg[:-4,:-4]*=multiplier
    cov=cho_solve(cho_factor(O.T@iv+reg),np.eye(O.shape[-1]));J=cov@iv.T
    M=c['L'].T@Z[:,c['hidden']].reshape(-1,Z.shape[-1])/len(c['L'])
    return dict(Z=Z,J=J,cov=cov,M=M,MC=M@cov)

def predict(c,p,measurement,adds):
    # Only original-station data are arguments; no added-meter readings/target values.
    bh=predict_moments(c,p,measurement,adds);B=bh[:,:,0];H=bh[:,:,1]
    gain=2*B-H;alpha=np.divide(B,H,out=np.zeros_like(B),where=H>0).clip(0,1)
    ln=p['Z'][:,c['hidden']].reshape(-1,p['Z'].shape[-1]);mu=measurement@p['J'].T
    e=mu@ln.T-measurement@c['J'].T@c['L'].T;W=ln.T@ln/len(ln)
    energy=np.mean(e**2,1)+float(np.sum(W*p['cov']))
    cone=float(np.max(B**2-energy[:,None]*H))
    if cone>1e-16:raise ArithmeticError(('conditional moment cone failed',cone))
    return dict(gain=gain,alpha=alpha,B=B,H=H,E=energy,cone_max=cone)

def smoke():
    st,data=old.old_data();d,error=public_descriptor(st,-1);c,adds=context(st,-1,31)
    Z,R,audit=response_design(c,st,-1,31,d);p=conditional_posterior(c,Z,R)
    obs=observe(c,old.channel_array(data,0)[:,c['basecols']],[20261129,11001])
    out=predict(c,p,obs['yc'][None]+obs['z'],adds)
    write_json(RISK11/'posterior_engineering_check.json',dict(public_point_error=error,design=list(Z.shape),
        moments_shape=list(out['gain'].shape),conditional_cone_max=out['cone_max'],kernel=audit,
        engineering_only=True,empirical_accuracy_not_scored=True,information_budget='Known public full device dynamics'))
    print('Conditional DAE proxy engineering check passed',flush=True)
if __name__=='__main__':smoke()
