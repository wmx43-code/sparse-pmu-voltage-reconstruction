"""Old-data energy proxies and exact noise contractions for homogeneous gain models."""
from pathlib import Path
import sys
HERE8=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE8.parent/'E6'))
from e6_features import *

def physical_grams(st,op,source,c,prepared=None):
    # Cross-grid callers pass cross_model.prepare(st,op); the default reproduces
    # the immutable IEEE39 development dictionary without altering its old code.
    grid,_,_,_,oi=old.prepare(st,op) if prepared is None else prepared;n=grid.n;k=grid.ng
    X=c['X'];v0=grid.v0;dtheta=X[:,n:2*n]-X[:,n:2*n].mean(axis=1,keepdims=True)
    dv=np.exp(1j*np.angle(v0))[None,:,None]*(X[:,:n]+1j*abs(v0)[None,:,None]*dtheta)
    index={int(v):j for j,v in enumerate(st['bus_ids'])}
    fr=np.array([index[int(x)] for x in st['edge_from']]);to=np.array([index[int(x)] for x in st['edge_to']])
    z=st['line_r']+1j*st['line_x'];beta=-np.imag(1/z)*st['line_u']
    if beta.min()<-1e-12:raise ValueError('Negative inductive weight: the positive proxy is not valid')
    tap=st['tap']*np.exp(1j*st['phase_shift']);edge=dv[:,fr]/tap[None,:,None]-dv[:,to]
    Wfield=.5*np.einsum('tei,e,tej->ij',edge.conj(),beta,edge).real/(NT*beta.sum())
    A,B,_,_=grid.tangent(coupled=True)
    state_kernel=old.kernel(wd._Outputs((A,B,np.eye(3*k),np.zeros((3*k,2*n)))),True)
    # The last four shared-phase Legendre columns are observation-reference terms;
    # they are zero here and do not become internal kinetic states automatically.
    state_design=wd._shifted(grid,source,state_kernel);omega=state_design[:,k:2*k]
    mass=grid.rat*grid.m
    Wkin=.5*np.einsum('tki,k,tkj->ij',omega,mass,omega)/(NT*mass.sum())
    Wvoltage=np.einsum('tni,tnj->ij',X[:,:n],X[:,:n])/(NT*n)
    for W in (Wvoltage,Wfield,Wkin):
        if np.linalg.eigvalsh(W).min()<-1e-9:raise ArithmeticError('Energy Gram is not PSD')
    # Gauge invariance: common phase basis columns do not change the field proxy.
    gauge=float(np.max(abs(Wfield[32:])))
    return np.stack([Wvoltage,Wfield,Wkin]),dict(inductive_beta_min=float(beta.min()),gauge_common_phase_gram_max=gauge,
        labels=['full_replay_voltage_energy','gauge_removed_inductive_field_proxy','surrogate_kinetic_energy'],
        interpretation='Field and kinetic terms are normalized positive proxies of the simplified model, not the full lossy plant storage')

def moment_noise(c,p,adds):
    """Analytic expectation of the two quadratic mean-moment features under original noise."""
    nc=len(c['basecols']);J=c['J'];Jp=p['J'];W=c['W'];M=p['M']
    error_map=M@Jp-W@J
    out=[]
    for (_,kind,q,cols),a in zip(specs_for(c),adds):
        Ha=(p['Z'][:,cols]/np.asarray(old.sigmas(kind,q))[None,:,None]).reshape(-1,p['Z'].shape[-1]);K=a['Je']@Ha
        dc=a['Jb']-J+K@Jp
        bd=float(np.trace(e2.covariance(error_map,dc,nc)))
        hd=float(np.sum(W*e2.covariance(dc,dc,nc)))
        out.append([bd,hd])
    return np.array(out)

def main():
    d=read_npz(HERE4/'E4_development.npz');phis=[];pnoise=[];mn=[];basevars=[];meta=[];at=0
    for dataset,st,data,count in dataset_plan():
        last=None
        for i in range(count):
            op=int(data['op'][i]);source=int(data['source_bus'][i]);key=(op,source)
            if key!=last:
                c,adds=get_context(st,op,source);S,_=spatial(st,op);p=posterior_general(c,S,8,.01)
                grams,audit=physical_grams(st,op,source,c);cov=e2.covariance(c['J'],c['J'],len(c['basecols']))
                pn=np.r_[np.einsum('kij,ij->k',grams,cov),c['feature_noise'][1]*old.SIGMA_V**2,c['feature_noise'][2]*old.SIGMA_A**2]
                nn=moment_noise(c,p,adds);meta.append(dict(dataset=dataset,op=op,source=source,**audit));last=key
            seed={'old':[20261129,2002,0,i],'E1':[20261129,4000,1,i],'E2':[20261129,2002,1,i],'E3primary':[20261129,3003,i]}[dataset]
            raw=old.channel_array(data,i);obs=e2.base_observe(c,raw[:,c['basecols']],seed);coef=obs['coeff']
            qphys=np.einsum('bi,kij,bj->bk',coef,grams,coef)
            residual=(obs['features'][:,1:]+c['feature_noise'][None,1:])*np.array([old.SIGMA_V**2,old.SIGMA_A**2])
            phis.append(np.column_stack([qphys,residual]));pnoise.extend([pn]*NREPS);mn.extend([nn]*NREPS);basevars.extend([c['basevar']]*NREPS)
            at+=NREPS;print('E8 physical',dataset,i+1,'/',count,flush=True)
    assert at==len(d['features'])
    np.savez_compressed(HERE8/'E8_physical.npz',physical=np.concatenate(phis),physical_noise=pnoise,moment_noise=mn,basevar=basevars)
    write_json(HERE8/'E8_physical_audit.json',dict(events=at//NREPS,development_sha256=sha(HERE4/'E4_development.npz'),
        contexts=meta,physical_sha256=sha(HERE8/'E8_physical.npz'),new_confirmation_read=False))
if __name__=='__main__':main()
