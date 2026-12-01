"""Shared Kirchhoff-constrained discrepancy prior. No per-bus fitted parameters."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'E2'))
import e2_core as e2
from e2_core import *
from e2_data import specs_for,added_all
from scipy.linalg import null_space,block_diag
from scipy.fft import dct
HERE=Path(__file__).resolve().parent

def spatial(st,op):
    oi=int(np.flatnonzero(st['op_ids']==op)[0]);v=st['V0'][oi]*np.exp(1j*st['theta0'][oi])
    Y=st['Ybus_line']+np.diag((st['Pload0'][oi]-1j*st['Qload0'][oi]+st['Pshunt_fixed0'][oi]-1j*st['Qshunt_fixed0'][oi])/abs(v)**2)
    gen=np.array([list(st['bus_ids']).index(b) for b in st['gen_bus']]);nong=np.setdiff1d(np.arange(len(v)),gen)
    N=null_space(Y[nong],rcond=1e-11)
    assert N.shape[1]==len(gen)
    Dv=np.column_stack([N,1j*N])
    # Equal voltage-space prior in an orthonormal nullspace; arbitrary basis rotations leave it unchanged.
    Dv*=.01*np.sqrt(len(v)/N.shape[1])
    dv=(Dv*np.exp(-1j*np.angle(v))[:,None]).real
    dt=(Dv/v[:,None]).imag
    ig=Y@v
    dq=(Dv*ig.conj()[:,None]+v[:,None]*(Y@Dv).conj()).imag[gen]
    fr=np.array([list(st['bus_ids']).index(b) for b in st['edge_from']]);to=np.array([list(st['bus_ids']).index(b) for b in st['edge_to']])
    di=st['Yff'][:,None]*Dv[fr]+st['Yft'][:,None]*Dv[to]
    S=np.concatenate([dv,dt,dq,di.real,di.imag])
    return S,float(np.max(abs(Y[nong]@Dv)))

def temporal(k):
    t=np.arange(NT)+.5
    return np.cos(np.pi*np.outer(t,np.arange(k))/NT)*np.r_[1,np.full(k-1,np.sqrt(2))][None,:]

def tinv(a,nc):
    rest=a.shape[1:];v=a.reshape((NT,nc)+rest)
    return (v-v.sum(axis=0,keepdims=True)/(PRE+NT)).reshape(a.shape)

def prepare_posterior(c,S,k,scale):
    tb=temporal(k)/(1+np.arange(k)**2)[None,:]**.5
    R=(np.einsum('tc,of->tofc',tb,S)*scale).reshape(NT,S.shape[0],-1)
    Z=np.concatenate([c['X'][:,:S.shape[0]],R],axis=2)
    sd=np.repeat([old.SIGMA_V,old.SIGMA_A],10)
    O=(Z[:,c['basecols']]/sd[None,:,None]).reshape(-1,Z.shape[-1])
    reg=block_diag(wd.R,np.eye(R.shape[-1]));iv=tinv(O,20)
    cov=cho_solve(cho_factor(O.T@iv+reg),np.eye(O.shape[1]))
    J=cov@iv.T
    M=c['L'].T@Z[:,c['hidden']].reshape(-1,Z.shape[-1])/len(c['L'])
    return dict(Z=Z,J=J,cov=cov,M=M,MC=M@cov)

def predict_moments(c,p,measurement,adds):
    mu=measurement@p['J'].T;c0=measurement@c['J'].T
    errproj=mu@p['M'].T-c0@c['W']
    answer=[]
    for (lab,kind,q,cols),a in zip(specs_for(c),adds):
        Ha=(p['Z'][:,cols]/np.array(old.sigmas(kind,q))[None,:,None]).reshape(-1,p['Z'].shape[-1])
        K=a['Je']@Ha
        dc=measurement@(a['Jb']-c['J']).T+mu@K.T
        b=np.sum(errproj*dc,axis=1)+np.sum(p['MC']*K)
        h=np.einsum('bi,ij,bj->b',dc,c['W'],dc)+np.sum((K@p['cov']@K.T)*c['W'])+a['extra_var']
        answer.append(np.column_stack([b,h]))
    return np.stack(answer,axis=1)

def predict_components(c,p,measurement,adds):
    mu=measurement@p['J'].T;c0=measurement@c['J'].T
    errproj=mu@p['M'].T-c0@c['W'];answer=[]
    for (lab,kind,q,cols),a in zip(specs_for(c),adds):
        Ha=(p['Z'][:,cols]/np.array(old.sigmas(kind,q))[None,:,None]).reshape(-1,p['Z'].shape[-1])
        K=a['Je']@Ha;dc=measurement@(a['Jb']-c['J']).T+mu@K.T
        bd=np.sum(errproj*dc,axis=1);bc=np.sum(p['MC']*K)
        hd=np.einsum('bi,ij,bj->b',dc,c['W'],dc);hc=np.sum((K@p['cov']@K.T)*c['W'])
        answer.append(np.column_stack([bd,np.full(len(bd),bc),hd,np.full(len(bd),hc),
            np.full(len(bd),a['extra_var']),np.full(len(bd),a['Bnoise']),np.full(len(bd),a['Hnoise']),np.full(len(bd),a['nominal_gain'])]))
    return np.stack(answer,axis=1)

def get_context(st,op,source):
    c=e2.base_context(old.prepare(st,op),source,st)
    return c,added_all(c)
