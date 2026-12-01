"""Finite-depth Port-Annihilator Lift (PAL), project-specific composite estimator.
KCL/Kron, nullspaces, spectral ridge and DCT are established mathematics.
No hidden truth, dynamic labels or device controls are inputs to this module.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t6_common import *
from scipy.fft import dct, idct

CONFIGS = [(0.,0)] + [(lam,knee) for lam in (10.,1.,.1,.01) for knee in (6,12,32)]

class PortSpace:
    def __init__(self, st, op, source):
        self.n = len(st['bus_ids'])
        oi = list(st['op_ids']).index(op)
        self.v0 = st['V0'][oi].copy()
        self.a0 = st['theta0'][oi].copy()
        self.u0 = self.v0*np.exp(1j*self.a0)
        self.phase = np.exp(1j*self.a0)
        self.tscale = .003*self.v0
        ports = set(map(int,st['gen_bus']))|{int(source)}
        self.interior = np.array([i for i,b in enumerate(st['bus_ids']) if int(b) not in ports],dtype=int)
        self.ports = [int(b) for b in st['bus_ids'] if int(b) in ports]
        if not np.allclose(st['p_load_zip'],[0,0,1],atol=1e-12) or not np.allclose(st['q_load_zip'],[0,0,1],atol=1e-12):
            raise ValueError('PAL-v1 requires declared constant-Z loads')
        yl = (st['Pload0'][oi]-1j*st['Qload0'][oi])/self.v0**2
        Y = st['Ybus'] + np.diag(yl)
        self.K = Y[self.interior]
        err = float(np.max(abs(self.K@self.u0))) if len(self.interior) else 0.
        if err>1e-7:
            raise ValueError('public steady-state KCL invariant failed')
        # delta_u = T x with real x=[radial/.01, tangential/(.003*V0)].
        T = np.concatenate([np.diag(.01*self.phase), np.diag(1j*self.tscale*self.phase)],axis=1)
        KT = self.K@T
        C = np.concatenate([KT.real,KT.imag],axis=0)
        norms = np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-15)
        self.C = C/norms
        self.U = null_space(self.C,rcond=1e-11)
        if self.U.shape[1] != 2*len(ports):
            raise ArithmeticError('unexpected annihilator rank')
        self.audit = dict(port_count=len(ports),nullity=self.U.shape[1],steady_kcl=err,
            orthogonality=float(np.max(abs(self.U.T@self.U-np.eye(self.U.shape[1])))),
            null_residual=float(np.max(abs(self.C@self.U))) if len(self.C) else 0.)

    def to_x(self,u,indices=None):
        ix=np.arange(self.n) if indices is None else np.asarray(indices)
        z=(u-self.u0[ix])*self.phase[ix].conj()
        return np.concatenate([z.real/.01,z.imag/self.tscale[ix]],axis=-1)

    def to_u(self,x):
        z=.01*x[...,:self.n]+1j*self.tscale*x[...,self.n:]
        return self.u0+self.phase*z

    def base_x(self,base):
        return self.to_x((self.v0+base[...,:self.n])*np.exp(1j*(self.a0+base[...,self.n:])))

    def observed_x(self,yv,ya,si,bias_correct=True):
        corr=np.exp(.5*.003**2*(1+1/PRE)) if bias_correct else 1.
        u=(self.v0[si]+yv)*np.exp(1j*(self.a0[si]+ya))*corr
        return self.to_x(u,si)

class PAL:
    def __init__(self,space,si):
        self.space=space
        self.si=np.asarray(si)
        self.rows=np.r_[self.si,space.n+self.si]
        self.A=space.U[self.rows]
        self.L,self.s,self.Vt=np.linalg.svd(self.A,full_matrices=False)
        tol=np.finfo(float).eps*max(self.A.shape)*self.s[0]
        self.rank=int(np.sum(self.s>tol))

    def prepare(self,base,yv,ya,bias_correct=True):
        cb=dct(self.space.base_x(base)@self.space.U,axis=1,norm='ortho')
        y=dct(self.space.observed_x(yv,ya,self.si,bias_correct),axis=1,norm='ortho')
        residual=y-cb@self.A.T
        return cb,residual@self.L

    def coefficients(self,prepared,cfg):
        lam,knee=cfg
        if lam<=0:
            raise ValueError('off is an explicit original-output route')
        cb,innovation=prepared
        modes=np.arange(NT,dtype=float)
        reg=lam*(1+(modes/knee)**4)
        reg[0]*=1+NT/PRE
        factor=self.s[None,:]/(self.s[None,:]**2+reg[:,None])
        return cb+(innovation*factor[None,:,:])@self.Vt

    def predict(self,base,yv,ya,cfg,prepared=None,return_phasor=False):
        if cfg[0]==0:
            # Preserve exact old voltage values, not a nonlinear round-trip.
            if return_phasor:
                return (self.space.v0+base[...,:self.space.n])*np.exp(1j*(self.space.a0+base[...,self.space.n:])),dict(off=True,fallback=False)
            return base[...,:self.space.n],dict(off=True,fallback=False)
        rec=dict(off=False,fallback=False,observable_rank=self.rank,nullity=self.space.U.shape[1])
        try:
            if prepared is None:
                prepared=self.prepare(base,yv,ya)
            c=self.coefficients(prepared,cfg)
            x=idct(c@self.space.U.T,axis=1,norm='ortho')
            u=self.space.to_u(x)
            if not np.isfinite(u).all() or abs(u).min()<.1 or abs(u).max()>2.:
                raise ArithmeticError('PAL voltage trust/finiteness')
            rec['kcl_max']=float(np.max(abs(np.einsum('ij,rtj->rti',self.space.K,u))))
            rec['hidden_nullity']=int(self.space.U.shape[1]-self.rank)
            return (u if return_phasor else abs(u)-self.space.v0),rec
        except (ArithmeticError,np.linalg.LinAlgError,ValueError) as exc:
            rec.update(fallback=True,reason=str(exc))
            if return_phasor:
                return (self.space.v0+base[...,:self.space.n])*np.exp(1j*(self.space.a0+base[...,self.space.n:])),rec
            return base[...,:self.space.n],rec
