"""C02 directional regularization and C01 convex graph-time residual (all new code)."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from scipy.linalg import eigh

C02_GRID=(8,12,18,24,32,36)
C01_GRID=[(0,0,0)]+[(g,t,e) for g in (4,8) for t in (6,12) for e in (2,4,6)]
COEF_SCALE=np.r_[np.ones(32),np.full(4,.003)]

def lambda_for_df(eig,target):
 e=np.maximum(np.asarray(eig),0); tol=np.finfo(float).eps*max(1.,e.max())*len(e)
 active=e>tol; rank=int(active.sum())
 if target>=rank: return 0.,active.astype(float)
 if target<=0: return np.inf,np.zeros_like(e)
 lo=0.;hi=max(float(e.max()),1.)
 while np.sum(e/(e+hi))>target: hi*=2
 for _ in range(70):
  mid=(lo+hi)/2
  if np.sum(e/(e+mid))>target:lo=mid
  else:hi=mid
 lam=(lo+hi)/2
 return lam,e/(e+lam)

def graph_laplacian(st):
 w=np.abs(st['Ybus_line'].imag).copy(); np.fill_diagonal(w,0)
 w=(w+w.T)/2
 return np.diag(w.sum(1))-w

def residual_basis(st,kg,kt):
 n=len(st['bus_ids']); ev,U=eigh(graph_laplacian(st)); pos=np.flatnonzero(ev>max(ev[-1]*1e-10,1e-12))[:kg]
 if len(pos)<kg:raise ValueError('not enough nonconstant graph modes')
 Ug=U[:,pos]; Qt=s1.build_lowfreq_basis(NT,kt).T
 B=np.zeros((NT,2*n,kg*kt));B[:,:n]=np.einsum('tg,nh->tnhg',Qt,Ug).reshape(NT,n,-1)
 ge=ev[pos]/np.mean(ev[pos]);te=4*np.sin(np.pi*np.arange(kt)/(2*NT))**2
 te=te/max(te.mean(),1e-12)
 penalty=(ge[:,None]+te[None,:]+1e-8).ravel()
 return B,penalty

class LinearEstimator:
 def __init__(self,X,si,mode='BB-PMU',edf=None,B=None,penalty=None):
  self.mode=mode;self.nb=X.shape[1]//2;self.si=np.asarray(si);ns=len(si);self.nc=2*ns
  self.bc=np.r_[self.si,self.nb+self.si];self.sd=np.repeat([.01,.003],ns)
  self.X=X; self.Z=X if B is None else np.concatenate([X,B],axis=2)
  self.whitened=mode in ('BB-GLS','C02')
  A=self.Z[:,self.bc]/self.sd[None,:,None]
  if self.whitened:A=whiten(A)
  self.A=A.reshape(-1,A.shape[-1]);G=self.A.T@self.A;self.G=G
  self.lam=None;self.resid_edf=0.
  if mode=='C02':
   U,s,Vh=np.linalg.svd(self.A*COEF_SCALE,full_matrices=False)
   tol=np.finfo(float).eps*max(self.A.shape)*s[0];self.rank=int(np.sum(s>tol))
   V=Vh.T; prior=COEF_SCALE[:,None]*R*COEF_SCALE[None,:]
   w=np.diag(V.T@prior@V);w=np.maximum(w,1e-15)
   eig=s*s/w
   # Rank test is on design singular values, not regularization weights.
   if edf>=36:q=(s>tol).astype(float);self.lam=0.
   else:self.lam,q=lambda_for_df(eig,edf);q[s<=tol]=0
   T=COEF_SCALE[:,None]*V
   factors=np.divide(q,s*s,out=np.zeros_like(q),where=s>tol)
   self.Hinv=(T*factors)@T.T
   self.edf=float(q.sum());self.s=s
   cov=(T*np.divide(q,s,out=np.zeros_like(q),where=s>tol))
   self.covnoise=cov@cov.T
  elif B is None:
   self.Hinv=cho_solve(cho_factor(G+R),np.eye(36));self.edf=float(np.trace(self.Hinv@G))
  else:
   na=36; C=G[:na,:na]+R;Ci=cho_solve(cho_factor(C),np.eye(na))
   AB=G[:na,na:]; S=G[na:,na:]-AB.T@Ci@AB
   invp=1/np.sqrt(penalty);Sn=invp[:,None]*S*invp[None,:]
   ev,EV=eigh((Sn+Sn.T)/2);self.lam,q=lambda_for_df(ev,edf)
   # Added effective df uses the residual leverage, with base shrinkage in Schur.
   H=G.copy();H[:na,:na]+=R
   H[na:,na:]+=np.diag(penalty*self.lam)
   self.Hinv=cho_solve(cho_factor(H),np.eye(len(H)))
   self.edf=float(np.trace(self.Hinv@G));self.resid_edf=float(q.sum())
  if mode!='C02':
   noiseG=G.copy()
   if not self.whitened:
    sums=self.A.reshape(NT,self.nc,-1).sum(0)
    noiseG+=sums.T@sums/PRE
   self.covnoise=self.Hinv@noiseG@self.Hinv
  if mode!='C02':
   self.s=np.linalg.svd(self.A[:,:36]*COEF_SCALE,compute_uv=False)
   tol=np.finfo(float).eps*max(self.A.shape)*self.s[0];self.rank=int(np.sum(self.s>tol))
 def coefficients(self,yv,ya):
  y=np.concatenate([yv/.01,ya/.003],axis=2)
  if self.whitened:y=np.moveaxis(whiten(np.moveaxis(y,1,0)),0,1)
  return y.reshape(len(y),-1)@self.A@self.Hinv.T
 def predict(self,yv,ya,targets=None):
  coef=self.coefficients(yv,ya)
  Z=self.Z if targets is None else self.Z[:,targets]
  return np.einsum('rc,tnc->rtn',coef,Z)
 def diagnostics(self,targets):
  Z=self.Z[:,targets].reshape(-1,self.Z.shape[-1]);noise=float(np.sqrt(max(0,np.einsum('ij,ji->',Z.T@Z,self.covnoise)/len(Z))))
  # Worst L2 RMS output amplification per unit whitened observation L2 norm.
  ce,cu=eigh((self.covnoise+self.covnoise.T)/2);F=Z@(cu*np.sqrt(np.maximum(ce,0)))
  gain=float(np.linalg.norm(F,2)/np.sqrt(len(Z)))
  return dict(rank=self.rank,smin=float(self.s[-1]),smax=float(self.s[0]),condition=float(self.s[0]/max(self.s[-1],1e-300)),edf=self.edf,residual_edf=self.resid_edf,noise_rms=noise,noise_gain_l2_rms=gain,lambda_value=self.lam)

def c01(X,si,st,kg,kt,edf,lambda_override=None):
 # This direct branch guarantees byte-for-byte fallback, including graph constants.
 if edf==0 or lambda_override==np.inf:return LinearEstimator(X,si)
 B,pen=residual_basis(st,kg,kt)
 return LinearEstimator(X,si,mode='C01',edf=edf,B=B,penalty=pen)

def graph_operator(st,si):
 n=len(st['bus_ids']);E=np.zeros((n,n));E[si,si]=1
 return np.linalg.solve(E+.05*graph_laplacian(st)+1e-6*np.eye(n),E)[:,si]
