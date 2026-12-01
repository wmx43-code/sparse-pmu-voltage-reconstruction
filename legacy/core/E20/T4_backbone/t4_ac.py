"""C04 exact AC power-balance remainder + unchanged linear device descriptor.
No nonlinear device claim. Input shunt is voltage-dependent; common phase is nuisance.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from scipy.sparse import csc_matrix,diags
from scipy.sparse.linalg import splu

class ACReplay:
 def __init__(self,hyb,st,op,source,scale,substeps=4,nonlinear=True):
  self.hyb=hyb;self.st=st;self.n=len(st['bus_ids']);self.nx=len(hyb['mass'])
  self.ib=list(st['bus_ids']).index(source);self.h=.02/substeps;self.substeps=substeps;self.nonlinear=nonlinear
  self.cv=hyb['C'][:self.n];self.ca=hyb['C'][self.n:2*self.n]
  # C outputs are exact coordinate selectors; same descriptor coordinate indexes are equation rows.
  self.iv=np.argmax(self.cv,axis=1);self.ia=np.argmax(self.ca,axis=1)
  assert np.array_equal(self.cv[:,self.iv],np.eye(self.n))
  assert np.array_equal(self.ca[:,self.ia],np.eye(self.n))
  self.rows=np.r_[self.ia,self.iv];self.cols=np.r_[self.iv,self.ia]
  self.J=hyb['J'];self.Js=csc_matrix(self.J);self.M=diags(hyb['mass'],format='csc')
  self.Jfac=splu(self.M-self.h/2*self.Js)
  oi=list(st['op_ids']).index(op);self.V0=st['V0'][oi];self.a0=st['theta0'][oi];self.Y=st['Ybus']
  self.S0,self.D0=self.power_jac(self.V0,self.a0)
  self.scale=scale;self.baseU=hyb['U'][:,[self.ib,self.n+self.ib]]
  self.alg=hyb['mass']==0
 def power_jac(self,V,a):
  v=V*np.exp(1j*a);phase=np.exp(1j*a);I=self.Y@v
  S=v*I.conj()
  dV=np.diag(phase*I.conj())+v[:,None]*self.Y.conj()*phase.conj()[None,:]
  da=1j*np.diag(v*I.conj())-1j*v[:,None]*self.Y.conj()*v.conj()[None,:]
  D=np.block([[dV.real,da.real],[dV.imag,da.imag]])
  return np.r_[S.real,S.imag],D
 def input_basis(self,t):
  tri=np.maximum(0.,1-abs(t-np.arange(16)*8-8)/8)*self.scale
  B=np.zeros((2,32));B[0,:16]=tri;B[1,16:]=tri
  return B
 def evaluate(self,x,B,c):
  u=B@c
  F=self.J@x+self.baseU@u;J=self.J.copy();Uc=self.baseU@B
  if self.nonlinear:
   dv=x[self.iv];da=x[self.ia];V=self.V0+dv
   if not np.isfinite(V).all() or V.min()<.5 or V.max()>1.5:raise ArithmeticError('voltage-trust-region')
   S,D=self.power_jac(V,self.a0+da)
   rem=S-self.S0-self.D0@np.r_[dv,da]
   drem=D-self.D0
   # Original forcing is [g V0^2, -b V0^2]; exact shunt uses current |V|^2.
   v2=V[self.ib]**2;delta=v2-self.V0[self.ib]**2
   rem[self.ib]+=u[0]*delta;rem[self.n+self.ib]-=u[1]*delta
   drem[self.ib,self.ib]+=2*V[self.ib]*u[0]
   drem[self.n+self.ib,self.ib]-=2*V[self.ib]*u[1]
   F[self.rows]+=rem
   J[np.ix_(self.rows,self.cols)]+=drem
   Uc[self.ia[self.ib]]+=delta*B[0]
   Uc[self.iv[self.ib]]-=delta*B[1]
  return F,csc_matrix(J),Uc
 def simulate(self,c,with_jac=True):
  x=np.zeros(self.nx);Dx=np.zeros((self.nx,32));out=np.zeros((NT,2*self.n));Dout=np.zeros((NT,2*self.n,36))
  max_res=0.;max_newton=0;conditions=[];smins=[]
  B0=self.input_basis(0);F0,J0,U0=self.evaluate(x,B0,c[:32])
  for t in range(NT):
   if t in (0,NT//2,NT-1):
    gy=J0.toarray()[np.ix_(self.alg,self.alg)]
    gy=gy/np.maximum(np.linalg.norm(gy,axis=1,keepdims=True),1e-15)
    gy=gy/np.maximum(np.linalg.norm(gy,axis=0,keepdims=True),1e-15)
    sv=np.linalg.svd(gy,compute_uv=False);conditions.append(float(sv[0]/max(sv[-1],1e-300)));smins.append(float(sv[-1]))
   out[t]=self.hyb['C']@x
   if with_jac:Dout[t,:,:32]=self.hyb['C']@Dx
   if t==NT-1:break
   for sub in range(self.substeps):
    B1=self.input_basis(t+(sub+1)/self.substeps)
    # Linear-pencil predictor is cheap and uses only unchanged descriptor matrices.
    xn=x+self.Jfac.solve(self.h*F0)
    for it in range(12):
     F1,J1,U1=self.evaluate(xn,B1,c[:32])
     res=self.hyb['mass']*(xn-x)-self.h/2*(F0+F1)
     scaled=res.copy();scaled[self.alg]/=(self.h/2)
     max_newton=max(max_newton,it+1)
     fac=splu(self.M-self.h/2*J1)
     if np.max(abs(scaled))<2e-8:break
     dx=fac.solve(-res);alpha=1.
     # Trust-box backtracking avoids evaluating off-manifold voltages.
     while alpha>=1/64:
      vt=self.V0+(xn+alpha*dx)[self.iv]
      if vt.min()>.5 and vt.max()<1.5:break
      alpha/=2
     if alpha<1/64:raise ArithmeticError('Newton-voltage-box')
     xn+=alpha*dx
    else:raise ArithmeticError('algebraic-Newton-limit')
    max_res=max(max_res,float(np.max(abs(scaled))))
    if with_jac:
     rhs=self.hyb['mass'][:,None]*Dx+self.h/2*(J0@Dx+U0+U1)
     Dx=fac.solve(rhs)
    x=xn;F0,J0,U0=F1,J1,U1
  out[:,self.n:]+=s1.wd.PHASE@c[32:,None]
  if with_jac:Dout[:,self.n:,32:]=s1.wd.PHASE[:,None,:]
  return out,Dout,dict(algebraic_discrete_residual=max_res,max_newton=max_newton,scaled_gy_condition_samples=conditions,scaled_gy_smin=min(smins))

def fit_ac(replay,X,si,yv,ya,basecoef,max_steps=5):
 n=replay.n;bc=np.r_[si,n+np.asarray(si)];sd=np.repeat([.01,.003],len(si));c=basecoef.copy()
 initial=np.einsum('tnc,c->tn',X,c)
 y=np.concatenate([yv/.01,ya/.003],axis=1).reshape(-1)
 def obj(out,c):return float(np.sum((out[:,bc]/sd-y.reshape(NT,-1))**2)+c@R@c)
 rec=dict(fallback=False,reason='',gn_steps=0,accepted_steps=0,objectives=[])
 try:
  out,D,audit=replay.simulate(c);value=obj(out,c);rec['objectives'].append(value);rec['iteration_audits']=[dict(audit)]
  for step in range(max_steps):
   A=(D[:,bc]/sd[None,:,None]).reshape(-1,36);r=y-(out[:,bc]/sd).reshape(-1)
   stepc=cho_solve(cho_factor(A.T@A+R),A.T@r-R@c)
   rec['gn_steps']=step+1
   if np.linalg.norm(stepc)<1e-7*(1+np.linalg.norm(c)):break
   accepted=False
   for alpha in (1.,.5,.25,.125,.0625):
    cc=c+alpha*stepc
    try:oo,DD,aa=replay.simulate(cc,with_jac=True);vv=obj(oo,cc)
    except (ArithmeticError,RuntimeError,ValueError):continue
    if vv<value-1e-8:
     old=value;c=cc;out=oo;D=DD;value=vv;audit=aa;accepted=True
     rec['accepted_steps']+=1;rec['objectives'].append(value);rec['iteration_audits'].append(dict(audit))
     break
   if not accepted:
    # A vanishing predicted improvement is convergence, otherwise a solver failure.
    if float(stepc@(A.T@A+R)@stepc)<1e-6*(1+value):break
    raise ArithmeticError('GN-line-search')
   if abs(old-value)<1e-7*(1+old):break
  rec.update(audit)
  # Accepted line-search trajectories already carry their exact sensitivities.
  # Local noise sensitivity, not a nonlinear unbiased-risk guarantee.
  A=(D[:,bc]/sd[None,:,None]).reshape(-1,36);H=cho_solve(cho_factor(A.T@A+R),np.eye(36))
  sums=A.reshape(NT,2*len(si),36).sum(0);cov=H@(A.T@A+sums.T@sums/PRE)@H
  Z=D[:,:n].reshape(-1,36);rec['local_edf']=float(np.trace(H@(A.T@A)))
  rec['local_noise_rms']=float(np.sqrt(max(0,np.einsum('ij,ji->',Z.T@Z,cov)/len(Z))))
  rec['coefficient_norm']=float(np.linalg.norm(c));return out,rec
 except (ArithmeticError,RuntimeError,ValueError,np.linalg.LinAlgError) as e:
  rec.update(fallback=True,reason=str(e));return initial,rec
