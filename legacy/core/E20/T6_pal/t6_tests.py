from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t6_pal import *
from scipy.fft import dct,idct

def run():
 rng=np.random.default_rng(20601130);rows=[];max_direct=0.;max_gauge=0.
 for n in (14,39,118):
  st,d=load('R4',n);si=np.array([list(st['bus_ids']).index(int(b)) for b in st['pmu']])
  for op in (0,1):
   sp=PortSpace(st,op,int(d['source_bus'][0]));pm=PAL(sp,si)
   c=rng.normal(scale=.5,size=(4,NT,sp.U.shape[1]));x=c@sp.U.T;u=sp.to_u(x)
   base=np.concatenate([abs(u)-sp.v0,np.angle(u*np.exp(-1j*sp.a0))],axis=-1)
   yv=base[...,:n][...,si]+rng.normal(0,.001,size=(4,NT,len(si)))
   ya=base[...,n:][...,si]+rng.normal(0,.0003,size=(4,NT,len(si)))
   pred,rec=pm.predict(base,yv,ya,(0,0));assert np.array_equal(pred,base[...,:n])
   pp=pm.prepare(base,yv,ya);cfg=(.1,12);coeff=pm.coefficients(pp,cfg)
   cb,yres=pp;y=dct(sp.observed_x(yv,ya,si),axis=1,norm='ortho')
   for mode in (0,1,13,127):
    lam=cfg[0]*(1+(mode/cfg[1])**4)*(1+NT/PRE if mode==0 else 1)
    direct=np.linalg.solve(pm.A.T@pm.A+lam*np.eye(pm.A.shape[1]),(y[:,mode]@pm.A+lam*cb[:,mode]).T).T
    err=float(np.max(abs(direct-coeff[:,mode])));max_direct=max(max_direct,err);assert err<1e-10
   out,rec=pm.predict(base,yv,ya,cfg,return_phasor=True);assert not rec['fallback'];assert rec['kcl_max']<1e-9
   # Common reference-angle covariance, with identical radial/tangential inputs.
   ss={k:v.copy() for k,v in st.items()};ss['theta0']+=.731
   sp2=PortSpace(ss,op,int(d['source_bus'][0]));pm2=PAL(sp2,si)
   out2,r2=pm2.predict(base,yv,ya,cfg,return_phasor=True)
   ge=float(np.max(abs(out2-out*np.exp(.731j))));max_gauge=max(max_gauge,ge);assert ge<1e-10
   rows.append(dict(grid=n,op=op,**sp.audit,rank=pm.rank,kcl=rec['kcl_max'],gauge_error=ge))
 # Generic defect stability identity for arbitrary full-rank sensing subspaces.
 max_identity=0.
 for trial in range(1000):
  m,k=10,6;A=rng.normal(size=(m,k));c=rng.normal(size=k);b=rng.normal(size=k);e=rng.normal(size=m)*.01;lam=10**rng.uniform(-3,2)
  H=A.T@A+lam*np.eye(k);hat=np.linalg.solve(H,A.T@(A@c+e)+lam*b)
  rhs=np.linalg.solve(H,A.T@e+lam*(b-c));err=float(np.max(abs(hat-c-rhs)));max_identity=max(max_identity,err);assert err<1e-10
  gain=np.linalg.norm(np.linalg.solve(H,A.T),2);assert gain<=1/(2*np.sqrt(lam))*(1+1e-12)
 save('tests.json',dict(public_cases=rows,synthetic_trials=1000,max_svd_direct_error=max_direct,max_gauge_error=max_gauge,max_identity_error=max_identity,passed=True))
 log('PAL algebraic tests passed')
if __name__=='__main__':run()
