"""Synthetic linear tests and physical-public C04 tangent/sensitivity tests, no hidden truth."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from t4_linear import *
from t4_ac import *
from t4_linear_run import load_hyb
import argparse

def synthetic():
 rng=np.random.default_rng(2026113020);n=14
 W=rng.uniform(.1,1,(n,n));W=(W+W.T)/2;np.fill_diagonal(W,0)
 st={'bus_ids':np.arange(n),'Ybus_line':1j*W}
 X=rng.normal(size=(NT,2*n,36))*.003;si=np.array([0,3,7,11])
 yv=rng.normal(size=(4,NT,len(si)))*.01;ya=rng.normal(size=(4,NT,len(si)))*.003
 b=LinearEstimator(X,si);p=b.predict(yv,ya)
 checks={}
 checks['c01_zero_bitwise']=bool(np.array_equal(p,c01(X,si,st,4,6,0).predict(yv,ya)))
 checks['c01_infinity_bitwise']=bool(np.array_equal(p,c01(X,si,st,8,12,6,np.inf).predict(yv,ya)))
 for e in C02_GRID:
  m=LinearEstimator(X,si,'C02',e);checks[f'c02_edf_{e}']=abs(m.edf-e)<1e-7
 for cfg in C01_GRID[1:]:
  m=c01(X,si,st,*cfg);checks['c01_edf_'+str(cfg)]=abs(m.resid_edf-cfg[2])<1e-7
 T=np.eye(NT)+np.ones((NT,NT))/PRE;W=np.eye(NT)+(np.sqrt(PRE/(PRE+NT))-1)*np.ones((NT,NT))/NT
 checks['whitening_identity']=np.max(abs(W@T@W-np.eye(NT)))<1e-12
 # Fixed-coefficient Eq.(8) Monte Carlo: full vector bias, not per-direction bias squares.
 shrink=LinearEstimator(X,si,'C02',18);cstar=rng.normal(size=36)
 L=rng.normal(size=(7,36));mapping=shrink.Hinv@shrink.G
 bias=L@(mapping-np.eye(36))@cstar;outcov=L@shrink.covnoise@L.T
 expected=float(bias@bias+np.trace(outcov))
 ce,cu=np.linalg.eigh(shrink.covnoise);draw=rng.normal(size=(20000,36))@(cu*np.sqrt(np.maximum(ce,0))).T
 squared=np.sum((bias[None]+draw@L.T)**2,axis=1)
 checks['directional_risk_monte_carlo']=abs(float(squared.mean())-expected)<6*float(squared.std()/np.sqrt(len(squared)))
 # Actual quiet-mean covariance propagation for the original iid-weighted estimator.
 Ac=b.A.reshape(NT,2*len(si),36)
 analytic=b.Hinv@(b.G+Ac.sum(0).T@Ac.sum(0)/PRE)@b.Hinv
 checks['actual_colored_noise_covariance']=np.max(abs(analytic-b.covnoise))<1e-10
 # Solvers linear in input, baseline equals an independently assembled normal equation.
 pred=(np.concatenate([yv/.01,ya/.003],axis=2).reshape(4,-1)@b.A)@np.linalg.inv(b.G+R)
 checks['baseline_normal_equation']=np.max(abs(pred-b.coefficients(yv,ya)))<1e-9
 import t4_common as common
 for label,pth,mode,flag in [('old_file_write',ROOT/'DO_NOT_CREATE_T4.txt','w',os.O_WRONLY),('forbidden_test_read',ROOT/'R7_DO_NOT_READ'/'events_14.npz','r',0)]:
  try:common._audit('open',(str(pth),mode,flag));checks[label+'_blocked']=False
  except PermissionError:checks[label+'_blocked']=True
 assert all(checks.values()),checks
 save_json('tests_synthetic.json',checks);log('synthetic linear tests PASS')

def public(n,fold=0):
 st,d=load_data(n);h=load_hyb(n,fold,0);grid=s1.operating_grid(st,0)[0];src=int(d['source_bus'][0]);ib=list(st['bus_ids']).index(src)
 scale=.04/abs(grid.z[ib,ib]*grid.v0[ib]);s=s1.dp.trapezoid_solver(h,.005);X=build_basis(h,s,grid,ib,n)
 rng=np.random.default_rng(6620+n);c=rng.normal(size=36)*.1;c[32:]*=.01
 lin=ACReplay(h,st,0,src,scale,nonlinear=False);out,D,au=lin.simulate(c)
 err=float(np.max(abs(out-np.einsum('tnc,c->tn',X,c))));derr=float(np.max(abs(D-X)))
 ac=ACReplay(h,st,0,src,scale)
 nong=np.array([j for j,b in enumerate(st['bus_ids']) if int(b) not in set(map(int,st['gen_bus']))]);nr=np.r_[nong,n+nong]
 network_delta=h['J'][np.ix_(ac.rows[nr],ac.cols)]-ac.D0[nr]
 # Local load derivatives are retained linear device terms, not part of Ybus.
 for row,b in enumerate(np.r_[nong,nong]):network_delta[row,[b,n+b]]=0
 network_sign_error=float(np.max(abs(network_delta)))
 z=np.zeros(36);o0,D0,_=ac.simulate(z)
 gauge=float(np.max(abs(o0)));tangent=float(np.max(abs(D0-X)))
 start=time.perf_counter();out,D,au=ac.simulate(c);elapsed=time.perf_counter()-start
 v=rng.normal(size=36);v[32:]*=.01;eps=1e-5
 plus,_,_=ac.simulate(c+eps*v,False);minus,_,_=ac.simulate(c-eps*v,False)
 fd=(plus-minus)/(2*eps);an=np.einsum('tnc,c->tn',D,v)
 rel=float(np.linalg.norm(fd-an)/max(np.linalg.norm(fd),1e-20))
 # A constant common coordinate shift changes phase only; physical AC powers unchanged.
 S,_=ac.power_jac(ac.V0,ac.a0);S2,_=ac.power_jac(ac.V0,ac.a0+.731)
 rec=dict(grid=n,network_power_jacobian_sign_error=network_sign_error,linear_replay_max_error=err,linear_jacobian_max_error=derr,zero_output_max=gauge,tangent_max_error=tangent,nonlinear_sensitivity_relative_error=rel,common_phase_power_error=float(np.max(abs(S-S2))),trajectory_seconds=elapsed,solver_audit=au)
 assert network_sign_error<1e-5 and err<1e-6 and derr<1e-6 and tangent<1e-6 and rel<1e-4,rec
 save_json(f'tests_ac_{n}.json',rec);log(f'public AC tests {n} PASS; trajectory seconds {elapsed:.3f}')

def solver_smoke():
 st,d=load_data(14);h=load_hyb(14,0,0);grid=s1.operating_grid(st,0)[0];src=int(d['source_bus'][0]);ib=list(st['bus_ids']).index(src)
 scale=.04/abs(grid.z[ib,ib]*grid.v0[ib]);X=build_basis(h,s1.dp.trapezoid_solver(h,.005),grid,ib,14)
 ac=ACReplay(h,st,0,src,scale);c=np.zeros(36);c[2:6]=.15;c[18:22]=-.08
 truth,_,_=ac.simulate(c);si=np.array([list(st['bus_ids']).index(b) for b in st['pmu']]);yv=truth[None,:,si];ya=truth[None,:,14+si]
 m=LinearEstimator(X,si);initial=m.coefficients(yv,ya)[0]
 pred,rec=fit_ac(ac,X,si,yv[0],ya[0],initial,max_steps=2)
 class Fails:
  n=14
  def simulate(self,*args,**kwargs):raise ArithmeticError('forced-unit-failure')
 fallback,fr=fit_ac(Fails(),X,si,yv[0],ya[0],initial)
 checks=dict(synthetic_GN_no_failure=not rec['fallback'],objective_monotonic=bool(np.all(np.diff(rec['objectives'])<=0)),forced_failure_counted=fr['fallback'],forced_fallback_bitwise=bool(np.array_equal(fallback,np.einsum('tnc,c->tn',X,initial))),record=rec)
 assert all(v for k,v in checks.items() if k!='record'),checks
 save_json('tests_ac_optimizer.json',checks);log('AC optimizer and failure-fallback tests PASS')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--grid',type=int);p.add_argument('--solver-smoke',action='store_true');a=p.parse_args()
 if a.solver_smoke:solver_smoke()
 elif a.grid:public(a.grid)
 else:synthetic()
