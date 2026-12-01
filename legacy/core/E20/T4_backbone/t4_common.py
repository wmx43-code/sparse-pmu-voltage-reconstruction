"""T4 shared paths, permitted input isolation, observation protocol and linear bases."""
from pathlib import Path
import sys, os, json, hashlib, time
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
import tempfile
tempfile.tempdir=str(OUT)  # Dependency capability probes also stay in the new directory.
_DATA_ROOT=(ROOT/'E14_dev'/'R4_dev').resolve()

def _audit(event,args):
 if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
 p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2] or 0
 if str(p).lower()==str(Path(os.devnull).resolve()).lower():return
 writing=any(c in str(mode) for c in 'wax+') or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
 if writing and not p.is_relative_to(OUT):raise PermissionError('T4 write outside new output directory: '+str(p))
 if p.suffix.lower() in ('.npz','.csv','.json') and any(tag in str(p) for tag in ('R6_results','R7_','D_blind','D_strat')):
  raise PermissionError('T4 forbidden test-data access: '+str(p))
 if p.suffix.lower()=='.npz' and p.name.startswith('events_') and not (p.is_relative_to(_DATA_ROOT) or p.is_relative_to(OUT)):
  raise PermissionError('T4 event file outside development whitelist: '+str(p))
sys.addaudithook(_audit)
sys.path.insert(0,str(ROOT/'E18'))
import stage1_r4_preregister as s1
import unified_hybrid_water_exp as uh
import blackbox_port_id as bb
# Missing optional openpyxl is handled by the already-audited local OOXML reader;
# patch exists only in this process, no installed package/source file is changed.
sys.path.insert(0,str(OUT.parent/'T5_ibr'))
from t5_xlsx_reader import read_tables
import andes.io.xlsx

def _xlsx_read(system,infile):
 for name,rows in read_tables(infile).items():
  for row in rows: system.add(name,row)
 return system
andes.io.xlsx.read=_xlsx_read
import numpy as np
from scipy.linalg import cho_factor, cho_solve
PRE,NT=48,128
NOISE_SEED=[20261130,20404]
R=s1.wd.R.copy()
Q=s1.build_lowfreq_basis(NT,12)

def jdefault(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 raise TypeError(type(x).__name__)

def save_json(name,obj):
 p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=jdefault,allow_nan=False),encoding='utf-8')
 return p

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_data(n,selection=True):
 st=s1.read_npz(s1.R4/f'static_{n}.npz')
 with np.load(s1.R4/f'events_{n}.npz',allow_pickle=False) as z:
  # Only metadata, authorized historical terminals and core PMU channels enter selection.
  d={k:z[k] for k in ('op','source_bus','event_id','level','kind','t')}
  if selection:
   ids=list(st['bus_ids']); allowed=sorted(set(ids.index(int(b)) for b in np.r_[st['pmu'],st['gen_bus']]))
   for k in ('V','theta'):
    a=z[k][:,:,allowed]; v=np.full((len(d['op']),PRE+NT,n),np.nan); v[:,:,allowed]=a; d[k]=v
   for k in ('Pg','Qg'): d[k]=z[k]
  else:
   d['V']=z['V']; d['theta']=z['theta']
 return st,d

def subset(d,idx):
 return {k:(v[idx] if k!='t' and getattr(v,'ndim',0)>0 and len(v)==len(d['op']) else v) for k,v in d.items()}

def folds(d):
 src=sorted(map(int,np.unique(d['source_bus'])))
 mp={b:i%4 for i,b in enumerate(src)}
 return np.array([mp[int(b)] for b in d['source_bus']]),mp

def obs(st,d,n):
 ids=list(st['bus_ids']); si=np.array([ids.index(b) for b in st['pmu']]); ns=len(si)
 hold=list(range(ns)) if ns<=10 else np.rint(np.linspace(0,ns-1,10)).astype(int).tolist()
 out=[]
 for i in range(len(d['op'])):
  rng=np.random.default_rng(NOISE_SEED+[n,i]); z=rng.standard_normal((4,PRE+NT,2*ns))
  z=z[:,PRE:]-z[:,:PRE].mean(1,keepdims=True)
  v=d['V'][i][:,si]; a=np.unwrap(d['theta'][i][:,si],axis=0)
  yv=(v[PRE:]-v[:PRE].mean(0))[None]+z[:,:,:ns]*.01
  ya=(a[PRE:]-a[:PRE].mean(0))[None]+z[:,:,ns:]*.003
  out.append((int(d['op'][i]),int(d['source_bus'][i]),yv,ya,np.einsum('mt,rth->rmh',Q,yv)))
 return si,hold,out

def whiten(x):
 # Time is first axis, applies to any trailing channel/coefficient axes.
 return x+(np.sqrt(PRE/(PRE+NT))-1)*x.mean(axis=0,keepdims=True)

def build_basis(hyb,solver,grid,ib,nb):
 k=s1.dp.triangle_kernel(hyb,nt=NT+2,dt=.02,substeps=4,width_steps=8,columns=[ib,nb+ib],solver=solver)
 scale=.04/abs(grid.z[ib,ib]*grid.v0[ib]); X=np.zeros((NT,2*nb,36))
 for part in range(2):
  for j,delay in enumerate(range(0,NT,8)):
   X[delay:,:,part*16+j]=k[:NT-delay,:,part]*scale
 X[:,nb:,32:]=s1.wd.PHASE[:,None,:]
 return X

def make_hyb(st,desc,op,ports,bg,buses):
 s,fd=desc[op]
 hyb=bb.build_blackbox_hybrid_descriptor(s,fd,st,op,buses,ports[op],bg)
 audit=s1.audit_index1_jacobian(hyb)
 ok,solver=bb.verify_closed_loop_stability(hyb,st,0)
 if not audit['nonsingular'] or not ok: raise ArithmeticError('hybrid index1/stability gate')
 return hyb,solver,audit

def log(msg): print(time.strftime('%H:%M:%S')+' '+str(msg),flush=True)
