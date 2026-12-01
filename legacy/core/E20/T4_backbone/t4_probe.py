"""Read-only dependency and authorized R4 schema probe."""
from pathlib import Path
import sys, os, json
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
sys.path.insert(0,str(ROOT/'E18'))
import stage1_r4_preregister as s1
import unified_hybrid_water_exp as uh
import numpy as np
print('constants',s1.PRE,s1.NT,s1.old.SIGMA_V,s1.old.SIGMA_A)
print('R',np.diag(s1.wd.R))
print('modules',[(m,getattr(getattr(s1,m,None),'__file__',None)) for m in ('old','wd','dp','md')])
for n in (14,39,118):
 st=s1.read_npz(s1.R4/f'static_{n}.npz'); d=s1.read_npz(s1.R4/f'events_{n}.npz')
 print(n,'static',[(k,str(v.shape)) for k,v in st.items()])
 print(n,'events',[(k,str(v.shape)) for k,v in d.items()])
 print(n,'sources',np.unique(d['source_bus']).tolist(),'ops',np.unique(d['op']).tolist())
 print(n,'ybusline_diff',np.max(abs(st['Ybus']-st['Ybus_line'])), 'Ysym',np.max(abs(st['Ybus']-st['Ybus'].T)))
