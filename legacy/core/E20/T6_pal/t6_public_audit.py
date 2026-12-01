from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t6_common import *
rows=[]
for cohort in ROOTS:
 for n in (14,39,118):
  st,d=load(cohort,n)
  for op in (0,1):
   oi=list(st['op_ids']).index(op);v=st['V0'][oi];u=v*np.exp(1j*st['theta0'][oi])
   ys=(st['Pload0'][oi]-1j*st['Qload0'][oi])/v**2
   yd=np.zeros(n,dtype=complex)
   for b,r,x in zip(st['load_bus'],st['dynamic_load_Req'][oi],st['dynamic_load_Xeq'][oi]):yd[list(st['bus_ids']).index(b)]+=r-1j*x
   interior=np.array([i for i,b in enumerate(st['bus_ids']) if b not in st['gen_bus']])
   row=dict(cohort=cohort,grid=n,op=op,pzip=st['p_load_zip'],qzip=st['q_load_zip'],equiv_admittance_error=float(np.max(abs(ys-yd))),public_kcl_max=float(np.max(abs((st['Ybus']+np.diag(ys))@u)[interior])))
   rows.append(row);print(row,flush=True)
save('public_network_audit.json',rows)
