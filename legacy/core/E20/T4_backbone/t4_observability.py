"""Per-inner-LOO whitened C02 observability/noise diagnostic independent of event targets.
Every source/op/fold/core-station design is retained, including source-heldout designs.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from t4_linear import *
from t4_linear_run import load_hyb
import argparse

def run(n):
 st,d=load_data(n);ff,mp=folds(d);si,holds,_=obs(st,d,n);rows=[]
 grids={o:s1.operating_grid(st,o)[0] for o in (0,1)}
 for fold in range(4):
  for op in (0,1):
   h=load_hyb(n,fold,op);solver=s1.dp.trapezoid_solver(h,.005)
   for src in np.unique(d['source_bus']):
    ib=list(st['bus_ids']).index(src);X=build_basis(h,solver,grids[op],ib,n)
    for hh in holds:
     keep=np.delete(si,hh);m=LinearEstimator(X,keep,'C02',36)
     rec=m.diagnostics(np.setdiff1d(np.arange(n),keep));rec.update(grid=n,fold=fold,op=op,source=int(src),hold_bus=int(st['bus_ids'][si[hh]]),source_is_outer=mp[int(src)]==fold,coefficient_scales=COEF_SCALE.tolist(),singular_values=m.s.tolist(),noise_gain_target='all buses not in fitting core set, voltage only')
     rows.append(rec)
 save_json(f'T4_C02_observable_folds_{n}.json',rows);log(f'C02 observable design audit {n}: {len(rows)} rows')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--grid',type=int,required=True,choices=[14,39,118]);a=p.parse_args();run(a.grid)
