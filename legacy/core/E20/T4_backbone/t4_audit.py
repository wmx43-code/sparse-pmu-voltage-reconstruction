"""Code/schema/output integrity audit. Does not access blind data or choose models."""
from pathlib import Path
import sys,ast
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
import argparse

def capture():
 deps={}
 for m in list(sys.modules.values()):
  p=getattr(m,'__file__',None)
  if not p:continue
  pp=Path(p).resolve()
  if pp.suffix=='.py' and pp.is_relative_to(ROOT.parent) and not pp.is_relative_to(OUT):deps[str(pp)]=sha(pp)
 for n in (14,39,118):
  for prefix in ('static','events'):
   p=s1.R4/f'{prefix}_{n}.npz';deps[str(p)]=sha(p)
 save_json('T4_dependency_hashes.json',deps)
 log(f'captured {len(deps)} read-only dependency/input hashes')

def audit(final=False):
 parsed=[]
 for p in OUT.glob('t4*.py'):ast.parse(p.read_text(encoding='utf-8'));parsed.append(p.name)
 import scipy,andes
 rec=dict(parsed_scripts=parsed,dependency_hashes_unchanged=None,environment=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,andes=andes.__version__),prior_R=R.tolist(),coefficient_count=36)
 mp=OUT/'T4_dependency_hashes.json'
 if mp.exists():
  deps=json.loads(mp.read_text(encoding='utf-8'));bad=[p for p,h in deps.items() if sha(p)!=h]
  assert not bad,bad;rec['dependency_hashes_unchanged']=len(deps)
 if final:
  lock=json.loads((OUT/'T4_frozen_config.json').read_text(encoding='utf-8'))
  assert sha(OUT/'T4_frozen_config.json')==(OUT/'T4_frozen_config.sha256').read_text(encoding='utf-8').split()[0]
  for p,h in lock['prediction_commit'].items():assert sha(OUT/p)==h,p
  for n in (14,39,118):
   for f in range(4):
    fit=json.loads((OUT/f'fit_{n}_{f}.json').read_text(encoding='utf-8'));st,d=load_data(n)
    tr=set(map(int,d['source_bus'][fit['train_events']]));te=set(map(int,d['source_bus'][fit['heldout_events']]));assert not tr&te
   with np.load(OUT/f'linear_predictions_{n}.npz') as z:
    for k in z.files:assert z[k].shape==(48,4,128,n) and np.isfinite(z[k]).all(),(n,k)
  assert all(v['status']=='no_change' for v in lock['final'].values())
  rec['frozen_hash_verified']=True;rec['linear_predictions_complete']=True;rec['source_disjoint_all_folds']=True
 save_json('T4_artifact_acceptance.json' if final else 'T4_code_check.json',rec);log('audit PASS')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--capture',action='store_true');p.add_argument('--final',action='store_true');a=p.parse_args()
 if a.capture:capture()
 audit(a.final)
