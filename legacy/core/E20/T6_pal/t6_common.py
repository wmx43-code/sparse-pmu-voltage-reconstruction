"""T6 isolated adapter: read old code/folds, write ONLY this new directory."""
from pathlib import Path
import os, sys, json, hashlib, tempfile, time
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
OUT = Path(__file__).resolve().parent
BASE = OUT.parent/'T4_backbone'
EXT = BASE/'D_deep_ext'
EXP = OUT.parent.parent
ROOTS = {'R4': EXP/'E14_dev'/'R4_dev',
         'D_mis': EXP/'E15'/'D_mis_dev'}
# Deep authorization is a separately recorded, immutable Lead decision.
if (OUT/'D_deep_authorization.json').exists():
    ROOTS['D_deep'] = OUT.parent/'D_deep_dev'

def guard(event, args):
    if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = Path(os.fsdecode(args[0])).resolve()
    if p == Path(os.devnull).resolve():
        return
    mode, flags = args[1] or '', args[2] or 0
    writing = any(x in str(mode) for x in 'wax+') or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
    if writing and not p.is_relative_to(OUT):
        raise PermissionError('T6 write outside new directory: '+str(p))
    if p.suffix.lower() in ('.npz', '.csv', '.json') and any(x in str(p) for x in ('R6_results', 'R7_', 'D_blind', 'D_strat', 'events_ibr')):
        raise PermissionError('T6 forbidden evaluation data: '+str(p))
    if p.name.startswith('events_') and p.suffix == '.npz' and p.parent not in [r.resolve() for r in ROOTS.values()]:
        raise PermissionError('T6 event outside whitelist: '+str(p))
sys.addaudithook(guard)
tempfile.tempdir = str(OUT)
sys.path.insert(0, str(BASE))
import t4_common as common
common.OUT = OUT
tempfile.tempdir = str(OUT)
import t4_linear as linear
import numpy as np
from scipy.linalg import null_space
s1 = common.s1
PRE, NT = 48, 128
Q = common.Q

def sha(path):
    path = Path(path).resolve()
    prev = common._DATA_ROOT
    if path.name.startswith('events_') and path.parent in [r.resolve() for r in ROOTS.values()]:
        common._DATA_ROOT = path.parent
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    finally:
        common._DATA_ROOT = prev

def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(name, value, exclusive=False):
    p = OUT/name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x' if exclusive else 'w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, default=common.jdefault, allow_nan=False)
    return p

def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)

def load(cohort, n, hidden=False):
    root = ROOTS[cohort]
    prev = common._DATA_ROOT
    common._DATA_ROOT = root.resolve()
    try:
        with np.load(root/f'static_{n}.npz', allow_pickle=False) as z:
            st = {k:z[k] for k in z.files}
        with np.load(root/f'events_{n}.npz', allow_pickle=False) as z:
            d = {k:z[k] for k in ('op','source_bus')}
            si = np.array([list(st['bus_ids']).index(int(b)) for b in st['pmu']])
            for k in ('V','theta'):
                if hidden:
                    d[k] = z[k][:,:PRE+NT]
                else:
                    # Compressed whole block is decompressed by NumPy, but only core
                    # columns leave this loader. No hidden arrays enter model code.
                    v = z[k][:,:PRE+NT,si]
                    d[k] = np.full((len(d['op']),PRE+NT,n), np.nan)
                    d[k][:,:,si] = v
        return st,d
    finally:
        common._DATA_ROOT = prev

def folds(n,d):
    prior = {int(k):v for k,v in readj(BASE/f'fit_{n}_0.json')['source_fold'].items()}
    fresh = sorted(set(map(int,d['source_bus']))-set(prior))
    prior.update({s:j%4 for j,s in enumerate(fresh)})
    return np.array([prior[int(s)] for s in d['source_bus']]), prior

def observations(st,d,n,cohort):
    old = common.NOISE_SEED
    common.NOISE_SEED = [20261130,20404] if cohort == 'R4' else [20261202,204041,1 if cohort == 'D_mis' else 2]
    try:
        return common.obs(st,d,n)
    finally:
        common.NOISE_SEED = old

def hybrid(cohort,n,fold,op,cal=False):
    prefix = 'calbg' if cal else 'hybrid'
    path = BASE/f'{prefix}_{n}_{fold}_{op}.npz' if cohort == 'R4' else EXT/f'{cohort}_{prefix}_{n}_{fold}_{op}.npz'
    with np.load(path, allow_pickle=False) as z:
        h = {k:z[k] for k in z.files}
    h['zero_time_constants'] = int(np.sum(h['mass']==0))
    return h

def loss(pred,truth):
    e = pred-truth
    return np.array([np.mean(np.sum((e@Q.T)**2,axis=-1)/NT),np.mean(e*e),np.mean(e[:,:16]**2)])

def snapshot():
    path = OUT/'old_files_before.json'
    if path.exists():
        return readj(path)
    paths = [p for p in BASE.rglob('*') if p.is_file()]
    paths += [p for p in (OUT.parent/'T5_ibr').rglob('*') if p.is_file()]
    dep = readj(BASE/'T4_dependency_hashes.json')
    paths += [Path(p) for p in dep['files']] if 'files' in dep else []
    for root in ROOTS.values():
        paths += [root/f'{k}_{n}.npz' for k in ('events','static') for n in (14,39,118)]
    rec = {str(p.resolve()):sha(p) for p in sorted(set(paths))}
    save(path.name,rec,exclusive=True)
    return rec

def assert_old_unchanged():
    rec = readj(OUT/'old_files_before.json')
    bad = [p for p,h in rec.items() if sha(p)!=h]
    if bad:
        raise AssertionError('old files changed: '+repr(bad))
    return len(rec)

if __name__ == '__main__':
    snapshot()
    for cohort in ROOTS:
        for n in (14,39,118):
            st,d = load(cohort,n)
            print(cohort,n,'static',[(k,str(v.shape)) for k,v in st.items()],flush=True)
            print('module',s1.md.__file__,'pmus',st['pmu'],'gen',st['gen_bus'],flush=True)
    save('start.json',dict(protocol_sha=sha(OUT/'T6_protocol.json'),old_file_count=len(readj(OUT/'old_files_before.json'))),exclusive=True)
