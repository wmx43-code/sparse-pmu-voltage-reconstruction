"""E21 isolated adapter: strictly read-only on dev cohorts (R4, D_mis, D_deep);
writes ONLY inside E21_强非线性端口与三维时空图波模型. Zero blind-set access.
"""
from pathlib import Path
import os
import sys
import json
import time
import tempfile

sys.dont_write_bytecode = True
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

E21_ROOT = Path(__file__).resolve().parent
REVIEW_ROOT = E21_ROOT.parent
EXP_ROOT = REVIEW_ROOT / '论文2_相角权重实验'
E20_ROOT = EXP_ROOT / 'E20_数学模型发散猜想'
T4_DIR = E20_ROOT / 'T4_开发集实现'
T6_DIR = E20_ROOT / 'T6_激进新工具'
T15_DIR = E20_ROOT / 'grok_calc' / 't15_PMU数量扫描'

DEV_ROOTS = {
    'R4': (EXP_ROOT / 'E14_正则偏差诊断' / '第四轮统一验证').resolve(),
    'D_mis': (EXP_ROOT / 'E15_DAE基线与参数失配验证' / '第五轮参数失配验证').resolve(),
    'D_deep': (E20_ROOT / 'D_deep_开发集').resolve(),
}

IBR_DEV_FILE = (EXP_ROOT / 'E18_一区大修与R6盲测' / 'R6_一次性盲测' / 'events_ibr39_dev.npz').resolve()

FORBIDDEN_TOKENS = (
    'R6_盲测结果', 'R7_', 'D_blind', 'D_strat', 'events_ibr39_r6_blind',
    'r6_lock', 'r7_lock', 'events_r6', 'events_r7',
)

(E21_ROOT / '_mpl').mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(E21_ROOT / '_mpl'))
# Pre-import scipy.stats BEFORE t6_common installs its audit hook so scipy's
# one-time tempfile probe finishes cleanly before any guard hook is active.
import scipy.stats  # noqa: E402, F401


def _e21_audit_hook(event, args):
    if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    p = Path(os.fsdecode(args[0])).resolve()
    if p == Path(os.devnull).resolve():
        return
    mode = args[1] if len(args) > 1 and args[1] is not None else ''
    flags = args[2] if len(args) > 2 and args[2] is not None else 0
    writing = any(c in str(mode) for c in 'wax+') or bool(
        flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
    )
    if writing and not p.is_relative_to(E21_ROOT):
        raise PermissionError(f'[E21 GUARD] Refused write outside E21 directory: {p}')
    p_str = str(p)
    if p.suffix.lower() in ('.npz', '.csv', '.json') and any(tok in p_str for tok in FORBIDDEN_TOKENS):
        raise PermissionError(f'[E21 GUARD] Refused read of forbidden blind/test data: {p}')
    if p.name.startswith('events_') and p.suffix.lower() == '.npz':
        if p.parent not in DEV_ROOTS.values() and p != IBR_DEV_FILE:
            raise PermissionError(f'[E21 GUARD] Refused events file outside dev whitelist: {p}')


# Import existing read-only helpers first, redirect OUT & tempfile.tempdir to E21_ROOT,
# and THEN install E21's strict write+blind-data audit hook so tempfile.mkstemp() during
# scipy/sklearn import never hits a cross-hook PermissionError retry loop.
sys.path.insert(0, str(T6_DIR))
import t6_common  # noqa: E402
import t4_common  # noqa: E402
import t4_linear as linear  # noqa: E402
from t6_pal import PortSpace, PAL  # noqa: E402

t6_common.OUT = E21_ROOT
t4_common.OUT = E21_ROOT
t6_common.common.OUT = E21_ROOT
t6_common.ROOTS['D_deep'] = DEV_ROOTS['D_deep']
tempfile.tempdir = str(E21_ROOT)

sys.addaudithook(_e21_audit_hook)

import numpy as np  # noqa: E402

PRE = t6_common.PRE  # 48
NT = t6_common.NT    # 128
Q_LOW12 = t6_common.Q  # (12, 128)
BANDS = ('Mild', 'Moderate', 'Transition', 'Fault')


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def noise_seed(cohort: str):
    if cohort == 'R4':
        return [20261130, 20404]
    return [20261202, 204041, 1 if cohort == 'D_mis' else 2]


def band_of(depth: float) -> str:
    if depth < 0.02:
        return 'Mild'
    if depth < 0.08:
        return 'Moderate'
    if depth < 0.15:
        return 'Transition'
    return 'Fault'


def low12_rows(err: np.ndarray) -> np.ndarray:
    """err (..., T) -> per-row mean squared low-12 DCT projection."""
    return np.sum((err @ Q_LOW12.T) ** 2, axis=-1) / NT


def pal_configs(n: int):
    out = []
    for fold in range(4):
        rec = json.loads((T6_DIR / f'R4_v2_fold_{n}_{fold}.json').read_text(encoding='utf-8'))
        lam, knee = rec['choice']['selected']
        out.append((float(lam), int(knee)))
    return out


def load_dev_full(cohort: str, n: int):
    """Load full dev cohort including Pg/Qg port recordings (dev-only)."""
    root = DEV_ROOTS[cohort]
    prev = t4_common._DATA_ROOT
    t4_common._DATA_ROOT = root
    try:
        with np.load(root / f'static_{n}.npz', allow_pickle=False) as z:
            st = {k: z[k] for k in z.files}
        with np.load(root / f'events_{n}.npz', allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        return st, d
    finally:
        t4_common._DATA_ROOT = prev


def prepare_t15_cohort(cohort: str, n: int, build_cal: bool = True):
    """Exact parity data preparation matching T15 full-bus noise stream."""
    st, d_full = load_dev_full(cohort, n)
    d = {
        'op': d_full['op'],
        'source_bus': d_full['source_bus'],
        'V': d_full['V'][:, :PRE + NT],
        'theta': d_full['theta'][:, :PRE + NT],
    }
    ff, _ = t6_common.folds(n, d)
    ids = [int(b) for b in st['bus_ids']]
    nbus = len(ids)
    ne = len(d['op'])
    seed = noise_seed(cohort)
    yv = np.empty((ne, 4, NT, nbus))
    ya = np.empty((ne, 4, NT, nbus))
    truth = np.empty((ne, NT, nbus))
    truth_a = np.empty((ne, NT, nbus))
    for i in range(ne):
        rng = np.random.default_rng(seed + [n, i])
        z = rng.standard_normal((4, PRE + NT, 2 * nbus))
        z = z[:, PRE:] - z[:, :PRE].mean(1, keepdims=True)
        v = d['V'][i]
        a = np.unwrap(d['theta'][i], axis=0)
        truth[i] = v[PRE:PRE + NT] - v[:PRE].mean(0)
        truth_a[i] = a[PRE:PRE + NT] - a[:PRE].mean(0)
        yv[i] = truth[i] + z[:, :, :nbus] * 0.01
        ya[i] = truth_a[i] + z[:, :, nbus:] * 0.003
    depth = np.maximum(-truth, 0.0).max(axis=(1, 2))
    bands = [band_of(float(x)) for x in depth]
    core = np.array([ids.index(int(b)) for b in st['pmu']], dtype=int)
    configs = pal_configs(n)
    grids = {op: t6_common.s1.operating_grid(st, op)[0] for op in (0, 1)}
    groups = {}
    for i in range(ne):
        key = (int(ff[i]), int(d['op'][i]), int(d['source_bus'][i]))
        groups.setdefault(key, []).append(i)
    built = []
    for (fold, op, src), idx in groups.items():
        ib = ids.index(src)
        h = t6_common.hybrid(cohort, n, fold, op, cal=False)
        sol = t6_common.s1.dp.trapezoid_solver(h, 0.005)
        xbb = t4_common.build_basis(h, sol, grids[op], ib, nbus)
        xcal = None
        if build_cal:
            hb = t6_common.hybrid(cohort, n, fold, op, cal=True)
            sb = t6_common.s1.dp.trapezoid_solver(hb, 0.005)
            xcal = t4_common.build_basis(hb, sb, grids[op], ib, nbus)
        space = PortSpace(st, op, src)
        built.append(dict(
            fold=fold, op=op, src=src, idx=np.array(idx, dtype=int),
            X=xbb, Xcal=xcal, space=space, cfg=configs[fold],
        ))
    log(f'Prepared {cohort}/IEEE-{n}: events={ne}, groups={len(built)}, '
        f'bands={ {b: bands.count(b) for b in BANDS} }')
    return dict(
        st=st, n=n, cohort=cohort, ids=ids, nbus=nbus, core=core,
        yv=yv, ya=ya, truth=truth, truth_a=truth_a, depth=depth, bands=bands,
        sources=np.array(d['source_bus'], dtype=int), groups=built,
        gens=np.array(st['gen_bus'], dtype=int),
    )


def save_json(name: str, obj) -> Path:
    p = E21_ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    return p
