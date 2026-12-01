"""R8 v3.1 Step 1 (Pre-Data): Verify R8 v3.1 freeze lock & pre-train/freeze SHRED dev models
STRICTLY BEFORE generating or reading any R8 confirmation blind data.

Standalone (zero t6_common import so events_ibr39_dev.npz is readable cleanly under E21's own
strict blind-data audit hook blocking R6/R7/D_blind/D_strat/events_ibr39_r6_blind).
Runs all 4 grids (IEEE 14, 39, 118, IBR30) in parallel across 4 CPU workers!
"""
from __future__ import annotations
import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

R8_RUN_DIR = Path(__file__).resolve().parent
E21_ROOT = R8_RUN_DIR.parent
if str(E21_ROOT) not in sys.path:
    sys.path.insert(0, str(E21_ROOT))
R8_V3_DIR = E21_ROOT / 'r8_prereg_v3'
R8_V31_DIR = E21_ROOT / 'r8_prereg_v3.1'
REVIEW_ROOT = E21_ROOT.parent
EXP_ROOT = REVIEW_ROOT / 'legacy/core'
DEV_ROOTS = {
    'R4': (EXP_ROOT / 'E14_dev' / 'R4_dev').resolve(),
    'D_mis': (EXP_ROOT / 'E15' / 'D_mis_dev').resolve(),
    'D_deep': (EXP_ROOT / 'E20' / 'D_deep_dev').resolve(),
}
IBR_DEV_FILE = (EXP_ROOT / 'E18' / 'R6' / 'events_ibr39_dev.npz').resolve()

PRE, NT = 48, 128


def _install_guard():
    forbidden = ('R6_results', 'R7_', 'D_blind', 'D_strat', 'events_ibr39_r6_blind', 'events_r6', 'events_r7')
    def _hook(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if any(tok in str(p) for tok in forbidden):
            raise PermissionError(f'[R8-STEP1-GUARD] Refused blind file: {p}')
    sys.addaudithook(_hook)


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def log(msg: str):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def verify_r8_v31_lock():
    lock_p = R8_V31_DIR / 'r8_v3.1_method_lock.json'
    sha_p = R8_V31_DIR / 'r8_v3.1_method_lock.sha256'
    exp = sha_p.read_text(encoding='utf-8').strip().split()[0]
    act = sha256_lf(lock_p)
    assert act == exp, f'R8 v3.1 lock SHA mismatch: {act} != {exp}'
    lock = json.loads(lock_p.read_text(encoding='utf-8'))
    for fname, info in lock['frozen_code_hashes'].items():
        fp = (R8_V3_DIR / fname) if fname.startswith('r8_') else (E21_ROOT / fname)
        assert sha256_lf(fp) == info['sha256_lf'], f'Frozen code modified: {fname}'
    log(f'[VERIFIED] R8 v3.1 freeze lock intact ({act[:16]}...) + all 7 frozen code files verified!')
    return act


def _load_dev_cohort(cohort: str, n: int):
    import numpy as np
    root = DEV_ROOTS[cohort]
    with np.load(root / f'static_{n}.npz', allow_pickle=False) as z:
        st = {k: z[k] for k in z.files}
    with np.load(root / f'events_{n}.npz', allow_pickle=False) as z:
        V = z['V'][:, :PRE + NT]
        A = np.unwrap(z['theta'][:, :PRE + NT], axis=1)
        srcs = np.array(z['source_bus'], dtype=int)
    ids = [int(b) for b in st['bus_ids']]
    si = np.array([ids.index(int(b)) for b in st['pmu']], dtype=int)
    ne = len(srcs)
    seed = [20261130, 20404] if cohort == 'R4' else [20261202, 204041, 1 if cohort == 'D_mis' else 2]
    truth = np.empty((ne, NT, n), dtype=float)
    yv = np.empty((ne, 4, NT, len(si)), dtype=float)
    ya = np.empty((ne, 4, NT, len(si)), dtype=float)
    for i in range(ne):
        rng = np.random.default_rng(seed + [n, i])
        z_n = rng.standard_normal((4, PRE + NT, 2 * n))
        z_n = z_n[:, PRE:] - z_n[:, :PRE].mean(1, keepdims=True)
        tv = V[i, PRE:] - V[i, :PRE].mean(0)
        ta = A[i, PRE:] - A[i, :PRE].mean(0)
        truth[i] = tv
        yv[i] = tv[None, :, si] + z_n[:, :, si] * 0.01
        ya[i] = ta[None, :, si] + z_n[:, :, n + si] * 0.003
    return dict(si=si, sources=srcs, truth=truth, yv=yv, ya=ya)


def _pack(yv, ya):
    import numpy as np
    e, r, t, k = yv.shape
    return np.concatenate([yv / 0.01, ya / 0.003], axis=-1).reshape(e * r, t, 2 * k)


def _train_sync_grid(n: int):
    import numpy as np
    _install_guard()
    if str(E21_ROOT) not in sys.path:
        sys.path.insert(0, str(E21_ROOT))
    from e21_shred_baseline import GRU_SHRED, ESN_SHRED

    t0 = time.perf_counter()
    r4 = _load_dev_cohort('R4', n)
    dmis = _load_dev_cohort('D_mis', n)
    ddeep = _load_dev_cohort('D_deep', n)
    k = len(r4['si'])
    h_dim = 40 if n < 118 else 48
    d_dim = 56 if n < 118 else 72
    res_dim = 240 if n < 118 else 320

    r4_srcs = sorted(set(r4['sources'].tolist()))
    val_r4 = set(r4_srcs[::5])
    tr_r4 = np.array([int(s) not in val_r4 for s in r4['sources']])
    va_r4 = ~tr_r4
    U_tr_r4 = _pack(r4['yv'][tr_r4], r4['ya'][tr_r4])
    Y_tr_r4 = np.repeat(r4['truth'][tr_r4], 4, axis=0)
    U_va_r4 = _pack(r4['yv'][va_r4], r4['ya'][va_r4])
    Y_va_r4 = np.repeat(r4['truth'][va_r4], 4, axis=0)

    gru_r4 = GRU_SHRED(2 * k, n, hidden=h_dim, dec_dim=d_dim, seed=20261221 + n)
    info_r4 = gru_r4.fit(U_tr_r4, Y_tr_r4, U_va_r4, Y_va_r4, epochs=140, lr=6e-3,
                         weight_decay=3e-4, batch_size=64, seed=20261221 + n)

    dd_srcs = sorted(set(ddeep['sources'].tolist()))
    val_dd = set(dd_srcs[::5])
    tr_dd = np.array([int(s) not in val_dd for s in ddeep['sources']])
    va_dd = ~tr_dd

    U_tr_deep = np.concatenate([
        _pack(r4['yv'][tr_r4], r4['ya'][tr_r4]),
        _pack(dmis['yv'], dmis['ya']),
        _pack(ddeep['yv'][tr_dd], ddeep['ya'][tr_dd]),
    ], axis=0)
    Y_tr_deep = np.concatenate([
        np.repeat(r4['truth'][tr_r4], 4, axis=0),
        np.repeat(dmis['truth'], 4, axis=0),
        np.repeat(ddeep['truth'][tr_dd], 4, axis=0),
    ], axis=0)
    U_va_deep = np.concatenate([
        _pack(r4['yv'][va_r4], r4['ya'][va_r4]),
        _pack(ddeep['yv'][va_dd], ddeep['ya'][va_dd]),
    ], axis=0)
    Y_va_deep = np.concatenate([
        np.repeat(r4['truth'][va_r4], 4, axis=0),
        np.repeat(ddeep['truth'][va_dd], 4, axis=0),
    ], axis=0)

    gru_deep = GRU_SHRED(2 * k, n, hidden=h_dim, dec_dim=d_dim, seed=20261222 + n)
    info_deep = gru_deep.fit(U_tr_deep, Y_tr_deep, U_va_deep, Y_va_deep, epochs=150, lr=6e-3,
                             weight_decay=3e-4, batch_size=64, seed=20261222 + n)
    esn_deep = ESN_SHRED(2 * k, n, res_dim=res_dim, seed=20261222 + n)
    info_esn = esn_deep.fit(U_tr_deep, Y_tr_deep, U_va_deep, Y_va_deep)

    log(f"  IEEE-{n:3d} frozen in {time.perf_counter()-t0:.1f}s | "
        f"GRU(R4) val={info_r4['best_val_rmse']:.5f} | "
        f"GRU(Dev-Deep) val={info_deep['best_val_rmse']:.5f} | "
        f"ESN(Dev-Deep) val={info_esn['val_rmse']:.5f}")
    return n, dict(gru_r4=gru_r4, gru_deep=gru_deep, esn_deep=esn_deep,
                   info_r4=info_r4, info_deep=info_deep, info_esn=info_esn)


def _train_ibr30(_dummy: int):
    import numpy as np
    _install_guard()
    if str(E21_ROOT) not in sys.path:
        sys.path.insert(0, str(E21_ROOT))
    from e21_shred_baseline import GRU_SHRED, ESN_SHRED

    t0 = time.perf_counter()
    with np.load(DEV_ROOTS['R4'] / 'static_39.npz', allow_pickle=False) as z:
        ids39 = [int(b) for b in z['bus_ids']]
        si39 = np.array([ids39.index(int(b)) for b in z['pmu']], dtype=int)
    with np.load(IBR_DEV_FILE, allow_pickle=False) as z:
        V = z['V'][:, :PRE + NT]
        A = np.unwrap(z['theta'][:, :PRE + NT], axis=1)
        srcs = np.array(z['source_bus'], dtype=int)
    ne = len(srcs)
    truth_v = np.empty((ne, NT, 39), dtype=float)
    yv = np.empty((ne, 4, NT, len(si39)), dtype=float)
    ya = np.empty((ne, 4, NT, len(si39)), dtype=float)
    for i in range(ne):
        tv = V[i, PRE:] - V[i, :PRE].mean(0)
        ta = A[i, PRE:] - A[i, :PRE].mean(0)
        truth_v[i] = tv
        rng = np.random.default_rng([20261203, 39, i])
        z_n = rng.standard_normal((4, PRE + NT, 2 * len(si39)))
        z_n = z_n[:, PRE:] - z_n[:, :PRE].mean(1, keepdims=True)
        yv[i] = tv[None, :, si39] + z_n[:, :, :len(si39)] * 0.01
        ya[i] = ta[None, :, si39] + z_n[:, :, len(si39):] * 0.003

    uniq_ibr = sorted(set(srcs.tolist()))
    val_ibr = {uniq_ibr[-1]}
    tr_i = np.array([int(s) not in val_ibr for s in srcs])
    va_i = ~tr_i
    U_tr_i = _pack(yv[tr_i], ya[tr_i])
    Y_tr_i = np.repeat(truth_v[tr_i], 4, axis=0)
    U_va_i = _pack(yv[va_i], ya[va_i])
    Y_va_i = np.repeat(truth_v[va_i], 4, axis=0)

    gru_ibr = GRU_SHRED(2 * len(si39), 39, hidden=40, dec_dim=56, seed=20261223)
    info_gi = gru_ibr.fit(U_tr_i, Y_tr_i, U_va_i, Y_va_i, epochs=160, lr=6e-3,
                          weight_decay=3e-4, batch_size=32, seed=20261223)
    esn_ibr = ESN_SHRED(2 * len(si39), 39, res_dim=240, seed=20261223)
    info_ei = esn_ibr.fit(U_tr_i, Y_tr_i, U_va_i, Y_va_i)
    log(f"  IBR30 frozen in {time.perf_counter()-t0:.1f}s | "
        f"GRU(IBR-Dev) val={info_gi['best_val_rmse']:.5f} | ESN(IBR-Dev) val={info_ei['val_rmse']:.5f}")
    return dict(gru_ibr=gru_ibr, esn_ibr=esn_ibr, info_gru=info_gi, info_esn=info_ei)


def main():
    t_all = time.perf_counter()
    _install_guard()
    lock_sha = verify_r8_v31_lock()
    log('=== Launching 4-way Parallel Dev SHRED Pre-Training (14 / 39 / 118 / IBR30) ===')

    with ProcessPoolExecutor(max_workers=4) as ex:
        f_sync = [ex.submit(_train_sync_grid, n) for n in (14, 39, 118)]
        f_ibr = ex.submit(_train_ibr30, 0)
        sync_dict = {}
        for f in f_sync:
            n, res = f.result()
            sync_dict[n] = res
        ibr_res = f_ibr.result()

    frozen_models = dict(r8_v31_lock_sha=lock_sha, sync=sync_dict, ibr30=ibr_res)
    out_pkl = R8_RUN_DIR / 'r8_shred_frozen_models.pkl'
    with out_pkl.open('wb') as f:
        pickle.dump(frozen_models, f, protocol=pickle.HIGHEST_PROTOCOL)
    sha = hashlib.sha256(out_pkl.read_bytes()).hexdigest()
    (R8_RUN_DIR / 'r8_shred_frozen_models.sha256').write_text(f'{sha}  r8_shred_frozen_models.pkl\n', encoding='utf-8')
    log(f'[FROZEN] Saved {out_pkl.name} | SHA-256={sha} | total={time.perf_counter()-t_all:.1f}s')


if __name__ == '__main__':
    main()
