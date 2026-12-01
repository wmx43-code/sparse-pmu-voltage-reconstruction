"""R9 Step 1: Generate WECC 243-Bus Offline Dev Set (24 Dev sources x 4 bands = 96 events),
calibrate 5D CalBG BB backbone & LSE lambda strictly via LOO-PMU (zero hidden truth!),
and pre-train & cryptographically freeze strong supervised external baselines
GRU-SHRED(WECC-Dev) and ESN-SHRED(WECC-Dev) BEFORE generating any R9 blind data.
"""
from __future__ import annotations
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.fft import dct

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

R9_ROOT = Path(__file__).resolve().parent
E21_ROOT = R9_ROOT.parent
sys.path.insert(0, str(R9_ROOT))
sys.path.insert(0, str(E21_ROOT))
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')

import r9_wecc240_common as rc
import e21_wave3d as w3d
from e21_shred_baseline import GRU_SHRED, ESN_SHRED

DEV_DIR = R9_ROOT / 'dev_data'
DEV_DIR.mkdir(parents=True, exist_ok=True)
DEV_EVENTS_NPZ = DEV_DIR / 'events_wecc240_dev.npz'
STATIC_NPZ = DEV_DIR / 'static_wecc240.npz'
FROZEN_CAL_JSON = R9_ROOT / 'r9_wecc240_dev_calibration.json'
FROZEN_SHRED_PKL = R9_ROOT / 'r9_shred_frozen_wecc240.pkl'

# Target dip bands matching R7/R8 exact severity definitions:
#   Mild:       0.004 - 0.025 pu
#   Moderate:   0.025 - 0.080 pu
#   Transition: 0.080 - 0.150 pu
#   Fault:      0.150 - 0.650 pu
BAND_TARGET = {
    'Mild':       (0.004, 0.025, [3.0, 1.5, 5.0, 0.8]),
    'Moderate':   (0.025, 0.080, [0.45, 0.25, 0.80, 0.15]),
    'Transition': (0.080, 0.150, [0.14, 0.08, 0.22, 0.05]),
    'Fault':      (0.150, 0.650, [0.015, 0.030, 0.006, 0.050]),
}


def sim_one_event(args):
    """Run one WECC 243-bus ANDES 1.10.1 Mixed-ZIP transient event targeting a severity band."""
    op, src, band, tc_dur = args
    lo, hi, xf_cands = BAND_TARGET[band]
    best = None
    best_dist = 1e9
    t_grid = np.arange(rc.PRE + rc.NT, dtype=float) * rc.DT

    for xf in xf_cands:
        rf = 0.2 * xf
        try:
            ss = rc.build_andes_wecc240(op=op, fault_bus=src, rf=rf, xf=xf, tf=0.96, tc=0.96 + tc_dur)
            if not ss.PFlow.converged:
                continue
            ss.TDS.config.tf = 3.52
            ss.TDS.config.tstep = rc.DT
            ss.TDS.run()
            if not ss.TDS.converged or ss.exit_code != 0:
                continue
            t_raw = ss.dae.ts.t
            if t_raw[-1] < 3.48:
                continue
            V_raw = ss.dae.ts.y[:, ss.Bus.v.a]
            A_raw = ss.dae.ts.y[:, ss.Bus.a.a]
            V = np.column_stack([np.interp(t_grid, t_raw, V_raw[:, j]) for j in range(V_raw.shape[1])])
            A = np.column_stack([np.interp(t_grid, t_raw, A_raw[:, j]) for j in range(A_raw.shape[1])])
            if not (np.isfinite(V).all() and np.isfinite(A).all()):
                continue
            pre_drift = float(np.abs(V[:rc.PRE] - V[0:1]).max())
            if pre_drift > 1e-3:
                continue
            dip = float((V[0:1] - V[rc.PRE:]).max())
            min_v = float(V[rc.PRE:].min())
            rec = dict(op=int(op), source_bus=int(src), band=band, xf=float(xf), rf=float(rf),
                       dip=dip, min_v=min_v, V=V.astype(np.float32), A=A.astype(np.float32))
            if lo <= dip <= hi:
                return rec
            mid = 0.5 * (lo + hi)
            dist = abs(dip - mid)
            if dist < best_dist:
                best_dist = dist
                best = rec
        except Exception:
            continue
    return best


def calibrate_dev_loo(st: dict, dev_ev: dict, inj: rc.RealLBNLNoiseInjector):
    """Calibrate 5D CalBG (psi_bg, ridge) & LSE lam strictly via Dev LOO-PMU (ZERO hidden truth!)."""
    si = st['pmu_idx']
    V_all, A_all = dev_ev['V'].astype(float), dev_ev['A'].astype(float)
    srcs = dev_ev['source_bus']
    bands = dev_ev['band']
    # Low-freq 12-mode DCT projector matching Eq. (2)
    Q12 = dct(np.eye(rc.NT), axis=0, norm='ortho')[:12, :]  # (12, 128)
    # Use a deterministic subset of 24 Dev events (12 Mild/Mod + 12 Trans/Fault) with real LBNL noise for LOO-PMU
    sub_idx = [i for i in range(len(srcs)) if i % 4 in (0, 1, 3)][:24]
    obs_cache = []
    for idx in sub_idx:
        rng = np.random.default_rng(77000 + idx)
        yv, ya = inj.observe_pre_subtracted(V_all[idx], A_all[idx], si, rng, mode='lbnl_scaled')
        obs_cache.append((idx, int(srcs[idx]), yv, ya))

    # 1. Calibrate CalBG (X_d, ridge) via 5-fold PMU holdout (LOO-block across 50 PMUs -> 10 PMUs held out per fold!)
    # Zero hidden bus ground truth ever touched!
    psi_cands = [
        ((0.20, 0.08, 0.04, 0.80, 1.50), 1.0),
        ((0.25, 0.08, 0.04, 0.80, 1.50), 2.0),
        ((0.25, 0.10, 0.05, 0.60, 2.00), 2.0),
        ((0.30, 0.10, 0.06, 1.00, 1.20), 3.0),
        ((0.25, 0.08, 0.04, 0.80, 1.50), 5.0),
    ]
    folds = [np.arange(f, len(si), 5) for f in range(5)]
    best_psi, best_ridge, best_loo = None, None, 1e9
    for psi, rdg in psi_cands:
        bb = rc.WeccCalBGBackbone(st, psi_bg=psi, ridge=rdg)
        errs = []
        for idx, src, yv, ya in obs_cache:
            for ho in folds:
                keep = np.array([j for j in range(len(si)) if j not in set(ho)], dtype=int)
                pred = bb.solve_one(0, src, si[keep], yv[:, keep], ya[:, keep])
                # Compare ONLY on held-out observed PMUs in 12-mode low-freq DCT band!
                diff = pred[:, si[ho]] - yv[:, ho]  # (128, 10)
                errs.append(float(np.mean((Q12 @ diff) ** 2)))
        sc = float(np.sqrt(np.mean(errs)))
        print(f'  [Dev LOO-PMU CalBG] psi={psi} ridge={rdg:.1f} -> LOO-lowfreq={sc:.5f}', flush=True)
        if sc < best_loo:
            best_loo = sc
            best_psi = psi
            best_ridge = rdg

    # 2. Calibrate LSE-Graph lam via same 5-fold PMU holdout on Fault/Transition Dev events (zero hidden truth!)
    Lb = w3d.normalized_graph_laplacian(st)
    best_lam_lse, best_lse_loo = 0.05, 1e9
    for lam in [0.005, 0.02, 0.05, 0.15, 0.40]:
        errs = []
        for idx, src, yv, ya in obs_cache:
            if bands[idx] not in ('Transition', 'Fault'):
                continue
            for ho in folds:
                keep = np.array([j for j in range(len(si)) if j not in set(ho)], dtype=int)
                pred = rc.solve_lse_graph(Lb, si[keep], yv[:, keep], lam=lam)
                errs.append(float(np.mean((pred[:, si[ho]] - yv[:, ho]) ** 2)))
        sc = float(np.sqrt(np.mean(errs)))
        print(f'  [Dev LOO-PMU LSE] lam={lam:.3f} -> LOO-fault={sc:.5f}', flush=True)
        if sc < best_lse_loo:
            best_lse_loo = sc
            best_lam_lse = lam

    return dict(psi_bg=list(best_psi), ridge=float(best_ridge), lam_lse=float(best_lam_lse),
                loo_calbg=best_loo, loo_lse=best_lse_loo)


def train_and_freeze_shred_wecc240(st: dict, dev_ev: dict, inj: rc.RealLBNLNoiseInjector):
    """Train strong supervised GRU-SHRED and ESN-SHRED on all 96 WECC-240 Dev events
    (giving SHRED full 243-bus hidden ground truth on the 24 Dev sources under real LBNL noise!).
    """
    si = st['pmu_idx']
    n = len(st['bus_ids'])
    hid = np.array([i for i in range(n) if i not in set(si)], dtype=int)
    V_all, A_all = dev_ev['V'].astype(float), dev_ev['A'].astype(float)
    n_ev = len(V_all)

    # 2 noisy real-LBNL replicas per Dev event -> 192 training sequences!
    X_list, Y_list, src_list = [], [], []
    for rep in range(2):
        for i in range(n_ev):
            rng = np.random.default_rng(91000 + rep * 1000 + i)
            yv, ya = inj.observe_pre_subtracted(V_all[i], A_all[i], si, rng, mode='lbnl_scaled')
            # Input features: normalized [yv / 0.01, ya / 0.003] (same as E21/R8 SHRED!)
            X_feat = np.concatenate([yv / rc.SIGMA_V, ya / rc.SIGMA_A], axis=1)  # (128, 2*k=100)
            dv_true = V_all[i, rc.PRE:rc.PRE + rc.NT, :] - V_all[i, 0:1, :]
            Y_hid = dv_true[:, hid]  # (128, 193)
            X_list.append(X_feat)
            Y_list.append(Y_hid)
            src_list.append(int(dev_ev['source_bus'][i]))

    X_arr = np.stack(X_list, axis=0)
    Y_arr = np.stack(Y_list, axis=0)
    srcs = np.array(src_list, dtype=int)
    # Source-isolated 80/20 train/val split across the 24 Dev sources (19 train / 5 val)
    uniq_s = sorted(set(srcs.tolist()))
    val_s = set(uniq_s[-5:])
    tr_mask = np.array([s not in val_s for s in srcs])
    va_mask = ~tr_mask

    t0 = time.time()
    gru = GRU_SHRED(d_in=X_arr.shape[2], d_out=Y_arr.shape[2], hidden=64, dec_dim=96, seed=20260901)
    gru.fit(X_arr[tr_mask], Y_arr[tr_mask], X_arr[va_mask], Y_arr[va_mask], epochs=120, lr=4e-3, batch_size=16, seed=20260901)
    t_gru = time.time() - t0
    va_pred_gru = gru.predict(X_arr[va_mask])
    va_rmse_gru = float(np.sqrt(np.mean((va_pred_gru - Y_arr[va_mask]) ** 2)))
    print(f'  Trained GRU-SHRED(WECC-Dev) in {t_gru:.1f}s | val hidden RMSE={va_rmse_gru:.5f}', flush=True)

    t1 = time.time()
    esn = ESN_SHRED(d_in=X_arr.shape[2], d_out=Y_arr.shape[2], res_dim=240, seed=20260902)
    esn.fit(X_arr[tr_mask], Y_arr[tr_mask], X_arr[va_mask], Y_arr[va_mask])
    t_esn = time.time() - t1
    va_pred_esn = esn.predict(X_arr[va_mask])
    va_rmse_esn = float(np.sqrt(np.mean((va_pred_esn - Y_arr[va_mask]) ** 2)))
    print(f'  Trained ESN-SHRED(WECC-Dev) in {t_esn:.1f}s | val hidden RMSE={va_rmse_esn:.5f}', flush=True)

    payload = dict(
        grid='WECC_243',
        k_pmu=int(len(si)),
        pmu_idx=si,
        hid_idx=hid,
        train_sources=sorted(set(srcs[tr_mask].tolist())),
        val_sources=sorted(val_s),
        gru_wecc_dev=gru,
        esn_wecc_dev=esn,
        val_rmse_gru=va_rmse_gru,
        val_rmse_esn=va_rmse_esn,
    )
    with open(FROZEN_SHRED_PKL, 'wb') as f:
        pickle.dump(payload, f)
    print(f'Saved frozen SHRED models: {FROZEN_SHRED_PKL} (SHA-256 {rc.sha256_file(FROZEN_SHRED_PKL)[:12]}...)', flush=True)
    return payload


def main():
    t_start = time.time()
    print('=== R9 Step 1: Extract static WECC 243-bus (ops 0, 1, 2) ===', flush=True)
    st = rc.extract_static_wecc240(ops=(0, 1, 2))
    dev_srcs, blind_srcs = rc.choose_disjoint_sources(st, n_dev=24, n_blind=24, seed=20261201)
    np.savez_compressed(
        STATIC_NPZ,
        **st,
        dev_sources=np.array(dev_srcs, dtype=int),
        blind_sources=np.array(blind_srcs, dtype=int),
    )
    print(f'Static saved | k_pmu={len(st["pmu_idx"])}/243 ({100*len(st["pmu_idx"])/243:.1f}%) | 24 Dev & 24 Disjoint Blind sources locked.', flush=True)

    if DEV_EVENTS_NPZ.exists():
        print('Loading existing Dev events:', DEV_EVENTS_NPZ, flush=True)
        dev_ev = dict(np.load(DEV_EVENTS_NPZ, allow_pickle=True))
    else:
        print('=== Generating 96 WECC 243-bus Dev events (24 sources x 4 bands, Mixed-ZIP, op=0) ===', flush=True)
        tasks = [(0, s, b, 0.20) for s in dev_srcs for b in rc.BANDS]
        recs = []
        with ProcessPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(sim_one_event, t): t for t in tasks}
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                if r is not None:
                    recs.append(r)
                if done % 16 == 0 or done == len(tasks):
                    print(f'  Dev sim progress: {done}/{len(tasks)} (ok={len(recs)}, elapsed={time.time()-t_start:.1f}s)', flush=True)
        # Sort deterministically by (source_bus, band_idx)
        b_ord = {b: i for i, b in enumerate(rc.BANDS)}
        recs.sort(key=lambda r: (r['source_bus'], b_ord[r['band']]))
        assert len(recs) == len(tasks), f'Only {len(recs)}/{len(tasks)} Dev events succeeded!'
        dev_ev = dict(
            op=np.array([r['op'] for r in recs], dtype=int),
            source_bus=np.array([r['source_bus'] for r in recs], dtype=int),
            band=np.array([r['band'] for r in recs]),
            xf=np.array([r['xf'] for r in recs], dtype=float),
            rf=np.array([r['rf'] for r in recs], dtype=float),
            dip=np.array([r['dip'] for r in recs], dtype=float),
            min_v=np.array([r['min_v'] for r in recs], dtype=float),
            V=np.stack([r['V'] for r in recs], axis=0),
            A=np.stack([r['A'] for r in recs], axis=0),
        )
        np.savez_compressed(DEV_EVENTS_NPZ, **dev_ev)
        for b in rc.BANDS:
            m = dev_ev['band'] == b
            print(f'  Dev {b:10s}: n={int(m.sum())}, dip=[{dev_ev["dip"][m].min():.3f}, {dev_ev["dip"][m].max():.3f}]', flush=True)

    inj = rc.RealLBNLNoiseInjector()
    print('\n=== Calibrating CalBG (BB) & LSE strictly via Dev LOO-PMU (zero hidden truth) ===', flush=True)
    cal = calibrate_dev_loo(st, dev_ev, inj)
    cal['dev_sources'] = dev_srcs
    cal['blind_sources'] = blind_srcs
    cal['pmu_idx'] = st['pmu_idx'].tolist()
    cal['pmu_bus'] = st['pmu_bus'].tolist()
    cal['dev_events_sha256'] = rc.sha256_file(DEV_EVENTS_NPZ)
    cal['static_sha256'] = rc.sha256_file(STATIC_NPZ)

    print('\n=== Training & freezing GRU-SHRED & ESN-SHRED on WECC-240 Dev Set ===', flush=True)
    shred_pkg = train_and_freeze_shred_wecc240(st, dev_ev, inj)
    cal['shred_frozen_sha256'] = rc.sha256_file(FROZEN_SHRED_PKL)
    cal['val_rmse_gru'] = shred_pkg['val_rmse_gru']
    cal['val_rmse_esn'] = shred_pkg['val_rmse_esn']
    FROZEN_CAL_JSON.write_text(json.dumps(cal, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'\nR9 Step 1 COMPLETE in {time.time()-t_start:.1f}s! Calibration saved to {FROZEN_CAL_JSON}', flush=True)


if __name__ == '__main__':
    main()
