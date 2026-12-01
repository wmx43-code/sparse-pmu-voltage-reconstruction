"""R9 Step 4: One-Shot Frozen Blind Evaluation on 96 Unseen WECC 243-Bus Mixed-ZIP Events
under Real Physical DOE LBNL Field PMU Noise (plus pre-specified secondary arms:
Full-STGW soft-KCL IRLS, unscaled native LBNL noise, and synthetic Gaussian parity control).

Verifies all frozen code & asset SHA-256 hashes + r9_data_lock.json prior to execution,
writes immutable per-event prediction lock r9_pred_lock.json, and computes the exact
source-cluster paired sign-flip Holm-Bonferroni (m=4, alpha=0.05) verdict.
"""
from __future__ import annotations
import json
import os
import pickle
import sys
import time
from pathlib import Path
import numpy as np

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

R9_ROOT = Path(__file__).resolve().parent
E21_ROOT = R9_ROOT.parent
sys.path.insert(0, str(R9_ROOT))
sys.path.insert(0, str(E21_ROOT))
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')

import r9_wecc240_common as rc
import e21_wave3d as w3d

FREEZE_DIR = R9_ROOT / 'prereg'
LOCK_JSON = FREEZE_DIR / 'r9_method_lock.json'
BLIND_DIR = R9_ROOT / 'blind_data'
BLIND_NPZ = BLIND_DIR / 'events_r9_wecc240_blind.npz'
DATA_LOCK = BLIND_DIR / 'r9_data_lock.json'
STATIC_NPZ = R9_ROOT / 'dev_data' / 'static_wecc240.npz'
SHRED_PKL = R9_ROOT / 'r9_shred_frozen_wecc240.pkl'
PRED_LOCK = R9_ROOT / 'r9_pred_lock.json'
VERDICT_JSON = R9_ROOT / 'r9_final_verdict.json'


def paired_sign_flip_p(diffs: np.ndarray, n_mc: int = 200000, seed: int = 20260999) -> float:
    """One-sided paired sign-flip test H0: mean(diffs) >= 0 vs H1: mean(diffs) < 0."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    obs = float(np.mean(diffs))
    if n <= 16:
        # Exact enumeration
        idx = np.arange(1 << n, dtype=np.uint32)[:, None]
        signs = np.where((idx >> np.arange(n, dtype=np.uint32)) & 1, 1.0, -1.0)
        means = (signs @ diffs) / n
        return float(np.sum(means <= obs + 1e-15) / (1 << n))
    rng = np.random.default_rng(seed)
    # Vectorized chunks of 20000 draws
    le_cnt = 0
    chunk = 20000
    for start in range(0, n_mc, chunk):
        m = min(chunk, n_mc - start)
        signs = rng.choice([-1.0, 1.0], size=(m, n))
        means = (signs @ diffs) / n
        le_cnt += int(np.sum(means <= obs + 1e-15))
    return float((le_cnt + 1) / (n_mc + 1))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def boot_ci_geom(diffs: np.ndarray, n_boot: int = 10000, seed: int = 20260988) -> tuple[float, float, float]:
    diffs = np.asarray(diffs, dtype=float)
    pt = float((np.exp(np.mean(diffs)) - 1.0) * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = (np.exp(diffs[idx].mean(axis=1)) - 1.0) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def eval_noise_mode(mode: str, st: dict, ev: dict, bb: rc.WeccCalBGBackbone,
                    Lb: np.ndarray, lam_lse: float, gru, esn,
                    inj: rc.RealLBNLNoiseInjector, si: np.ndarray, hid: np.ndarray,
                    n_reps: int = 4, eval_full_stgw: bool = True, base_seed: int = 20260999):
    """Run frozen models across all 96 R9 blind events x n_reps replicas for a noise mode."""
    V_all = ev['V'].astype(float)
    A_all = ev['A'].astype(float)
    ops = ev['op']
    srcs = ev['source_bus']
    bands = ev['band']
    dips = ev['dip']
    n_ev = len(ops)
    n_bus = len(st['bus_ids'])

    sp_cache = {}
    est_port_cache = {}
    est_full_cache = {}

    records = []
    t0 = time.time()
    for i in range(n_ev):
        op = int(ops[i])
        src = int(srcs[i])
        band = str(bands[i])
        key = (op, src)
        if key not in sp_cache:
            sp = rc.WeccPortSpace(st, op=op, source=src)
            sp_cache[key] = sp
            est_port_cache[key] = w3d.Wave3DPortSTGW(sp, st, si)
            if eval_full_stgw:
                est_full_cache[key] = w3d.Wave3DFullSTGW(sp, st, si)
        sp = sp_cache[key]
        est_p = est_port_cache[key]
        est_f = est_full_cache.get(key)

        dv_true = V_all[i, rc.PRE:rc.PRE + rc.NT, :] - V_all[i, 0:1, :]
        dv_true_h = dv_true[:, hid]

        errs = {k: [] for k in ('bb', 'lse', 'port', 'full', 'gru', 'esn')}
        gate_off_cnt = 0
        fb_cnt = 0
        t_port_ms = []

        for rep in range(n_reps):
            rng = np.random.default_rng(base_seed + rep * 10000 + i * 17)
            yv, ya = inj.observe_pre_subtracted(V_all[i], A_all[i], si, rng, mode=mode)
            base = bb.solve_one(op, src, si, yv, ya)
            lse = rc.solve_lse_graph(Lb, si, yv, lam=lam_lse)

            ts = time.perf_counter()
            dv_p, rec_p = est_p._solve_single(base, yv, ya, gate=True)
            t_port_ms.append((time.perf_counter() - ts) * 1e3)
            if rec_p.get('gated_off', False):
                gate_off_cnt += 1
            if rec_p.get('fallback', False):
                fb_cnt += 1

            # SHRED inference (frozen Dev weights!)
            X_in = np.concatenate([yv / rc.SIGMA_V, ya / rc.SIGMA_A], axis=1)[None, :, :]
            dv_gru_h = gru.predict(X_in)[0]
            dv_esn_h = esn.predict(X_in)[0]

            errs['bb'].append(float(np.mean((base[:, hid] - dv_true_h) ** 2)))
            errs['lse'].append(float(np.mean((lse[:, hid] - dv_true_h) ** 2)))
            errs['port'].append(float(np.mean((dv_p[:, hid] - dv_true_h) ** 2)))
            errs['gru'].append(float(np.mean((dv_gru_h - dv_true_h) ** 2)))
            errs['esn'].append(float(np.mean((dv_esn_h - dv_true_h) ** 2)))

            if eval_full_stgw and est_f is not None:
                dv_f, _ = est_f._solve_single(base, yv, ya, gate=True)
                errs['full'].append(float(np.mean((dv_f[:, hid] - dv_true_h) ** 2)))
            else:
                errs['full'].append(errs['port'][-1])

        records.append(dict(
            ev_idx=int(i), op=op, source_bus=src, band=band, dip=round(float(dips[i]), 4),
            rmse_bb=float(np.sqrt(np.mean(errs['bb']))),
            rmse_lse=float(np.sqrt(np.mean(errs['lse']))),
            rmse_port=float(np.sqrt(np.mean(errs['port']))),
            rmse_full=float(np.sqrt(np.mean(errs['full']))),
            rmse_gru=float(np.sqrt(np.mean(errs['gru']))),
            rmse_esn=float(np.sqrt(np.mean(errs['esn']))),
            gated_off_rate=float(gate_off_cnt / n_reps),
            fallback_rate=float(fb_cnt / n_reps),
            port_ms_mean=float(np.mean(t_port_ms)),
        ))

    print(f'  [{mode:14s}] Evaluated {n_ev} events x {n_reps} reps in {time.time()-t0:.1f}s '
          f'(mean Port-STGW {np.mean([r["port_ms_mean"] for r in records]):.1f} ms/ev)', flush=True)
    return records


def summarize_mode(records: list[dict], run_primary_holm: bool = False) -> dict:
    by_band = {}
    for b in rc.BANDS:
        sub = [r for r in records if r['band'] == b]
        pooled = {k: float(np.sqrt(np.mean([r[f'rmse_{k}'] ** 2 for r in sub])))
                  for k in ('bb', 'lse', 'port', 'full', 'gru', 'esn')}
        gate_rate = float(np.mean([r['gated_off_rate'] for r in sub]))
        fb_rate = float(np.mean([r['fallback_rate'] for r in sub]))
        by_band[b] = dict(
            n=len(sub),
            pooled=pooled,
            port_vs_bb_pooled_pct=round(100.0 * (pooled['port'] / pooled['bb'] - 1.0), 2),
            port_vs_lse_pooled_pct=round(100.0 * (pooled['port'] / pooled['lse'] - 1.0), 2),
            port_vs_gru_pooled_pct=round(100.0 * (pooled['port'] / pooled['gru'] - 1.0), 2),
            port_vs_esn_pooled_pct=round(100.0 * (pooled['port'] / pooled['esn'] - 1.0), 2),
            full_vs_port_diff_pu=round(pooled['full'] - pooled['port'], 6),
            gated_off_rate=round(gate_rate, 3),
            fallback_rate=round(fb_rate, 4),
        )

    out = dict(by_band=by_band)
    if run_primary_holm:
        def src_log_diffs(band_name: str, num_k: str, den_k: str, margin: float = 1.0):
            sub = [r for r in records if r['band'] == band_name]
            by_s = {}
            for r in sub:
                by_s.setdefault(r['source_bus'], []).append(np.log(r[num_k] / (margin * r[den_k])))
            return np.array([float(np.mean(v)) for _, v in sorted(by_s.items())], dtype=float)

        specs = [
            ('H1a_Fault_vs_BB',  'Fault', 'rmse_port', 'rmse_bb',  1.00),
            ('H1b_Fault_vs_LSE', 'Fault', 'rmse_port', 'rmse_lse', 1.00),
            ('H1c_Fault_vs_GRU', 'Fault', 'rmse_port', 'rmse_gru', 1.00),
            ('H2_Mild_NonInf',   'Mild',  'rmse_port', 'rmse_bb',  1.01),
        ]
        raw_ps = []
        details = []
        for idx_h, (hid_name, bname, nk, dk, mg) in enumerate(specs):
            d_test = src_log_diffs(bname, nk, dk, margin=mg)
            d_raw = src_log_diffs(bname, nk, dk, margin=1.0)
            p_raw = paired_sign_flip_p(d_test, n_mc=200000, seed=20260999 + idx_h * 101)
            geom_pct, ci_lo, ci_hi = boot_ci_geom(d_raw, seed=20260988 + idx_h * 101)
            raw_ps.append(p_raw)
            details.append(dict(
                id=hid_name, band=bname, n_sources=int(len(d_raw)),
                geom_pct=round(geom_pct, 2), ci95_lo=round(ci_lo, 2), ci95_hi=round(ci_hi, 2),
                p_raw=p_raw,
            ))
        p_holm = holm_adjust(raw_ps)
        for d, ph in zip(details, p_holm):
            d['p_holm'] = ph
            d['pass'] = bool(ph < 0.05)
        out['primary_holm_m4'] = details
        out['primary_pass_count'] = f"{sum(d['pass'] for d in details)}/4"
    return out


def main():
    assert LOCK_JSON.exists() and DATA_LOCK.exists(), 'Freeze lock & data lock required!'
    lock = json.loads(LOCK_JSON.read_text(encoding='utf-8'))
    dlock = json.loads(DATA_LOCK.read_text(encoding='utf-8'))

    # 1. Verify full cryptographic lock chain BEFORE touching blind data!
    lock_sha = rc.sha256_lf(LOCK_JSON)
    dlock_sha = rc.sha256_lf(DATA_LOCK)
    assert dlock['r9_freeze_lock_sha_lf'] == lock_sha, 'Freeze lock SHA mismatch!'
    assert rc.sha256_file(BLIND_NPZ) == dlock['blind_events_sha256'], 'Blind data SHA mismatch!'
    for fname, exp_sha in lock['frozen_code_sha256_lf'].items():
        p = (E21_ROOT / fname) if fname.startswith('e21_') else (R9_ROOT / fname)
        assert rc.sha256_lf(p) == exp_sha, f'Code SHA mismatch: {fname}'
    assert rc.sha256_file(SHRED_PKL) == lock['frozen_assets_sha256']['r9_shred_frozen_wecc240.pkl']
    assert rc.sha256_file(rc.NOISE_BANK_PATH) == lock['frozen_assets_sha256']['lbnl_noise_bank.npz']
    print('=== R9 Step 4: ALL 9 Cryptographic SHA-256 Locks VERIFIED! ===', flush=True)

    st = dict(np.load(STATIC_NPZ, allow_pickle=True))
    ev = dict(np.load(BLIND_NPZ, allow_pickle=True))
    with open(SHRED_PKL, 'rb') as f:
        shred_pkg = pickle.load(f)
    gru = shred_pkg['gru_wecc_dev']
    esn = shred_pkg['esn_wecc_dev']

    hp = lock['frozen_hyperparameters']
    si = np.array(hp['pmu_idx'], dtype=int)
    hid = np.array([i for i in range(len(st['bus_ids'])) if i not in set(si)], dtype=int)
    Lb = w3d.normalized_graph_laplacian(st)
    bb = rc.WeccCalBGBackbone(st, psi_bg=tuple(hp['calbg_psi_bg']), ridge=float(hp['calbg_ridge']))
    lam_lse = float(hp['lse_lam'])
    inj = rc.RealLBNLNoiseInjector()

    print('Running ONE-SHOT R9 blind evaluation...', flush=True)
    rec_lbnl = eval_noise_mode('lbnl_scaled', st, ev, bb, Lb, lam_lse, gru, esn, inj, si, hid,
                               n_reps=4, eval_full_stgw=True, base_seed=20260999)
    rec_gauss = eval_noise_mode('gaussian_ctrl', st, ev, bb, Lb, lam_lse, gru, esn, inj, si, hid,
                                n_reps=4, eval_full_stgw=False, base_seed=20260999)
    rec_native = eval_noise_mode('lbnl_native', st, ev, bb, Lb, lam_lse, gru, esn, inj, si, hid,
                                 n_reps=2, eval_full_stgw=False, base_seed=20260999)

    pred_payload = dict(
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        r9_freeze_lock_sha_lf=lock_sha,
        r9_data_lock_sha_lf=dlock_sha,
        step4_script_sha_lf=rc.sha256_lf(Path(__file__)),
        records_lbnl_scaled=rec_lbnl,
        records_gaussian_ctrl=rec_gauss,
        records_lbnl_native=rec_native,
    )
    PRED_LOCK.write_text(json.dumps(pred_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pred_sha = rc.sha256_lf(PRED_LOCK)

    verdict = dict(
        protocol_version='R9-v1.0',
        locks=dict(
            r9_freeze_lock_sha_lf=lock_sha,
            shred_frozen_sha256=lock['frozen_assets_sha256']['r9_shred_frozen_wecc240.pkl'],
            lbnl_noise_bank_sha256=lock['frozen_assets_sha256']['lbnl_noise_bank.npz'],
            r9_data_lock_sha_lf=dlock_sha,
            r9_pred_lock_sha_lf=pred_sha,
            step4_script_sha_lf=rc.sha256_lf(Path(__file__)),
        ),
        primary_lbnl_scaled=summarize_mode(rec_lbnl, run_primary_holm=True),
        secondary_gaussian_ctrl=summarize_mode(rec_gauss, run_primary_holm=True),
        secondary_lbnl_native=summarize_mode(rec_native, run_primary_holm=False),
    )
    VERDICT_JSON.write_text(json.dumps(verdict, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print('\n==================== R9 FINAL VERDICT (WECC 243-BUS + REAL DOE LBNL NOISE) ====================')
    for d in verdict['primary_lbnl_scaled']['primary_holm_m4']:
        print(f"  {d['id']:18s}: geom={d['geom_pct']:+6.2f}% [{d['ci95_lo']:+.1f}, {d['ci95_hi']:+.1f}] | p_Holm={d['p_holm']:.2e} | {'PASS' if d['pass'] else 'FAIL'}")
    print(f"  Primary Pass Count (Real LBNL Noise): {verdict['primary_lbnl_scaled']['primary_pass_count']}")
    print('\n--- Pooled RMSE by Band (Real LBNL Scaled Noise) ---')
    for b, row in verdict['primary_lbnl_scaled']['by_band'].items():
        p = row['pooled']
        print(f"  {b:10s} (n={row['n']:2d}): BB={p['bb']:.5f} LSE={p['lse']:.5f} GRU={p['gru']:.5f} ESN={p['esn']:.5f} | Port={p['port']:.5f} Full={p['full']:.5f} | gateOff={row['gated_off_rate']:.2f} fb={row['fallback_rate']:.3f}")
    print('\n--- Gaussian Parity Control (Fault & Mild) ---')
    for b in ('Mild', 'Fault'):
        p = verdict['secondary_gaussian_ctrl']['by_band'][b]['pooled']
        print(f"  Gauss {b:6s}: BB={p['bb']:.5f} LSE={p['lse']:.5f} GRU={p['gru']:.5f} Port={p['port']:.5f}")
    print('\n--- Unscaled Native DOE LBNL Noise (Fault & Mild) ---')
    for b in ('Mild', 'Fault'):
        p = verdict['secondary_lbnl_native']['by_band'][b]['pooled']
        print(f"  Native {b:5s}: BB={p['bb']:.5f} LSE={p['lse']:.5f} GRU={p['gru']:.5f} Port={p['port']:.5f}")
    print(f'\nSaved verdict to {VERDICT_JSON} (pred_lock LF SHA={pred_sha[:12]}...)')


if __name__ == '__main__':
    main()
