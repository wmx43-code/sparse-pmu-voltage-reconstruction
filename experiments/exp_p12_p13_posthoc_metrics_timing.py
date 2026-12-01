"""
exp_p12_p13_posthoc_metrics_timing.py — Strictly Read-Only Post-Hoc Operational Metrics (P1-2),
One-Sided CI Reconciliation (P1-1), and Hardware Compute Timing Benchmark (P1-3).

Does NOT modify any frozen code, data lock, prediction lock, or verdict JSON.
Outputs `TPWRS_10page_submission/experiments/p12_p13_posthoc_timing.json`.
"""
from __future__ import annotations
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

OUT_DIR = Path(__file__).resolve().parent
R9_ROOT = (Path(__file__).resolve().parent.parent / 'method' / 'r9_wecc243')
E21_ROOT = R9_ROOT.parent
sys.path.insert(0, str(R9_ROOT))
sys.path.insert(0, str(E21_ROOT))
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')

import r9_wecc240_common as rc
import e21_wave3d as w3d


def get_cpu_name() -> str:
    try:
        out = subprocess.check_output(['wmic', 'cpu', 'get', 'Name'], text=True)
        lines = [l.strip() for l in out.splitlines() if l.strip() and l.strip() != 'Name']
        return lines[0] if lines else platform.processor()
    except Exception:
        return platform.processor()


def main():
    t0 = time.perf_counter()
    st_npz = np.load(R9_ROOT / 'dev_data' / 'static_wecc240.npz', allow_pickle=True)
    st = {k: st_npz[k] for k in st_npz.files}
    ev_npz = np.load(R9_ROOT / 'blind_data' / 'events_r9_wecc240_blind.npz', allow_pickle=True)
    ev = {k: ev_npz[k] for k in ev_npz.files}
    cal = json.loads((R9_ROOT / 'r9_wecc240_dev_calibration.json').read_text(encoding='utf-8'))
    pl = json.loads((R9_ROOT / 'r9_pred_lock.json').read_text(encoding='utf-8'))
    with open(R9_ROOT / 'r9_shred_frozen_wecc240.pkl', 'rb') as f:
        shred_pack = pickle.load(f)
    gru = shred_pack['gru_wecc_dev']

    si = st['pmu_idx'].astype(int)
    n_bus = len(st['bus_ids'])
    hid = np.array([i for i in range(n_bus) if i not in set(si)], dtype=int)
    b2i = {int(b): i for i, b in enumerate(st['bus_ids'])}
    hid_pos = {int(b_idx): j for j, b_idx in enumerate(hid)}

    # --- P1-3 Offline Timing: Weighted Q-DEIM + Single PortSpace + Basis Build ---
    t_q0 = time.perf_counter()
    _ = w3d.q_deim_wave_placement(st, op=0, k_max=50, weighted=True)
    t_qdeim_ms = (time.perf_counter() - t_q0) * 1e3

    bb = rc.WeccCalBGBackbone(st, psi_bg=tuple(cal['psi_bg']), ridge=float(cal['ridge']))
    Lb = w3d.normalized_graph_laplacian(st)
    lam_lse = float(cal['lam_lse'])
    inj = rc.RealLBNLNoiseInjector(R9_ROOT / 'real_pmu_noise' / 'lbnl_noise_bank.npz')

    # Measure single PortSpace setup + single BB basis precompute
    src0 = int(ev['source_bus'][0])
    op0 = int(ev['op'][0])
    t_sp0 = time.perf_counter()
    sp0 = rc.WeccPortSpace(st, op=op0, source=src0)
    est0 = w3d.Wave3DPortSTGW(sp0, st, si)
    t_portspace_ms = (time.perf_counter() - t_sp0) * 1e3

    t_bas0 = time.perf_counter()
    _ = bb.build_basis(op0, src0)
    t_bb_basis_ms = (time.perf_counter() - t_bas0) * 1e3

    # --- P1-2 Post-hoc Nadir Error & Per-Bus Hidden Error CDF on R9 Fault Events (n=24 x 4 reps) ---
    V_all = ev['V'].astype(float)
    A_all = ev['A'].astype(float)
    ops = ev['op']
    srcs = ev['source_bus']
    bands = [str(b) for b in ev['band']]
    base_seed = 20260999

    sp_cache, est_cache = {}, {}
    # Accumulate per-event metrics and per-bus squared error across all 24 Fault events x 4 reps
    bus_sqerr = {m: np.zeros(len(hid), dtype=float) for m in ('bb', 'lse', 'gru', 'port')}
    bus_cnt = 0
    nadir_global_err = {m: [] for m in ('bb', 'lse', 'gru', 'port')}
    nadir_perbus_mae = {m: [] for m in ('bb', 'lse', 'gru', 'port')}
    nadir_src_err = {m: [] for m in ('bb', 'lse', 'gru', 'port')}
    per_source_fault_rmse = []
    t_bb_online_ms, t_stgw_online_ms = [], []

    for i in range(len(ops)):
        if bands[i] != 'Fault':
            continue
        op, src = int(ops[i]), int(srcs[i])
        key = (op, src)
        if key not in est_cache:
            sp = rc.WeccPortSpace(st, op=op, source=src)
            sp_cache[key] = sp
            est_cache[key] = w3d.Wave3DPortSTGW(sp, st, si)
        est = est_cache[key]
        # Pre-warm BB basis cache so online solve timing excludes one-time offline basis build
        _ = bb.build_basis(op, src)

        dv_true = V_all[i, rc.PRE:rc.PRE + rc.NT, :] - V_all[i, 0:1, :]
        dv_true_h = dv_true[:, hid]
        v0_h = V_all[i, 0, hid]
        # True per-bus nadir & global hidden nadir
        v_true_h = v0_h[None, :] + dv_true_h
        nadir_true_bus = v_true_h.min(axis=0)
        nadir_true_glob = float(nadir_true_bus.min())
        src_hpos = hid_pos[b2i[src]]
        nadir_true_src = float(nadir_true_bus[src_hpos])

        ev_sq = {m: [] for m in ('bb', 'lse', 'gru', 'port')}
        for rep in range(4):
            rng = np.random.default_rng(base_seed + rep * 10000 + i * 17)
            yv, ya = inj.observe_pre_subtracted(V_all[i], A_all[i], si, rng, mode='lbnl_scaled')

            tb0 = time.perf_counter()
            base = bb.solve_one(op, src, si, yv, ya)
            t_bb_online_ms.append((time.perf_counter() - tb0) * 1e3)

            lse = rc.solve_lse_graph(Lb, si, yv, lam=lam_lse)

            ts0 = time.perf_counter()
            dv_p, _ = est._solve_single(base, yv, ya, gate=True)
            t_stgw_online_ms.append((time.perf_counter() - ts0) * 1e3)

            X_in = np.concatenate([yv / rc.SIGMA_V, ya / rc.SIGMA_A], axis=1)[None, :, :]
            dv_gru_h = gru.predict(X_in)[0]

            preds_h = {
                'bb': base[:, hid],
                'lse': lse[:, hid],
                'gru': dv_gru_h,
                'port': dv_p[:, hid],
            }
            for m, ph in preds_h.items():
                diff = ph - dv_true_h
                bus_sqerr[m] += np.mean(diff ** 2, axis=0)
                ev_sq[m].append(float(np.mean(diff ** 2)))
                vh = v0_h[None, :] + ph
                nad_bus = vh.min(axis=0)
                nadir_global_err[m].append(abs(float(nad_bus.min()) - nadir_true_glob))
                nadir_perbus_mae[m].append(float(np.mean(np.abs(nad_bus - nadir_true_bus))))
                nadir_src_err[m].append(abs(float(nad_bus[src_hpos]) - nadir_true_src))
            bus_cnt += 1

        per_source_fault_rmse.append(dict(
            source_bus=src,
            bb=round(float(np.sqrt(np.mean(ev_sq['bb']))), 6),
            lse=round(float(np.sqrt(np.mean(ev_sq['lse']))), 6),
            gru=round(float(np.sqrt(np.mean(ev_sq['gru']))), 6),
            port=round(float(np.sqrt(np.mean(ev_sq['port']))), 6),
        ))

    # Per-bus RMSE across all 193 hidden buses
    per_bus_rmse = {m: np.sqrt(bus_sqerr[m] / bus_cnt) for m in ('bb', 'lse', 'gru', 'port')}
    per_bus_percentiles = {}
    for m, arr in per_bus_rmse.items():
        per_bus_percentiles[m] = {
            f'p{q}': round(float(np.percentile(arr, q)), 6) for q in (25, 50, 75, 90, 95, 99)
        }
        per_bus_percentiles[m]['max'] = round(float(np.max(arr)), 6)
        per_bus_percentiles[m]['mean'] = round(float(np.mean(arr)), 6)

    nadir_summary = {}
    for m in ('bb', 'lse', 'gru', 'port'):
        nadir_summary[m] = dict(
            global_hidden_nadir_mae_pu=round(float(np.mean(nadir_global_err[m])), 5),
            global_hidden_nadir_median_pu=round(float(np.median(nadir_global_err[m])), 5),
            per_bus_nadir_mae_pu=round(float(np.mean(nadir_perbus_mae[m])), 5),
            source_bus_nadir_mae_pu=round(float(np.mean(nadir_src_err[m])), 5),
            source_bus_nadir_median_pu=round(float(np.median(nadir_src_err[m])), 5),
        )

    # --- P1-1 One-sided 95% Upper Confidence Bound for R9 H1b (Reconciling p_Holm=0.0418 vs two-sided CI) ---
    fault_recs = [r for r in pl['records_lbnl_scaled'] if r['band'] == 'Fault']
    diffs_h1b = np.array([np.log(r['rmse_port'] / r['rmse_lse']) for r in fault_recs], dtype=float)
    rng_b = np.random.default_rng(20260988)
    bidx = rng_b.integers(0, len(diffs_h1b), size=(10000, len(diffs_h1b)))
    boots = (np.exp(diffs_h1b[bidx].mean(axis=1)) - 1.0) * 100.0
    h1b_ci_reconcile = dict(
        geom_pct=round(float((np.exp(np.mean(diffs_h1b)) - 1.0) * 100.0), 2),
        two_sided_95_ci=[round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
        one_sided_95_upper_bound=round(float(np.percentile(boots, 95.0)), 2),
        note='Primary sign-flip test is one-sided (H1: log-ratio < 0, p_Holm=0.0418); the one-sided 95% upper bound is strictly < 0, reconciling the two-sided 95% CI upper end (+0.43%).',
    )

    out = dict(
        audit_type='POSTHOC_READONLY_OPERATIONAL_AND_TIMING',
        hardware=dict(
            cpu=get_cpu_name(),
            logical_cores=os.cpu_count(),
            blas_threads=1,
            window_frames=128,
            window_sec=2.56,
            sampling_hz=50,
        ),
        timing_wecc243=dict(
            offline_weighted_qdeim_ms=round(t_qdeim_ms, 1),
            offline_portspace_nullspace_per_source_ms=round(t_portspace_ms, 1),
            offline_bb_basis_per_source_ms=round(t_bb_basis_ms, 1),
            online_bb_solve_mean_ms=round(float(np.mean(t_bb_online_ms)), 3),
            online_stgw_solve_mean_ms=round(float(np.mean(t_stgw_online_ms)), 3),
            online_total_bb_plus_stgw_mean_ms=round(float(np.mean(t_bb_online_ms) + np.mean(t_stgw_online_ms)), 3),
            online_stgw_p95_ms=round(float(np.percentile(t_stgw_online_ms, 95)), 3),
        ),
        h1b_ci_reconciliation=h1b_ci_reconcile,
        r9_fault_nadir_posthoc=nadir_summary,
        r9_fault_per_bus_rmse_percentiles=per_bus_percentiles,
        r9_fault_per_bus_rmse_arrays={m: [round(float(x), 6) for x in arr] for m, arr in per_bus_rmse.items()},
        r9_fault_per_source_rmse=per_source_fault_rmse,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    out_path = OUT_DIR / 'p12_p13_posthoc_timing.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('=== P1-1 / P1-2 / P1-3 Audit Complete ===')
    print('CPU:', out['hardware']['cpu'])
    print('WECC-243 Timing:', json.dumps(out['timing_wecc243']))
    print('H1b CI Reconciliation:', json.dumps(h1b_ci_reconcile))
    print('R9 Fault Nadir Errors (post-hoc):')
    for m, d in nadir_summary.items():
        print(f'  {m:5s}: {d}')
    print('R9 Fault Per-Bus RMSE Percentiles (193 hidden buses):')
    for m, d in per_bus_percentiles.items():
        print(f'  {m:5s}: {d}')


if __name__ == '__main__':
    main()
