"""Fair Head-to-Head Benchmark: 3D-STGW vs SHRED (GRU-SHRED & ESN-SHRED) + LSE + BB.

Evaluates SHRED (Williams-Zahn-Kutz 2024; Pomarico-Berizzi-Kutz arXiv:2607.00116)
on ALL THREE synchronous grids (IEEE 14, 39, 118) AND real closed-loop IEEE 39-IBR30
under TWO fair external-baseline regimes:
  1. SHRED-R4 (Standard Pre-Registration Regime):
     Trained ONLY on R4 full-grid trajectories (48 events x 4 noisy replicas, with
     internal 20% source-disjoint validation for early stopping / ridge tuning),
     tested zero-shot on D_mis, D_deep (Fault), and IBR30 (op=0 fault + op=1 collapse).
  2. SHRED-DeepCV (Strong Oracle-Depth Regime — gives SHRED deep-fault training truth!):
     Trained on R4 + D_mis + D_deep (2-fold UNSEEN-SOURCE holdout on D_deep so test
     fault sources are strictly unseen, while SHRED DOES see deep fault amplitudes &
     full hidden-bus ground truth during training — extra information 3D-STGW never gets!).

Strictly isolated in E21; zero blind-set reads; zero modification of old files.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
E21 = Path(__file__).resolve().parent
sys.path.insert(0, str(E21))
import numpy as np

from e21_common import (
    PRE, NT, BANDS, linear, log, prepare_t15_cohort, save_json,
)
from e21_wave3d import Wave3DPortSTGW, Wave3DFullSTGW
from e21_shred_baseline import GRU_SHRED, ESN_SHRED
from e21_run_all import predict_batch_linear


def pack_pmu_input(yv: np.ndarray, ya: np.ndarray) -> np.ndarray:
    """Pack (E, R, T, k) or (E, T, k) PMU voltage & angle into standardized (B, T, 2k)."""
    if yv.ndim == 4:
        e, r, t, k = yv.shape
        return np.concatenate([yv / 0.01, ya / 0.003], axis=-1).reshape(e * r, t, 2 * k)
    return np.concatenate([yv / 0.01, ya / 0.003], axis=-1)


def hidden_rmse(pred: np.ndarray, truth: np.ndarray, ui: np.ndarray) -> float:
    """pred: (E, R, T, N) or (E, T, N); truth: (E, T, N)."""
    if pred.ndim == 4:
        err = pred[:, :, :, ui] - truth[:, None, :, ui]
    else:
        err = pred[:, :, ui] - truth[:, :, ui]
    return float(np.sqrt(np.mean(err ** 2)))


def run_sync_shred_benchmark():
    log('=== Exp 0: Verify GRU-SHRED Exact BPTT Gradients ===')
    chk = GRU_SHRED(d_in=8, d_out=14, hidden=16, dec_dim=20, seed=7)
    grad_err = chk.verify_bptt_gradients()
    log(f'GRU-SHRED analytical BPTT vs central FD max relative error = {grad_err:.3e}')
    assert grad_err < 1e-5, f'BPTT gradient check failed: {grad_err}'

    all_results = {}
    for n in (14, 39, 118):
        log(f'=== SHRED vs 3D-STGW Benchmark on IEEE-{n} (Core PMUs) ===')
        cohorts = {c: prepare_t15_cohort(c, n, build_cal=False) for c in ('R4', 'D_mis', 'D_deep')}
        si = cohorts['R4']['core']
        ui = np.setdiff1d(np.arange(n), si)
        k = len(si)
        graph = linear.graph_operator(cohorts['R4']['st'], si)

        # Compute BB, LSE, 3D-STGW(Port) across all 3 cohorts (4 replicas)
        base_preds = {}
        for cname, data in cohorts.items():
            ne = len(data['depth'])
            p_bb = np.zeros((ne, 4, NT, n))
            p_lse = np.zeros((ne, 4, NT, n))
            p_stgw = np.zeros((ne, 4, NT, n))
            for g in data['groups']:
                idx = g['idx']
                yv = data['yv'][idx][:, :, :, si]
                ya = data['ya'][idx][:, :, :, si]
                est = linear.LinearEstimator(g['X'], si)
                bb = predict_batch_linear(est, yv, ya)
                e, r, t, _ = bb.shape
                p_bb[idx] = bb[..., :n]
                p_lse[idx] = np.einsum('erts,ns->ertn', yv, graph)
                stgw = Wave3DPortSTGW(
                    g['space'], data['st'], si,
                    lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
                    eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=est.edf,
                )
                p_stgw[idx] = stgw.predict(
                    bb.reshape(e * r, t, -1), yv.reshape(e * r, t, -1), ya.reshape(e * r, t, -1), gate=True
                )[0].reshape(e, r, t, n)
            base_preds[cname] = dict(BB=p_bb, LSE=p_lse, STGW_Port=p_stgw)

        # ---- Regime 1: SHRED-R4 (trained ONLY on R4, 80/20 source-disjoint internal val) ----
        r4 = cohorts['R4']
        r4_srcs = sorted(set(r4['sources'].tolist()))
        val_srcs = set(r4_srcs[::5])  # 20% unseen sources for validation early stopping
        tr_m = np.array([int(s) not in val_srcs for s in r4['sources']])
        va_m = ~tr_m

        U_tr_r4 = pack_pmu_input(r4['yv'][tr_m][:, :, :, si], r4['ya'][tr_m][:, :, :, si])
        Y_tr_r4 = np.repeat(r4['truth'][tr_m], 4, axis=0)
        U_va_r4 = pack_pmu_input(r4['yv'][va_m][:, :, :, si], r4['ya'][va_m][:, :, :, si])
        Y_va_r4 = np.repeat(r4['truth'][va_m], 4, axis=0)

        h_dim = 40 if n < 118 else 48
        d_dim = 56 if n < 118 else 72
        t0 = time.perf_counter()
        gru_r4 = GRU_SHRED(2 * k, n, hidden=h_dim, dec_dim=d_dim, seed=20261201 + n)
        info_gru_r4 = gru_r4.fit(U_tr_r4, Y_tr_r4, U_va_r4, Y_va_r4, epochs=140, lr=6e-3,
                                 weight_decay=3e-4, batch_size=64, seed=20261201 + n)
        esn_r4 = ESN_SHRED(2 * k, n, res_dim=240 if n < 118 else 320, seed=20261201 + n)
        info_esn_r4 = esn_r4.fit(U_tr_r4, Y_tr_r4, U_va_r4, Y_va_r4)
        log(f'  IEEE-{n} SHRED-R4 trained in {time.perf_counter()-t0:.1f}s '
            f'(GRU ep={info_gru_r4["best_epoch"]}, val={info_gru_r4["best_val_rmse"]:.5f}; '
            f'ESN lam={info_esn_r4["best_ridge"]}, val={info_esn_r4["val_rmse"]:.5f})')

        for cname, data in cohorts.items():
            ne = len(data['depth'])
            U_ev = pack_pmu_input(data['yv'][:, :, :, si], data['ya'][:, :, :, si])
            base_preds[cname]['SHRED_GRU_R4'] = gru_r4.predict(U_ev).reshape(ne, 4, NT, n)
            base_preds[cname]['SHRED_ESN_R4'] = esn_r4.predict(U_ev).reshape(ne, 4, NT, n)

        # ---- Regime 2: SHRED-DeepCV (Strong Oracle-Depth Regime: trained on R4 + D_mis + D_deep other sources!) ----
        dd = cohorts['D_deep']
        dm = cohorts['D_mis']
        dd_srcs = sorted(set(dd['sources'].tolist()))
        fmap = {s: idx % 2 for idx, s in enumerate(dd_srcs)}
        dd_fid = np.array([fmap[int(s)] for s in dd['sources']])

        pred_gru_deep = np.zeros((len(dd['depth']), 4, NT, n))
        pred_esn_deep = np.zeros((len(dd['depth']), 4, NT, n))
        t0 = time.perf_counter()
        for f in (0, 1):
            tr_dd = dd_fid != f
            te_dd = dd_fid == f
            # Split D_deep training fold into train + internal val by source
            tr_dd_srcs = sorted(set(dd['sources'][tr_dd].tolist()))
            va_dd_set = {tr_dd_srcs[0]}
            m_dd_tr = np.array([tr_dd[i] and (int(dd['sources'][i]) not in va_dd_set) for i in range(len(dd['depth']))])
            m_dd_va = np.array([tr_dd[i] and (int(dd['sources'][i]) in va_dd_set) for i in range(len(dd['depth']))])

            # Combine R4 (2 reps) + D_mis (2 reps) + D_deep(train sources, 4 reps x 2 = upsampled for strong fault focus)
            U_comb = np.concatenate([
                pack_pmu_input(r4['yv'][:, :2, :, si], r4['ya'][:, :2, :, si]),
                pack_pmu_input(dm['yv'][:, :2, :, si], dm['ya'][:, :2, :, si]),
                np.tile(pack_pmu_input(dd['yv'][m_dd_tr][:, :, :, si], dd['ya'][m_dd_tr][:, :, :, si]), (2, 1, 1)),
            ], axis=0)
            Y_comb = np.concatenate([
                np.repeat(r4['truth'], 2, axis=0),
                np.repeat(dm['truth'], 2, axis=0),
                np.tile(np.repeat(dd['truth'][m_dd_tr], 4, axis=0), (2, 1, 1)),
            ], axis=0)
            U_vdd = pack_pmu_input(dd['yv'][m_dd_va][:, :, :, si], dd['ya'][m_dd_va][:, :, :, si])
            Y_vdd = np.repeat(dd['truth'][m_dd_va], 4, axis=0)

            gru_d = GRU_SHRED(2 * k, n, hidden=h_dim, dec_dim=d_dim, seed=20261210 + n + f)
            gru_d.fit(U_comb, Y_comb, U_vdd, Y_vdd, epochs=130, lr=6e-3, weight_decay=3e-4, batch_size=64, seed=20261210 + f)
            esn_d = ESN_SHRED(2 * k, n, res_dim=240 if n < 118 else 320, seed=20261210 + n + f)
            esn_d.fit(U_comb, Y_comb, U_vdd, Y_vdd)

            U_te = pack_pmu_input(dd['yv'][te_dd][:, :, :, si], dd['ya'][te_dd][:, :, :, si])
            pred_gru_deep[te_dd] = gru_d.predict(U_te).reshape(int(np.sum(te_dd)), 4, NT, n)
            pred_esn_deep[te_dd] = esn_d.predict(U_te).reshape(int(np.sum(te_dd)), 4, NT, n)

        log(f'  IEEE-{n} SHRED-DeepCV (2-fold unseen-source) trained in {time.perf_counter()-t0:.1f}s')
        base_preds['D_deep']['SHRED_GRU_DeepCV'] = pred_gru_deep
        base_preds['D_deep']['SHRED_ESN_DeepCV'] = pred_esn_deep

        # Summarize across cohorts & bands
        grid_rows = []
        for cname in ('D_mis', 'D_deep'):
            data = cohorts[cname]
            for b in ('Mild', 'Moderate', 'Transition', 'Fault'):
                mask = np.array([x == b for x in data['bands']])
                if not np.any(mask):
                    continue
                row = dict(grid=n, cohort=cname, band=b, n_events=int(np.sum(mask)))
                for mname, parr in base_preds[cname].items():
                    row[mname] = hidden_rmse(parr[mask], data['truth'][mask], ui)
                # Relative comparisons of 3D-STGW against EVERY external baseline
                st = row['STGW_Port']
                row['STGW_vs_LSE_pct'] = 100.0 * (st / row['LSE'] - 1.0)
                row['STGW_vs_SHRED_GRU_R4_pct'] = 100.0 * (st / row['SHRED_GRU_R4'] - 1.0)
                row['STGW_vs_SHRED_ESN_R4_pct'] = 100.0 * (st / row['SHRED_ESN_R4'] - 1.0)
                if 'SHRED_GRU_DeepCV' in row:
                    row['STGW_vs_SHRED_GRU_DeepCV_pct'] = 100.0 * (st / row['SHRED_GRU_DeepCV'] - 1.0)
                    row['STGW_vs_SHRED_ESN_DeepCV_pct'] = 100.0 * (st / row['SHRED_ESN_DeepCV'] - 1.0)
                grid_rows.append(row)
                extra = ''
                if 'SHRED_GRU_DeepCV' in row:
                    extra = (f' | SHRED_GRU(DeepCV)={row["SHRED_GRU_DeepCV"]:.5f} '
                             f'({row["STGW_vs_SHRED_GRU_DeepCV_pct"]:+.1f}%) '
                             f'| SHRED_ESN(DeepCV)={row["SHRED_ESN_DeepCV"]:.5f} '
                             f'({row["STGW_vs_SHRED_ESN_DeepCV_pct"]:+.1f}%)')
                log(f'  IEEE-{n:3d} {cname:6s} {b:10s} (n={row["n_events"]:2d}): '
                    f'BB={row["BB"]:.5f} LSE={row["LSE"]:.5f} '
                    f'SHRED_GRU(R4)={row["SHRED_GRU_R4"]:.5f} SHRED_ESN(R4)={row["SHRED_ESN_R4"]:.5f} '
                    f'3D-STGW={st:.5f} ({row["STGW_vs_LSE_pct"]:+.1f}%/LSE, '
                    f'{row["STGW_vs_SHRED_GRU_R4_pct"]:+.1f}%/GRU-R4){extra}')

        all_results[f'IEEE_{n}'] = dict(
            gru_r4_info=info_gru_r4, esn_r4_info=info_esn_r4, rows=grid_rows
        )
        # Save IEEE-39 R4-trained SHRED models for zero-shot IBR30 evaluation!
        if n == 39:
            np.savez(
                E21 / 'results' / 'shred_r4_39_cache.npz',
                u_scale_gru=gru_r4.u_scale, y_scale_gru=np.array([gru_r4.y_scale]),
                **{f'gru_{k}': v for k, v in gru_r4.p.items()},
                esn_Win=esn_r4.W_in, esn_Wres=esn_r4.W_res, esn_bres=esn_r4.b_res,
                esn_alpha=esn_r4.alpha, esn_Wout=esn_r4.W_out, esn_uscale=esn_r4.u_scale,
            )

    save_json('results/exp_shred_sync_benchmark.json', dict(bptt_grad_err=grad_err, grids=all_results))
    log('Saved results/exp_shred_sync_benchmark.json')


if __name__ == '__main__':
    run_sync_shred_benchmark()
