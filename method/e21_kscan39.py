"""E21 IEEE 39 T15-Parity PMU Count k-Scan + Hub-Weighted Q-DEIM + NoTime Ablation.
Strictly isolated on dev transfer cohorts (D_mis + D_deep); blind guard inherited from e21_common.
Exact T15 IEEE-39 grid: ks = [3, 4, 5, 6, 7, 8, 10, 12, 15], random nested seeds [20261215, 39, 0..9].
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from e21_common import (
    BANDS, linear, PAL, log, prepare_t15_cohort, save_json,
)
from e21_wave3d import Wave3DPortSTGW, q_deim_wave_placement
from e21_run_all import predict_batch_linear, compute_metrics


def eval_39_on_placement(data: dict, si: np.ndarray) -> dict[str, np.ndarray]:
    si = np.asarray(si, dtype=int)
    n = data['n']
    ne = len(data['depth'])
    ui = np.setdiff1d(np.arange(n), si)
    graph = linear.graph_operator(data['st'], si)

    models = ['BB', 'LSE', 'PAL', 'STGW_Port', 'STGW_NoTime']
    res_mse = {m: np.zeros(ne, dtype=float) for m in models}
    yv_all, ya_all, truth = data['yv'], data['ya'], data['truth']

    for g in data['groups']:
        idx = g['idx']
        yv = yv_all[idx][:, :, :, si]
        ya = ya_all[idx][:, :, :, si]
        est_bb = linear.LinearEstimator(g['X'], si)
        bb = predict_batch_linear(est_bb, yv, ya)
        lse = np.einsum('erts,ns->ertn', yv, graph)

        e, r, t, _ = bb.shape
        fb = bb.reshape(e * r, t, -1)
        fyv = yv.reshape(e * r, t, -1)
        fya = ya.reshape(e * r, t, -1)

        pal_model = PAL(g['space'], si)
        pal_out, rec_p = pal_model.predict(fb, fyv, fya, g['cfg'])
        if rec_p.get('fallback'):
            pal_v = np.empty((e, r, t, n))
            for j in range(e):
                pal_v[j], _ = pal_model.predict(bb[j], yv[j], ya[j], g['cfg'])
        else:
            pal_v = pal_out.reshape(e, r, t, n)

        # Frozen EB Gate v2 (z_eb = 2.0)
        sp = Wave3DPortSTGW(
            g['space'], data['st'], si,
            lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
            eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=est_bb.edf,
        )
        sp_nt = Wave3DPortSTGW(
            g['space'], data['st'], si,
            lam0=0.35, alpha_t=0.0, alpha_disp=0.0,
            eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=est_bb.edf,
        )
        packed = {
            'BB': bb[..., :n],
            'LSE': lse,
            'PAL': pal_v,
            'STGW_Port': sp.predict(fb, fyv, fya, gate=True)[0].reshape(e, r, t, n),
            'STGW_NoTime': sp_nt.predict(fb, fyv, fya, gate=True)[0].reshape(e, r, t, n),
        }
        for m, pred in packed.items():
            res_mse[m][idx] = compute_metrics(pred, truth[idx], ui)[0]
    return res_mse


def main():
    n = 39
    ks = [3, 4, 5, 6, 7, 8, 10, 12, 15]
    n_seeds = 10
    log(f'=== E21 IEEE-39 T15-Parity k-Scan (ks={ks}, seeds={n_seeds}, EB Gate v2) ===')

    dmis = prepare_t15_cohort('D_mis', n, build_cal=False)
    ddeep = prepare_t15_cohort('D_deep', n, build_cal=False)
    transfer_bands = dmis['bands'] + ddeep['bands']
    band_masks = {'ALL': np.ones(len(transfer_bands), dtype=bool)}
    for b in BANDS:
        band_masks[b] = np.array([x == b for x in transfer_bands], dtype=bool)

    rand_perms = [np.random.default_rng([20261215, n, s]).permutation(n).tolist() for s in range(n_seeds)]
    w_order = q_deim_wave_placement(dmis['st'], op=0, k_max=max(ks), weighted=True)
    log(f'IEEE-39 Hub-Weighted Q-DEIM order: {w_order}')

    models = ['BB', 'PAL', 'LSE', 'STGW_Port', 'STGW_NoTime']
    summary_rand = []
    summary_wqdeim = []

    for k in ks:
        t0 = time.perf_counter()
        seed_rmses = {b: {m: [] for m in models} for b in band_masks}
        for s in range(n_seeds):
            si = np.array(rand_perms[s][:k], dtype=int)
            m1 = eval_39_on_placement(dmis, si)
            m2 = eval_39_on_placement(ddeep, si)
            for m in models:
                comb = np.concatenate([m1[m], m2[m]])
                for b, mask in band_masks.items():
                    if np.any(mask):
                        seed_rmses[b][m].append(float(np.sqrt(np.mean(comb[mask]))))

        for b in ('ALL', 'Mild', 'Moderate', 'Transition', 'Fault'):
            if not np.any(band_masks[b]):
                continue
            med = {m: float(np.median(seed_rmses[b][m])) for m in models}
            row = dict(grid=n, placement='random_median', k=k, band=b, **med)
            row['STGW_Port_vs_BB_pct'] = 100.0 * (med['STGW_Port'] / med['BB'] - 1.0)
            row['STGW_Port_vs_LSE_pct'] = 100.0 * (med['STGW_Port'] / med['LSE'] - 1.0)
            row['NoTime_vs_LSE_pct'] = 100.0 * (med['STGW_NoTime'] / med['LSE'] - 1.0)
            summary_rand.append(row)

        si_w = np.array(w_order[:k], dtype=int)
        mw1 = eval_39_on_placement(dmis, si_w)
        mw2 = eval_39_on_placement(ddeep, si_w)
        for b in ('ALL', 'Mild', 'Moderate', 'Transition', 'Fault'):
            if not np.any(band_masks[b]):
                continue
            mask = band_masks[b]
            vals = {m: float(np.sqrt(np.mean(np.concatenate([mw1[m], mw2[m]])[mask]))) for m in models}
            row = dict(grid=n, placement='weighted_qdeim', k=k, band=b, **vals)
            # Also compare vs random median LSE
            rand_lse = [r['LSE'] for r in summary_rand if r['k'] == k and r['band'] == b][0]
            rand_bb = [r['BB'] for r in summary_rand if r['k'] == k and r['band'] == b][0]
            row['STGW_Port_vs_rand_LSE_pct'] = 100.0 * (vals['STGW_Port'] / rand_lse - 1.0)
            row['STGW_Port_vs_rand_BB_pct'] = 100.0 * (vals['STGW_Port'] / rand_bb - 1.0)
            summary_wqdeim.append(row)

        rf = [r for r in summary_rand if r['k'] == k and r['band'] == 'Fault'][0]
        rm = [r for r in summary_rand if r['k'] == k and r['band'] == 'Mild'][0]
        wf = [r for r in summary_wqdeim if r['k'] == k and r['band'] == 'Fault'][0]
        log(f"  IEEE-39 k={k:2d} ({time.perf_counter()-t0:.1f}s) | Fault: BB={rf['BB']:.5f} LSE={rf['LSE']:.5f} "
            f"STGW={rf['STGW_Port']:.5f} ({rf['STGW_Port_vs_LSE_pct']:+.1f}%/LSE) "
            f"NoTime={rf['STGW_NoTime']:.5f} WQDEIM={wf['STGW_Port']:.5f} ({wf['STGW_Port_vs_rand_LSE_pct']:+.1f}%/RandLSE) "
            f"| Mild STGW/BB={rm['STGW_Port_vs_BB_pct']:+.2f}%")

    out = dict(
        grid=n, ks=ks, gate_version='v2_z2.0',
        weighted_qdeim_order=w_order,
        random_median=summary_rand,
        weighted_qdeim=summary_wqdeim,
    )
    save_json('results/exp2_kscan_39.json', out)
    log('Saved results/exp2_kscan_39.json')


if __name__ == '__main__':
    main()
