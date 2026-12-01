"""E21 Comprehensive Development-Set Verification Suite.

Strict discipline:
  - Writes ONLY inside method/results/
  - Reads ONLY development cohorts (R4, D_mis, D_deep); blind sets blocked by audit hook.
  - Verifies:
      Exp 0: Mathematical unit self-tests (whiten_time, edge operator, exact fallback, Index-1)
      Exp 1: Strong Nonlinear Port (NL-Port) vs Linear Port on Synthetic GFL-LVRT + Real ANDES D_deep
      Exp 2: T15-parity PMU count k-scan on IEEE 14 (k=2..8) & IEEE 118 (k=10..60) + Q-DEIM placement
      Exp 3: Component ablation on IEEE 14, 39, 118 (R4 + D_mis + D_deep)
"""
from __future__ import annotations
import csv
import json
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from e21_common import (
    E21_ROOT, PRE, NT, BANDS, linear, PAL,
    log, load_dev_full, prepare_t15_cohort, low12_rows, save_json,
)
from e21_nl_port import (
    LinearQVPort, LureNonlinearQVPort, r2_score, synthetic_gfl_lvrt_benchmark,
)
from e21_wave3d import (
    Wave3DPortSTGW, Wave3DFullSTGW, q_deim_wave_placement,
    whiten_time, build_edge_temporal_operator,
)

RES_DIR = E21_ROOT / 'results'
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_self_tests() -> dict:
    log('=== Exp 0: Mathematical Self-Tests ===')
    rng = np.random.default_rng(12345)
    # 1. whiten_time exactness against dense T_n^{-1/2}
    Tn = np.eye(NT) + np.ones((NT, NT)) / PRE
    ev, V = np.linalg.eigh(Tn)
    Tn_mhalf = V @ np.diag(ev ** -0.5) @ V.T
    Tn_phalf = V @ np.diag(ev ** 0.5) @ V.T
    X = rng.standard_normal((10, NT))
    err_w = float(np.max(np.abs(whiten_time(X, PRE, False) - X @ Tn_mhalf)))
    err_iw = float(np.max(np.abs(whiten_time(whiten_time(X, PRE, False), PRE, True) - X)))
    assert err_w < 1e-13 and err_iw < 1e-13, f'whiten_time failed: {err_w}, {err_iw}'

    # 2. Edge temporal operator invariance under T_n^{1/2}: T_n^{1/2} L_t T_n^{1/2} == L_t
    yv_fake = rng.standard_normal((NT, 4)) * 0.01
    yv_fake[20:50] -= 0.25
    nu_t, V_t = build_edge_temporal_operator(yv_fake, PRE)
    Lt_rec = V_t @ np.diag(nu_t) @ V_t.T
    err_edge_inv = float(np.max(np.abs(Tn_phalf @ Lt_rec @ Tn_phalf - Lt_rec)))
    assert err_edge_inv < 1e-12, f'edge invariance failed: {err_edge_inv}'

    # 3. Verify audit hook blocks blind file access
    blocked = False
    try:
        open(E21_ROOT / 'events_r7_fake.npz', 'r')
    except PermissionError:
        blocked = True
    except FileNotFoundError:
        blocked = False
    assert blocked, 'Audit hook did NOT block forbidden filename!'

    out = dict(
        whiten_max_err=err_w,
        whiten_roundtrip_err=err_iw,
        edge_tn_invariance_err=err_edge_inv,
        blind_guard_active=blocked,
    )
    log(f'Self-tests PASSED: {out}')
    return out


def run_exp1_nl_port() -> dict:
    log('=== Exp 1: Strong Nonlinear Port (NL-Port vs Linear Q->V) ===')
    # 1A: Synthetic GFL + LVRT + Current-Circle Saturation
    gfl_res = synthetic_gfl_lvrt_benchmark()
    log(f"Synthetic GFL-LVRT: Linear Deep R2={gfl_res['r2_lin_deep']:.4f} (RMSE={gfl_res['rmse_lin_deep']:.5f}) "
        f"-> NL-Port Deep R2={gfl_res['r2_nl_deep']:.4f} (RMSE={gfl_res['rmse_nl_deep']:.5f}), "
        f"Index-1 max_pivot={gfl_res['index1_audit']['max_pivot']:.3f}")

    # 1B: Real ANDES D_deep generator port cross-source holdout (IEEE 14 & 39)
    andes_rows = []
    for n in (14, 39):
        st, d = load_dev_full('D_deep', n)
        bus_ids = [int(b) for b in st['bus_ids']]
        gen_buses = [int(b) for b in st['gen_bus']]
        sources = np.array(d['source_bus'], dtype=int)
        uniq_src = sorted(set(sources.tolist()))
        # Split unseen fault sources into 2 disjoint folds
        fold_map = {s: idx % 2 for idx, s in enumerate(uniq_src)}
        fold_id = np.array([fold_map[int(s)] for s in sources])

        V = d['V'][:, :PRE + NT, :]
        A = np.unwrap(d['theta'][:, :PRE + NT, :], axis=1)
        Qg = d['Qg'][:, :PRE + NT, :]

        # Pick generators with meaningful voltage dip (>0.08 pu) across D_deep
        for gi, gb in enumerate(gen_buses):
            bi = bus_ids.index(gb)
            dV = V[:, PRE:, bi] - V[:, :PRE, bi].mean(axis=1, keepdims=True)
            dA = A[:, PRE:, bi] - A[:, :PRE, bi].mean(axis=1, keepdims=True)
            dQ = Qg[:, PRE:, gi] - Qg[:, :PRE, gi].mean(axis=1, keepdims=True)
            max_dip = float(np.max(-dV))
            if max_dip < 0.06:
                continue

            # 2-fold cross-source out-of-sample evaluation (test sources NEVER seen in fit!)
            preds_lin = np.zeros_like(dV)
            preds_nl = np.zeros_like(dV)
            pivots = []
            for f in (0, 1):
                tr = fold_id != f
                te = fold_id == f
                # Add realistic offline PMU noise (0.1% V, 0.4% Q) to training recordings
                rng = np.random.default_rng([20261201, n, gb, f])
                dQ_tr = dQ[tr] + rng.normal(0.0, 0.004, dQ[tr].shape)
                dA_tr = dA[tr] + rng.normal(0.0, 0.001, dA[tr].shape)
                dV_tr = dV[tr] + rng.normal(0.0, 0.001, dV[tr].shape)

                m_lin = LinearQVPort(0.02).fit(dQ_tr, dA_tr, dV_tr, max_nfev=100)
                m_nl = LureNonlinearQVPort(0.02).fit(dQ_tr, dA_tr, dV_tr, max_nfev=140)
                preds_lin[te] = m_lin.predict(dQ[te], dA[te])
                preds_nl[te] = m_nl.predict(dQ[te], dA[te])
                pivots.append(m_nl.audit_index1(dQ[te], dV[te])['max_pivot'])

            r2_l = r2_score(dV, preds_lin)
            r2_n = r2_score(dV, preds_nl)
            rmse_l = float(np.sqrt(np.mean((dV - preds_lin) ** 2)))
            rmse_n = float(np.sqrt(np.mean((dV - preds_nl) ** 2)))
            rel_pct = 100.0 * (rmse_n / max(rmse_l, 1e-12) - 1.0)
            row = dict(
                grid=n, gen_bus=gb, max_dip=max_dip,
                r2_lin=r2_l, r2_nl=r2_n,
                rmse_lin=rmse_l, rmse_nl=rmse_n, rel_rmse_pct=rel_pct,
                max_schur_pivot=float(max(pivots)),
            )
            andes_rows.append(row)
            log(f'  ANDES D_deep IEEE-{n} GenBus {gb:2d} (dip={max_dip:.3f}): '
                f'R2 {r2_l:.4f} -> {r2_n:.4f} | RMSE {rmse_l:.5f} -> {rmse_n:.5f} ({rel_pct:+.1f}%) | '
                f'pivot<={max(pivots):.3f}')

    out = dict(synthetic_gfl_lvrt=gfl_res, andes_d_deep_ports=andes_rows)
    save_json('results/exp1_nl_port.json', out)
    return out


def predict_batch_linear(est, yv, ya):
    e, r, t, k = yv.shape
    out = est.predict(yv.reshape(e * r, t, k), ya.reshape(e * r, t, k))
    return out.reshape(e, r, t, -1)


def compute_metrics(pred_v: np.ndarray, truth: np.ndarray, ui: np.ndarray):
    e = pred_v[:, :, :, ui] - truth[:, None, :, ui]
    ee = np.moveaxis(e, 2, 3).reshape(e.shape[0], -1, NT)
    low = low12_rows(ee).mean(axis=1)
    mse = np.mean(e ** 2, axis=(1, 2, 3))
    return mse, low


def eval_models_on_placement(data: dict, si: np.ndarray,
                             include_full_stgw: bool = True,
                             include_cal: bool = True) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Evaluate BB, CalBG, PAL, LSE, 3D-STGW(Port), and optionally 3D-STGW(Full-IRLS)
    for one placement si across all events in `data`.
    Returns {model_name: (per_event_mse, per_event_low12_mse)}.
    """
    si = np.asarray(si, dtype=int)
    n = data['n']
    ne = len(data['depth'])
    ui = np.setdiff1d(np.arange(n), si)
    graph = linear.graph_operator(data['st'], si)

    models = ['BB', 'LSE', 'PAL', 'STGW_Port']
    if include_cal:
        models.append('CalBG')
    if include_full_stgw:
        models.append('STGW_Full')
    res_mse = {m: np.zeros(ne, dtype=float) for m in models}
    res_low = {m: np.zeros(ne, dtype=float) for m in models}
    gate_stats = dict(total=0, gated_off=0, fallback=0)

    yv_all, ya_all, truth = data['yv'], data['ya'], data['truth']
    for g in data['groups']:
        idx = g['idx']
        yv = yv_all[idx][:, :, :, si]
        ya = ya_all[idx][:, :, :, si]
        est_bb = linear.LinearEstimator(g['X'], si)
        bb = predict_batch_linear(est_bb, yv, ya)
        lse = np.einsum('erts,ns->ertn', yv, graph)

        e, r, t, _ = bb.shape
        flat_b = bb.reshape(e * r, t, -1)
        flat_yv = yv.reshape(e * r, t, -1)
        flat_ya = ya.reshape(e * r, t, -1)

        # Frozen PAL
        pal_model = PAL(g['space'], si)
        pal_out, rec_p = pal_model.predict(flat_b, flat_yv, flat_ya, g['cfg'])
        if rec_p.get('fallback'):
            pal_v = np.empty((e, r, t, n))
            for j in range(e):
                pal_v[j], _ = pal_model.predict(bb[j], yv[j], ya[j], g['cfg'])
        else:
            pal_v = pal_out.reshape(e, r, t, n)

        # E21 3D-STGW (Port exact-KCL harmonic wavefield)
        stgw_port = Wave3DPortSTGW(
            g['space'], data['st'], si,
            lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
            eps0=0.08, beta_theta=0.35, z_eb=1.8, bb_edf=est_bb.edf,
        )
        sp_out, sp_recs = stgw_port.predict(flat_b, flat_yv, flat_ya, gate=True)
        sp_v = sp_out.reshape(e, r, t, n)
        for rr in sp_recs:
            gate_stats['total'] += 1
            gate_stats['gated_off'] += int(rr.get('gated_off', False))
            gate_stats['fallback'] += int(rr.get('fallback', False))

        packed = {
            'BB': bb[..., :n],
            'LSE': lse,
            'PAL': pal_v,
            'STGW_Port': sp_v,
        }
        if include_cal and g['Xcal'] is not None:
            cal = predict_batch_linear(linear.LinearEstimator(g['Xcal'], si), yv, ya)
            packed['CalBG'] = cal[..., :n]
        if include_full_stgw:
            stgw_full = Wave3DFullSTGW(
                g['space'], data['st'], si,
                lam0=0.35, alpha_t=18.0, mu_kcl=50.0, lam_src=0.12,
                irls_steps=2, eps0=0.08, z_eb=1.8, bb_edf=est_bb.edf,
            )
            sf_out, _ = stgw_full.predict(flat_b, flat_yv, flat_ya, gate=True)
            packed['STGW_Full'] = sf_out.reshape(e, r, t, n)

        for m, pred in packed.items():
            mse, low = compute_metrics(pred, truth[idx], ui)
            res_mse[m][idx] = mse
            res_low[m][idx] = low

    return res_mse, res_low, gate_stats


def run_exp2_t15_kscan(n: int, n_seeds: int = 10) -> dict:
    """Exact T15-parity PMU count k-scan on transfer dev sets (D_mis + D_deep) + R4 check."""
    log(f'=== Exp 2: T15-Parity k-Scan on IEEE-{n} (seeds={n_seeds}) ===')
    ks = [2, 3, 4, 5, 6, 7, 8] if n == 14 else [10, 15, 20, 25, 35, 45, 60]
    include_full = (n == 14)  # 2n=236 full-space IRLS is heavier for 70 placements on 118; run Full on 14 & core 118

    cohorts = {c: prepare_t15_cohort(c, n, build_cal=True) for c in ('R4', 'D_mis', 'D_deep')}

    # Build exact T15 random nested permutations: seeds [20261215, n, 0..n_seeds-1]
    rand_perms = []
    for s in range(n_seeds):
        rng = np.random.default_rng([20261215, n, s])
        rand_perms.append(rng.permutation(n).tolist())

    # Q-DEIM Wave-Antinode (Peak/Trough) static placement (zero event data!)
    deim_order = q_deim_wave_placement(cohorts['R4']['st'], op=0, k_max=max(ks))
    log(f'IEEE-{n} Q-DEIM Wave-Antinode first 10 bus indices: {deim_order[:10]}')

    # Collect per-placement pooled RMSE on transfer = D_mis + D_deep
    transfer_bands = cohorts['D_mis']['bands'] + cohorts['D_deep']['bands']
    band_masks = {'ALL': np.ones(len(transfer_bands), dtype=bool)}
    for b in BANDS:
        band_masks[b] = np.array([x == b for x in transfer_bands], dtype=bool)

    models = ['BB', 'CalBG', 'PAL', 'LSE', 'STGW_Port'] + (['STGW_Full'] if include_full else [])
    summary_rand = []
    summary_deim = []

    for k in ks:
        t0 = time.perf_counter()
        # Random seeds
        seed_rmses = {b: {m: [] for m in models} for b in band_masks}
        for s in range(n_seeds):
            si = np.array(rand_perms[s][:k], dtype=int)
            m_dmis, _, _ = eval_models_on_placement(cohorts['D_mis'], si, include_full_stgw=include_full)
            m_ddeep, _, _ = eval_models_on_placement(cohorts['D_deep'], si, include_full_stgw=include_full)
            for m in models:
                comb = np.concatenate([m_dmis[m], m_ddeep[m]])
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
            if include_full:
                row['STGW_Full_vs_BB_pct'] = 100.0 * (med['STGW_Full'] / med['BB'] - 1.0)
                row['STGW_Full_vs_LSE_pct'] = 100.0 * (med['STGW_Full'] / med['LSE'] - 1.0)
            summary_rand.append(row)

        # Q-DEIM Wave-Antinode placement
        si_d = np.array(deim_order[:k], dtype=int)
        md_dmis, _, _ = eval_models_on_placement(cohorts['D_mis'], si_d, include_full_stgw=include_full)
        md_ddeep, _, _ = eval_models_on_placement(cohorts['D_deep'], si_d, include_full_stgw=include_full)
        for b in ('ALL', 'Mild', 'Moderate', 'Transition', 'Fault'):
            if not np.any(band_masks[b]):
                continue
            vals = {}
            for m in models:
                comb = np.concatenate([md_dmis[m], md_ddeep[m]])
                vals[m] = float(np.sqrt(np.mean(comb[band_masks[b]])))
            row = dict(grid=n, placement='Q_DEIM_wave', k=k, band=b, **vals)
            row['STGW_Port_vs_BB_pct'] = 100.0 * (vals['STGW_Port'] / vals['BB'] - 1.0)
            row['STGW_Port_vs_LSE_pct'] = 100.0 * (vals['STGW_Port'] / vals['LSE'] - 1.0)
            summary_deim.append(row)

        f_row = [r for r in summary_rand if r['k'] == k and r['band'] == 'Fault'][0]
        m_row = [r for r in summary_rand if r['k'] == k and r['band'] == 'Mild'][0]
        df_row = [r for r in summary_deim if r['k'] == k and r['band'] == 'Fault'][0]
        log(f'  IEEE-{n} k={k:2d} ({time.perf_counter()-t0:.1f}s) | '
            f'Fault[Rand]: BB={f_row["BB"]:.5f} LSE={f_row["LSE"]:.5f} '
            f'STGW_Port={f_row["STGW_Port"]:.5f} ({f_row["STGW_Port_vs_BB_pct"]:+.1f}% vs BB, '
            f'{f_row["STGW_Port_vs_LSE_pct"]:+.1f}% vs LSE) | '
            f'Mild[Rand]: STGW_Port vs BB {m_row["STGW_Port_vs_BB_pct"]:+.2f}% | '
            f'Fault[DEIM]: STGW_Port={df_row["STGW_Port"]:.5f}')

    out = dict(
        grid=n, ks=ks, deim_order=deim_order,
        random_median=summary_rand, q_deim=summary_deim,
    )
    save_json(f'results/exp2_kscan_{n}.json', out)
    return out


def run_exp3_core_ablation() -> dict:
    """Core-PMU ablation across IEEE 14, 39, 118 on R4, D_mis, D_deep."""
    log('=== Exp 3: Core-PMU Component Ablation (IEEE 14 / 39 / 118) ===')
    all_rows = []
    for n in (14, 39, 118):
        for cohort in ('R4', 'D_mis', 'D_deep'):
            data = prepare_t15_cohort(cohort, n, build_cal=True)
            si = data['core']
            ui = np.setdiff1d(np.arange(n), si)
            graph = linear.graph_operator(data['st'], si)

            ne = len(data['depth'])
            variants = ['BB', 'CalBG', 'LSE', 'PAL', 'STGW_NoTime', 'STGW_NoGate', 'STGW_Port', 'STGW_Full']
            mses = {v: np.zeros(ne) for v in variants}

            for g in data['groups']:
                idx = g['idx']
                yv = data['yv'][idx][:, :, :, si]
                ya = data['ya'][idx][:, :, :, si]
                est_bb = linear.LinearEstimator(g['X'], si)
                bb = predict_batch_linear(est_bb, yv, ya)
                cal = predict_batch_linear(linear.LinearEstimator(g['Xcal'], si), yv, ya)
                lse = np.einsum('erts,ns->ertn', yv, graph)
                e, r, t, _ = bb.shape
                fb, fyv, fya = bb.reshape(e * r, t, -1), yv.reshape(e * r, t, -1), ya.reshape(e * r, t, -1)

                pal_m = PAL(g['space'], si)
                po, pr = pal_m.predict(fb, fyv, fya, g['cfg'])
                if pr.get('fallback'):
                    pv = np.empty((e, r, t, n))
                    for j in range(e):
                        pv[j], _ = pal_m.predict(bb[j], yv[j], ya[j], g['cfg'])
                else:
                    pv = po.reshape(e, r, t, n)

                # Ablation 1: Static residual (alpha_t = 0, alpha_disp = 0)
                st_notime = Wave3DPortSTGW(
                    g['space'], data['st'], si,
                    lam0=0.35, alpha_t=0.0, alpha_disp=0.0, eps0=0.08, beta_theta=0.35,
                    z_eb=1.8, bb_edf=est_bb.edf,
                )
                nt_v = st_notime.predict(fb, fyv, fya, gate=True)[0].reshape(e, r, t, n)

                # Ablation 2: 3D-STGW without Empirical-Bayes gate
                st_main = Wave3DPortSTGW(
                    g['space'], data['st'], si,
                    lam0=0.35, alpha_t=18.0, alpha_disp=4.0, eps0=0.08, beta_theta=0.35,
                    z_eb=1.8, bb_edf=est_bb.edf,
                )
                ng_v = st_main.predict(fb, fyv, fya, gate=False)[0].reshape(e, r, t, n)
                sp_v = st_main.predict(fb, fyv, fya, gate=True)[0].reshape(e, r, t, n)

                # Full Soft-KCL + Sparse Wave-Source IRLS
                st_full = Wave3DFullSTGW(
                    g['space'], data['st'], si,
                    lam0=0.35, alpha_t=18.0, mu_kcl=50.0, lam_src=0.12,
                    irls_steps=2, eps0=0.08, z_eb=1.8, bb_edf=est_bb.edf,
                )
                sf_v = st_full.predict(fb, fyv, fya, gate=True)[0].reshape(e, r, t, n)

                packed = dict(
                    BB=bb[..., :n], CalBG=cal[..., :n], LSE=lse, PAL=pv,
                    STGW_NoTime=nt_v, STGW_NoGate=ng_v, STGW_Port=sp_v, STGW_Full=sf_v,
                )
                for v, pred in packed.items():
                    mses[v][idx] = compute_metrics(pred, data['truth'][idx], ui)[0]

            for b in ('ALL', 'Mild', 'Moderate', 'Transition', 'Fault'):
                mask = np.ones(ne, dtype=bool) if b == 'ALL' else np.array([x == b for x in data['bands']])
                if not np.any(mask):
                    continue
                rmses = {v: float(np.sqrt(np.mean(mses[v][mask]))) for v in variants}
                row = dict(grid=n, cohort=cohort, band=b, n_events=int(np.sum(mask)), **rmses)
                row['STGW_Port_vs_BB_pct'] = 100.0 * (rmses['STGW_Port'] / rmses['BB'] - 1.0)
                row['STGW_Port_vs_LSE_pct'] = 100.0 * (rmses['STGW_Port'] / rmses['LSE'] - 1.0)
                row['STGW_Full_vs_BB_pct'] = 100.0 * (rmses['STGW_Full'] / rmses['BB'] - 1.0)
                row['STGW_Full_vs_LSE_pct'] = 100.0 * (rmses['STGW_Full'] / rmses['LSE'] - 1.0)
                all_rows.append(row)
                if b in ('Fault', 'Mild', 'Moderate') and (cohort == 'D_deep' or cohort == 'R4'):
                    log(f'  Core IEEE-{n:3d} {cohort:6s} {b:8s} (n={int(np.sum(mask)):2d}): '
                        f'BB={rmses["BB"]:.5f} LSE={rmses["LSE"]:.5f} PAL={rmses["PAL"]:.5f} '
                        f'NoTime={rmses["STGW_NoTime"]:.5f} Port={rmses["STGW_Port"]:.5f} ({row["STGW_Port_vs_BB_pct"]:+.1f}%/BB, {row["STGW_Port_vs_LSE_pct"]:+.1f}%/LSE) '
                        f'Full={rmses["STGW_Full"]:.5f} ({row["STGW_Full_vs_LSE_pct"]:+.1f}%/LSE)')

    save_json('results/exp3_core_ablation.json', all_rows)
    return all_rows


def main():
    t_start = time.perf_counter()
    res = {}
    res['exp0'] = run_self_tests()
    res['exp1'] = run_exp1_nl_port()
    res['exp3'] = run_exp3_core_ablation()
    res['exp2_14'] = run_exp2_t15_kscan(14, n_seeds=10)
    res['exp2_118'] = run_exp2_t15_kscan(118, n_seeds=10)
    log(f'ALL E21 experiments completed in {time.perf_counter() - t_start:.1f}s.')


if __name__ == '__main__':
    main()
