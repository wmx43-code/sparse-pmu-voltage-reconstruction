"""E21 v2 Verification:
  Part A: Tightened EB Gate v2 across IEEE 14 / 39 / 118 (fix 118 R4 Moderate)
  Part B: Hub-Weighted Q-DEIM vs Unweighted Q-DEIM vs Random Median (IEEE 14 & 118)
  Part C: End-to-End Closed-Loop Lur'e-NLPort Embedded AC Replay + 3D-STGW (IEEE 14 D_deep)
  Part D: Real Closed-Loop ANDES IEEE 39-IBR30 Dev Set (2 GFL + 1 GFM + 7 SG; op=0 & op=1 collapse!)
  Part E: Export real IEEE 14 / 39 / IBR30 trajectories for interactive 3D wave visualizer
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.linalg import eigh

from e21_common import (
    E21_ROOT, IBR_DEV_FILE, PRE, NT, BANDS, linear, PAL, PortSpace,
    log, load_dev_full, prepare_t15_cohort, low12_rows, save_json,
)
from e21_nl_port import LinearQVPort, LureNonlinearQVPort, r2_score
from e21_nl_replay import (
    GaugeInvariantPPort, ClosedLoopNLPortReplay, fit_closed_loop_nl_replay,
    filter_closed_loop_stable_ports,
)
from e21_wave3d import (
    Wave3DPortSTGW, Wave3DFullSTGW, q_deim_wave_placement, normalized_graph_laplacian,
)
from e21_run_all import predict_batch_linear, compute_metrics, eval_models_on_placement

RES_DIR = E21_ROOT / 'results'
RES_DIR.mkdir(parents=True, exist_ok=True)


def part_a_tightened_gate():
    log('=== Part A: Tightened EB Gate v2 Core-PMU Check (14 / 39 / 118) ===')
    rows = []
    for n in (14, 39, 118):
        for cohort in ('R4', 'D_mis', 'D_deep'):
            data = prepare_t15_cohort(cohort, n, build_cal=False)
            si = data['core']
            ui = np.setdiff1d(np.arange(n), si)
            graph = linear.graph_operator(data['st'], si)
            ne = len(data['depth'])
            mses = {k: np.zeros(ne) for k in ('BB', 'LSE', 'STGW_Port', 'STGW_Full')}
            for g in data['groups']:
                idx = g['idx']
                yv = data['yv'][idx][:, :, :, si]
                ya = data['ya'][idx][:, :, :, si]
                est_bb = linear.LinearEstimator(g['X'], si)
                bb = predict_batch_linear(est_bb, yv, ya)
                lse = np.einsum('erts,ns->ertn', yv, graph)
                e, r, t, _ = bb.shape
                fb, fyv, fya = bb.reshape(e * r, t, -1), yv.reshape(e * r, t, -1), ya.reshape(e * r, t, -1)

                sp = Wave3DPortSTGW(
                    g['space'], data['st'], si,
                    lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
                    eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=est_bb.edf,
                )
                sf = Wave3DFullSTGW(
                    g['space'], data['st'], si,
                    lam0=0.35, alpha_t=18.0, mu_kcl=50.0, lam_src=0.12,
                    irls_steps=2, eps0=0.08, z_eb=2.0, bb_edf=est_bb.edf,
                )
                packed = dict(
                    BB=bb[..., :n], LSE=lse,
                    STGW_Port=sp.predict(fb, fyv, fya, gate=True)[0].reshape(e, r, t, n),
                    STGW_Full=sf.predict(fb, fyv, fya, gate=True)[0].reshape(e, r, t, n),
                )
                for k, pred in packed.items():
                    mses[k][idx] = compute_metrics(pred, data['truth'][idx], ui)[0]

            for b in ('Mild', 'Moderate', 'Transition', 'Fault'):
                mask = np.array([x == b for x in data['bands']])
                if not np.any(mask):
                    continue
                rm = {k: float(np.sqrt(np.mean(mses[k][mask]))) for k in mses}
                rdict = dict(
                    grid=n, cohort=cohort, band=b, n_events=int(np.sum(mask)), **rm,
                    port_vs_bb=100.0 * (rm['STGW_Port'] / rm['BB'] - 1.0),
                    port_vs_lse=100.0 * (rm['STGW_Port'] / rm['LSE'] - 1.0),
                    full_vs_bb=100.0 * (rm['STGW_Full'] / rm['BB'] - 1.0),
                    full_vs_lse=100.0 * (rm['STGW_Full'] / rm['LSE'] - 1.0),
                )
                rows.append(rdict)
                log(f"  v2 Core IEEE-{n:3d} {cohort:6s} {b:10s} (n={int(np.sum(mask)):2d}): "
                    f"BB={rm['BB']:.5f} LSE={rm['LSE']:.5f} "
                    f"Port={rm['STGW_Port']:.5f} ({rdict['port_vs_bb']:+.2f}%/BB, {rdict['port_vs_lse']:+.1f}%/LSE) "
                    f"Full={rm['STGW_Full']:.5f} ({rdict['full_vs_bb']:+.2f}%/BB)")
    save_json('results/v2_part_a_tightened_gate.json', rows)
    return rows


def part_b_weighted_qdeim():
    log('=== Part B: Hub-Weighted Q-DEIM vs Unweighted Q-DEIM vs Random Median ===')
    out = {}
    for n in (14, 118):
        ks = [2, 3, 4, 5, 6, 7, 8] if n == 14 else [10, 15, 20, 25, 35, 45, 60]
        dmis = prepare_t15_cohort('D_mis', n, build_cal=False)
        ddeep = prepare_t15_cohort('D_deep', n, build_cal=False)
        bands = dmis['bands'] + ddeep['bands']
        fmask = np.array([b == 'Fault' for b in bands])
        mmask = np.array([b == 'Mild' for b in bands])
        amask = np.ones(len(bands), dtype=bool)

        # Load prior random median from exp2_kscan_{n}.json for exact comparison
        prev = json.loads((RES_DIR / f'exp2_kscan_{n}.json').read_text(encoding='utf-8'))
        rand_f = {r['k']: r for r in prev['random_median'] if r['band'] == 'Fault'}
        unw_f = {r['k']: r for r in prev['q_deim'] if r['band'] == 'Fault'}

        w_order = q_deim_wave_placement(dmis['st'], op=0, k_max=max(ks), weighted=True)
        log(f'IEEE-{n} Hub-Weighted Q-DEIM first 10 indices: {w_order[:10]}')
        rows = []
        for k in ks:
            si = np.array(w_order[:k], dtype=int)
            m1, _, _ = eval_models_on_placement(dmis, si, include_full_stgw=False, include_cal=False)
            m2, _, _ = eval_models_on_placement(ddeep, si, include_full_stgw=False, include_cal=False)
            comb_stgw = np.concatenate([m1['STGW_Port'], m2['STGW_Port']])
            comb_bb = np.concatenate([m1['BB'], m2['BB']])
            comb_lse = np.concatenate([m1['LSE'], m2['LSE']])
            wf_stgw = float(np.sqrt(np.mean(comb_stgw[fmask])))
            wf_lse = float(np.sqrt(np.mean(comb_lse[fmask])))
            wm_stgw = float(np.sqrt(np.mean(comb_stgw[mmask])))
            wm_bb = float(np.sqrt(np.mean(comb_bb[mmask])))
            wa_stgw = float(np.sqrt(np.mean(comb_stgw[amask])))
            row = dict(
                grid=n, k=k,
                fault_rand_BB=rand_f[k]['BB'],
                fault_rand_LSE=rand_f[k]['LSE'],
                fault_rand_STGW=rand_f[k]['STGW_Port'],
                fault_unweighted_DEIM_STGW=unw_f[k]['STGW_Port'],
                fault_weighted_DEIM_STGW=wf_stgw,
                fault_weighted_DEIM_LSE=wf_lse,
                weighted_vs_rand_STGW_pct=100.0 * (wf_stgw / rand_f[k]['STGW_Port'] - 1.0),
                weighted_vs_rand_LSE_pct=100.0 * (wf_stgw / rand_f[k]['LSE'] - 1.0),
                mild_weighted_vs_BB_pct=100.0 * (wm_stgw / wm_bb - 1.0),
                all_weighted_STGW=wa_stgw,
            )
            rows.append(row)
            log(f"  IEEE-{n:3d} k={k:2d} Fault: RandLSE={rand_f[k]['LSE']:.5f} "
                f"RandSTGW={rand_f[k]['STGW_Port']:.5f} UnwDEIM={unw_f[k]['STGW_Port']:.5f} "
                f"WeightedDEIM={wf_stgw:.5f} ({row['weighted_vs_rand_STGW_pct']:+.1f}%/RandSTGW, "
                f"{row['weighted_vs_rand_LSE_pct']:+.1f}%/RandLSE)")
        out[str(n)] = dict(weighted_order=w_order, rows=rows)
    save_json('results/v2_part_b_weighted_qdeim.json', out)
    return out


def fit_ports_for_fold(st: dict, d_full: dict, tr_mask: np.ndarray,
                       gen_buses_to_fit: list[int], noise_tag: int,
                       nonlinear: bool = True) -> dict[int, dict]:
    """Fit offline P + Q->V ports on training events (disjoint sources!)."""
    bus_ids = [int(b) for b in st['bus_ids']]
    all_gens = [int(b) for b in st['gen_bus']]
    V = d_full['V'][tr_mask, :PRE + NT]
    A = np.unwrap(d_full['theta'][tr_mask, :PRE + NT], axis=1)
    Pg = d_full['Pg'][tr_mask, :PRE + NT]
    Qg = d_full['Qg'][tr_mask, :PRE + NT]
    ports = {}
    for gb in gen_buses_to_fit:
        gi = all_gens.index(gb)
        bi = bus_ids.index(gb)
        dV = V[:, PRE:, bi] - V[:, :PRE, bi].mean(axis=1, keepdims=True)
        dA = A[:, PRE:, bi] - A[:, :PRE, bi].mean(axis=1, keepdims=True)
        dP = Pg[:, PRE:, gi] - Pg[:, :PRE, gi].mean(axis=1, keepdims=True)
        dQ = Qg[:, PRE:, gi] - Qg[:, :PRE, gi].mean(axis=1, keepdims=True)
        # Add realistic offline PMU noise (0.1% V, 0.4% P/Q)
        rng = np.random.default_rng([20261202, noise_tag, gb])
        dV_n = dV + rng.normal(0.0, 0.001, dV.shape)
        dA_n = dA + rng.normal(0.0, 0.001, dA.shape)
        dP_n = dP + rng.normal(0.0, 0.004, dP.shape)
        dQ_n = dQ + rng.normal(0.0, 0.004, dQ.shape)
        p_port = GaugeInvariantPPort(0.02).fit(dV_n, dA_n, dP_n, max_nfev=90)
        if nonlinear:
            v_port = LureNonlinearQVPort(0.02).fit(dQ_n, dA_n, dV_n, excitation_v_thresh=0.04, max_nfev=120)
        else:
            v_port = LureNonlinearQVPort(0.02).fit(dQ_n, dA_n, dV_n, excitation_v_thresh=99.0, max_nfev=100)
        ports[gb] = {'P': p_port, 'V': v_port}
    return ports


def part_c_closedloop_nl_replay_ieee14():
    log('=== Part C: End-to-End Closed-Loop NL-Port AC Replay + 3D-STGW (IEEE-14 D_deep) ===')
    st, d_full = load_dev_full('D_deep', 14)
    data = prepare_t15_cohort('D_deep', 14, build_cal=False)
    si = data['core']
    ui = np.setdiff1d(np.arange(14), si)
    graph = linear.graph_operator(st, si)

    sources = np.array(d_full['source_bus'], dtype=int)
    uniq_src = sorted(set(sources.tolist()))
    fold_map = {s: i % 2 for i, s in enumerate(uniq_src)}
    fold_id = np.array([fold_map[int(s)] for s in sources])
    gen_buses = [int(b) for b in st['gen_bus']]

    # Fit 2-fold unseen-source ports (both linear-port and Lur'e NL-Port)
    ports_nl = {}
    ports_lin = {}
    for f in (0, 1):
        tr = fold_id != f
        raw_nl = fit_ports_for_fold(st, d_full, tr, gen_buses, noise_tag=140 + f, nonlinear=True)
        raw_lin = fit_ports_for_fold(st, d_full, tr, gen_buses, noise_tag=140 + f, nonlinear=False)
        ports_nl[f] = filter_closed_loop_stable_ports(st, int(d_full['op'][0]), int(sources[0]), raw_nl)
        ports_lin[f] = filter_closed_loop_stable_ports(st, int(d_full['op'][0]), int(sources[0]), raw_lin)
        log(f'  IEEE-14 fold {f} closed-loop stable NL-Ports: {sorted(ports_nl[f].keys())}, Lin-Ports: {sorted(ports_lin[f].keys())}')

    # Verify analytical Jacobian vs central finite difference on first replay
    rep_chk = ClosedLoopNLPortReplay(st, op=int(d_full['op'][0]), source_bus=int(sources[0]),
                                     nl_ports=ports_nl[int(fold_id[0])], substeps=4,
                                     nonlinear_ac=True, nonlinear_ports=True)
    fd_err = rep_chk.verify_jacobian_fd()
    log(f'  ClosedLoopNLPortReplay analytical vs FD Jacobian max_err = {fd_err:.3e}')
    assert fd_err < 1e-6, f'Jacobian mismatch: {fd_err}'

    ne = len(sources)
    # Run replica 0 on all 24 D_deep events (17 Fault + 6 Transition + 1 Moderate)
    preds = {m: np.zeros((ne, NT, 14)) for m in (
        'BB', 'LSE', 'LinPort_AC', 'NLPort_AC', 'BB_STGW', 'NLPort_STGW'
    )}
    by_ev_group = {}
    for g in data['groups']:
        for ev in g['idx']:
            by_ev_group[int(ev)] = g

    min_gy_smins = []
    nl_fallbacks = 0
    for i in range(ne):
        f = int(fold_id[i])
        op = int(d_full['op'][i])
        src = int(sources[i])
        yv = data['yv'][i, 0][:, si]  # (NT, k)
        ya = data['ya'][i, 0][:, si]
        g = by_ev_group[i]

        # Old BB baseline
        est_bb = linear.LinearEstimator(g['X'], si)
        bb_full = est_bb.predict(yv[None], ya[None])[0]  # (NT, 28)
        preds['BB'][i] = bb_full[:, :14]
        preds['LSE'][i] = yv @ graph.T

        # Linear-Port + Exact AC Replay
        rep_lin = ClosedLoopNLPortReplay(st, op, src, ports_lin[f], substeps=2,
                                         nonlinear_ac=True, nonlinear_ports=False)
        xlin_l = rep_lin.linear_basis()
        lin_ac_out, _ = fit_closed_loop_nl_replay(rep_lin, xlin_l, si, yv, ya, max_steps=4, fallback_out=bb_full)
        preds['LinPort_AC'][i] = lin_ac_out[:, :14]

        # Closed-Loop Lur'e-NLPort + Exact AC Replay
        rep_nl = ClosedLoopNLPortReplay(st, op, src, ports_nl[f], substeps=2,
                                        nonlinear_ac=True, nonlinear_ports=True)
        xlin_nl = rep_nl.linear_basis()
        nl_ac_out, nl_rec = fit_closed_loop_nl_replay(rep_nl, xlin_nl, si, yv, ya, max_steps=4, fallback_out=bb_full)
        preds['NLPort_AC'][i] = nl_ac_out[:, :14]
        min_gy_smins.append(nl_rec['min_gy_smin'])
        nl_fallbacks += int(nl_rec['fallback'])

        # 3D-STGW on BB vs 3D-STGW on Closed-Loop NL-Port-ACReplay
        stgw = Wave3DPortSTGW(
            g['space'], st, si,
            lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
            eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=est_bb.edf,
        )
        preds['BB_STGW'][i] = stgw.predict(bb_full[None], yv[None], ya[None], gate=True)[0][0]
        preds['NLPort_STGW'][i] = stgw.predict(nl_ac_out[None], yv[None], ya[None], gate=True)[0][0]

    fmask = np.array([b == 'Fault' for b in data['bands']])
    summary = {}
    for band_name, mask in [('Fault', fmask), ('ALL_Ddeep', np.ones(ne, dtype=bool))]:
        res = {}
        for m, arr in preds.items():
            err = arr[mask][:, :, ui] - data['truth'][mask][:, :, ui]
            res[m] = float(np.sqrt(np.mean(err ** 2)))
        summary[band_name] = res
        log(f"  IEEE-14 D_deep [{band_name}]: "
            f"BB={res['BB']:.5f} | LSE={res['LSE']:.5f} | "
            f"LinPort_AC={res['LinPort_AC']:.5f} ({100*(res['LinPort_AC']/res['BB']-1):+.1f}%/BB) | "
            f"NLPort_AC={res['NLPort_AC']:.5f} ({100*(res['NLPort_AC']/res['BB']-1):+.1f}%/BB) | "
            f"BB+STGW={res['BB_STGW']:.5f} ({100*(res['BB_STGW']/res['LSE']-1):+.1f}%/LSE) | "
            f"NLPort+STGW={res['NLPort_STGW']:.5f} ({100*(res['NLPort_STGW']/res['BB']-1):+.1f}%/BB, "
            f"{100*(res['NLPort_STGW']/res['LSE']-1):+.1f}%/LSE)")

    out = dict(
        jacobian_fd_max_err=fd_err,
        nl_fallbacks=nl_fallbacks,
        min_coupled_gy_smin=float(min(min_gy_smins)),
        summary=summary,
    )
    save_json('results/v2_part_c_closedloop_ieee14.json', out)
    return out, preds, data


def part_d_real_andes_ibr30():
    log('=== Part D: Real Closed-Loop ANDES IEEE 39-IBR30 Dev Set (2 GFL + 1 GFM + 7 SG) ===')
    st_r4, _ = load_dev_full('R4', 39)
    with np.load(IBR_DEV_FILE, allow_pickle=False) as z:
        d_ibr = {k: z[k] for k in z.files}

    bus_ids = [int(b) for b in st_r4['bus_ids']]
    gen_buses = [int(b) for b in st_r4['gen_bus']]
    si = np.array([bus_ids.index(int(b)) for b in st_r4['pmu']], dtype=int)
    ui = np.setdiff1d(np.arange(39), si)
    graph = linear.graph_operator(st_r4, si)

    dev_types = {b: ('GFL' if b in (32, 34) else ('GFM' if b == 37 else 'SG')) for b in gen_buses}
    ne = len(d_ibr['op'])
    truth = np.empty((ne, NT, 39))
    truth_a = np.empty((ne, NT, 39))
    yv = np.empty((ne, NT, len(si)))
    ya = np.empty((ne, NT, len(si)))
    for i in range(ne):
        rng = np.random.default_rng([20261203, 39, i])
        z_n = rng.standard_normal((PRE + NT, 2 * len(si)))
        z_n = z_n[PRE:] - z_n[:PRE].mean(0, keepdims=True)
        v = d_ibr['V'][i, :PRE + NT]
        a = np.unwrap(d_ibr['theta'][i, :PRE + NT], axis=0)
        truth[i] = v[PRE:] - v[:PRE].mean(0)
        truth_a[i] = a[PRE:] - a[:PRE].mean(0)
        yv[i] = truth[i][:, si] + z_n[:, :len(si)] * 0.01
        ya[i] = truth_a[i][:, si] + z_n[:, len(si):] * 0.003

    op0_mask = (d_ibr['op'] == 0)
    op1_mask = (d_ibr['op'] == 1)

    # D1: Port-level 2-fold UNSEEN-SOURCE holdout on op=0 (stable fault/transition, 0.09-0.20 pu)
    op0_idx = np.flatnonzero(op0_mask)
    srcs_op0 = d_ibr['source_bus'][op0_idx]
    uniq_s0 = sorted(set(srcs_op0.tolist()))
    fmap0 = {s: idx % 2 for idx, s in enumerate(uniq_s0)}
    fid0 = np.array([fmap0[int(s)] for s in srcs_op0])

    port_rows = []
    ports_nl_op0 = {0: {}, 1: {}}
    for gi, gb in enumerate(gen_buses):
        bi = bus_ids.index(gb)
        V0_seg = d_ibr['V'][op0_idx, :PRE + NT, bi]
        A0_seg = np.unwrap(d_ibr['theta'][op0_idx, :PRE + NT, bi], axis=1)
        P0_seg = d_ibr['Pg'][op0_idx, :PRE + NT, gi]
        Q0_seg = d_ibr['Qg'][op0_idx, :PRE + NT, gi]
        dV = V0_seg[:, PRE:] - V0_seg[:, :PRE].mean(axis=1, keepdims=True)
        dA = A0_seg[:, PRE:] - A0_seg[:, :PRE].mean(axis=1, keepdims=True)
        dP = P0_seg[:, PRE:] - P0_seg[:, :PRE].mean(axis=1, keepdims=True)
        dQ = Q0_seg[:, PRE:] - Q0_seg[:, :PRE].mean(axis=1, keepdims=True)

        pred_l = np.zeros_like(dV)
        pred_n = np.zeros_like(dV)
        pivs = []
        for f in (0, 1):
            tr = fid0 != f
            te = fid0 == f
            rng = np.random.default_rng([20261204, gb, f])
            dVn = dV[tr] + rng.normal(0.0, 0.001, dV[tr].shape)
            dAn = dA[tr] + rng.normal(0.0, 0.001, dA[tr].shape)
            dPn = dP[tr] + rng.normal(0.0, 0.004, dP[tr].shape)
            dQn = dQ[tr] + rng.normal(0.0, 0.004, dQ[tr].shape)

            ml = LinearQVPort(0.02).fit(dQn, dAn, dVn, max_nfev=120)
            mn = LureNonlinearQVPort(0.02).fit(dQn, dAn, dVn, excitation_v_thresh=0.03, max_nfev=160)
            mp = GaugeInvariantPPort(0.02).fit(dVn, dAn, dPn, max_nfev=100)
            pred_l[te] = ml.predict(dQ[te], dA[te])
            pred_n[te] = mn.predict(dQ[te], dA[te])
            pivs.append(mn.audit_index1(dQ[te], dV[te])['max_pivot'])
            ports_nl_op0[f][gb] = {'P': mp, 'V': mn}

        r2l = r2_score(dV, pred_l)
        r2n = r2_score(dV, pred_n)
        rml = float(np.sqrt(np.mean((dV - pred_l) ** 2)))
        rmn = float(np.sqrt(np.mean((dV - pred_n) ** 2)))
        prow = dict(
            gen_bus=gb, device=dev_types[gb], max_dip=float(np.max(-dV)),
            r2_lin=r2l, r2_nl=r2n, rmse_lin=rml, rmse_nl=rmn,
            rel_rmse_pct=100.0 * (rmn / max(rml, 1e-12) - 1.0),
            max_pivot=float(max(pivs)),
        )
        port_rows.append(prow)
        log(f"  IBR30 op=0 {dev_types[gb]:3s} Bus {gb:2d} (dip={prow['max_dip']:.3f}): "
            f"R2 {r2l:.4f} -> {r2n:.4f} | RMSE {rml:.5f} -> {rmn:.5f} ({prow['rel_rmse_pct']:+.1f}%)")

    # D2: Full-Grid Closed-Loop Reconstruction on BOTH op=0 (fault) AND op=1 (voltage collapse!)
    # Use the existing R4-frozen synchronous BB descriptor (same mismatch rule as T14!)
    import t6_common, t4_common
    grids = {op: t6_common.s1.operating_grid(st_r4, op)[0] for op in (0, 1)}

    preds = {m: np.zeros((ne, NT, 39)) for m in (
        'BB_Sync', 'LSE', 'PAL', 'NLPort_AC', 'BB_STGW_Port', 'NLPort_STGW_Port', 'BB_STGW_Full'
    )}
    for i in range(ne):
        op = int(d_ibr['op'][i])
        src = int(d_ibr['source_bus'][i])
        ib = bus_ids.index(src)
        h = t6_common.hybrid('R4', 39, 0, op, cal=False)
        sol = t6_common.s1.dp.trapezoid_solver(h, 0.005)
        Xbb = t4_common.build_basis(h, sol, grids[op], ib, 39)
        est_bb = linear.LinearEstimator(Xbb, si)
        bb_full = est_bb.predict(yv[i:i+1], ya[i:i+1])[0]
        preds['BB_Sync'][i] = bb_full[:, :39]
        preds['LSE'][i] = yv[i] @ graph.T

        space = PortSpace(st_r4, op, src)
        pal_out, _ = PAL(space, si).predict(bb_full[None], yv[i:i+1], ya[i:i+1], (1.0, 12))
        preds['PAL'][i] = pal_out[0]

        stgw_p = Wave3DPortSTGW(
            space, st_r4, si,
            lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
            eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=est_bb.edf,
        )
        stgw_f = Wave3DFullSTGW(
            space, st_r4, si,
            lam0=0.35, alpha_t=18.0, mu_kcl=50.0, lam_src=0.12,
            irls_steps=2, eps0=0.08, z_eb=2.0, bb_edf=est_bb.edf,
        )
        preds['BB_STGW_Port'][i] = stgw_p.predict(bb_full[None], yv[i:i+1], ya[i:i+1], gate=True)[0][0]
        preds['BB_STGW_Full'][i] = stgw_f.predict(bb_full[None], yv[i:i+1], ya[i:i+1], gate=True)[0][0]

        # Closed-loop NL-Port AC replay on op=0 (using unseen-source fitted IBR+SG NL-Ports!)
        if op == 0:
            f = fmap0[src]
            # Keep only ports with positive validation R2 (safety gate matching paper!)
            good_ports = {gb: ports_nl_op0[f][gb] for gb in gen_buses
                          if [r for r in port_rows if r['gen_bus'] == gb][0]['r2_nl'] >= 0.5}
            rep_ibr = ClosedLoopNLPortReplay(st_r4, op, src, good_ports, substeps=2,
                                             nonlinear_ac=True, nonlinear_ports=True)
            xlin_ibr = rep_ibr.linear_basis()
            nl_out, _ = fit_closed_loop_nl_replay(rep_ibr, xlin_ibr, si, yv[i], ya[i], max_steps=4)
            preds['NLPort_AC'][i] = nl_out[:, :39]
            preds['NLPort_STGW_Port'][i] = stgw_p.predict(nl_out[None], yv[i:i+1], ya[i:i+1], gate=True)[0][0]
        else:
            # op=1 is full 1.05 pu collapse; NLPort_AC falls back to BB_Sync + 3D-STGW
            preds['NLPort_AC'][i] = preds['BB_Sync'][i]
            preds['NLPort_STGW_Port'][i] = preds['BB_STGW_Port'][i]

    grid_summary = {}
    for label, mask in [('op0_stable_fault_12ev', op0_mask), ('op1_voltage_collapse_12ev', op1_mask), ('ALL_24ev', np.ones(ne, dtype=bool))]:
        res = {}
        for m, arr in preds.items():
            err = arr[mask][:, :, ui] - truth[mask][:, :, ui]
            res[m] = float(np.sqrt(np.mean(err ** 2)))
        grid_summary[label] = res
        log(f"  IBR30 [{label}]: "
            f"BB={res['BB_Sync']:.5f} | LSE={res['LSE']:.5f} | PAL={res['PAL']:.5f} | "
            f"NLPort_AC={res['NLPort_AC']:.5f} | "
            f"BB+STGW_Port={res['BB_STGW_Port']:.5f} ({100*(res['BB_STGW_Port']/res['LSE']-1):+.1f}%/LSE) | "
            f"NLPort+STGW={res['NLPort_STGW_Port']:.5f} ({100*(res['NLPort_STGW_Port']/res['LSE']-1):+.1f}%/LSE) | "
            f"Full_IRLS={res['BB_STGW_Full']:.5f} ({100*(res['BB_STGW_Full']/res['LSE']-1):+.1f}%/LSE)")

    out = dict(port_level_op0=port_rows, grid_level=grid_summary)
    save_json('results/v2_part_d_real_ibr30.json', out)
    return out, preds, truth, d_ibr, st_r4


def build_spectral_2d_coords(st: dict) -> np.ndarray:
    """Compute electrical Fiedler spectral 2D coordinates (u2, u3) normalized to [-1, 1]^2."""
    Lb = normalized_graph_laplacian(st)
    ev, U = eigh(Lb)
    # Use 2nd and 3rd smallest non-constant eigenvectors
    xy = U[:, [1, 2]].copy()
    for c in (0, 1):
        span = max(float(np.max(xy[:, c]) - np.min(xy[:, c])), 1e-8)
        xy[:, c] = 2.0 * (xy[:, c] - np.min(xy[:, c])) / span - 1.0
    # Slight repulsion if two buses overlap closely in spectral coordinates
    n = len(xy)
    for _ in range(15):
        for i in range(n):
            for j in range(i + 1, n):
                d = xy[i] - xy[j]
                dist = float(np.hypot(d[0], d[1]))
                if dist < 0.14:
                    push = (0.14 - dist) * 0.35 * (d / max(dist, 1e-5) if dist > 1e-5 else np.array([1.0, 0.3]))
                    xy[i] += push
                    xy[j] -= push
    for c in (0, 1):
        span = max(float(np.max(xy[:, c]) - np.min(xy[:, c])), 1e-8)
        xy[:, c] = 1.8 * (xy[:, c] - np.min(xy[:, c])) / span - 0.9
    return xy


def export_viz_sync(preds14, data14):
    log('=== Exporting Real IEEE-14 & IEEE-39 Fault Wavefields for 3D Visualizer ===')
    data39 = prepare_t15_cohort('D_deep', 39, build_cal=False)
    si39 = data39['core']
    graph39 = linear.graph_operator(data39['st'], si39)

    ev14 = int(np.argmax(data14['depth']))
    si14 = data14['core']

    ev39 = int(np.argmax(data39['depth']))
    g39 = [g for g in data39['groups'] if ev39 in g['idx']][0]
    yv39 = data39['yv'][ev39, 0][:, si39]
    ya39 = data39['ya'][ev39, 0][:, si39]
    est39 = linear.LinearEstimator(g39['X'], si39)
    bb39_full = est39.predict(yv39[None], ya39[None])[0]
    bb39 = bb39_full[:, :39]
    lse39 = yv39 @ graph39.T
    stgw39 = Wave3DPortSTGW(
        g39['space'], data39['st'], si39,
        lam0=0.35, alpha_t=18.0, alpha_disp=4.0,
        eps0=0.08, beta_theta=0.35, z_eb=2.0, bb_edf=est39.edf,
    ).predict(bb39_full[None], yv39[None], ya39[None], gate=True)[0][0]

    def pack_case(key, label, st, truth_t, bb_t, lse_t, new_t, si, src_bus, nl_t=None):
        bus_ids = [int(b) for b in st['bus_ids']]
        gen_set = set(int(b) for b in st['gen_bus'])
        xy = build_spectral_2d_coords(st)
        edges = [[bus_ids.index(int(ef)), bus_ids.index(int(et))]
                 for ef, et in zip(st['edge_from'], st['edge_to'])]
        ui = np.setdiff1d(np.arange(len(bus_ids)), si)
        r5 = lambda a: np.round(a, 5).tolist()
        out = dict(
            key=key, label=label, n=len(bus_ids), nt=NT,
            bus_ids=bus_ids,
            gen_indices=[bus_ids.index(b) for b in gen_set],
            pmu_indices=[int(x) for x in si],
            source_index=bus_ids.index(int(src_bus)),
            source_bus=int(src_bus),
            xy=np.round(xy, 4).tolist(),
            edges=edges,
            peak_dip=float(np.max(-truth_t)),
            rmse_bb=float(np.sqrt(np.mean((bb_t[:, ui] - truth_t[:, ui]) ** 2))),
            rmse_lse=float(np.sqrt(np.mean((lse_t[:, ui] - truth_t[:, ui]) ** 2))),
            rmse_new=float(np.sqrt(np.mean((new_t[:, ui] - truth_t[:, ui]) ** 2))),
            truth=r5(truth_t), bb=r5(bb_t), lse=r5(lse_t), new=r5(new_t),
        )
        if nl_t is not None:
            out['rmse_nl'] = float(np.sqrt(np.mean((nl_t[:, ui] - truth_t[:, ui]) ** 2)))
            out['nl'] = r5(nl_t)
        return out

    viz = dict(cases=[
        pack_case(
            'ieee14_fault',
            f'IEEE 14 深度故障 (Source Bus {int(data14["sources"][ev14])}, 跌落 {data14["depth"][ev14]:.3f} pu)',
            data14['st'], data14['truth'][ev14], preds14['BB'][ev14],
            preds14['LSE'][ev14], preds14['NLPort_STGW'][ev14],
            si14, int(data14['sources'][ev14]), nl_t=preds14['NLPort_AC'][ev14],
        ),
        pack_case(
            'ieee39_fault',
            f'IEEE 39 深度故障 (Source Bus {int(data39["sources"][ev39])}, 跌落 {data39["depth"][ev39]:.3f} pu)',
            data39['st'], data39['truth'][ev39], bb39, lse39, stgw39,
            si39, int(data39['sources'][ev39]),
        ),
    ])
    save_json('results/wave3d_viz_sync.json', viz)
    log('Exported results/wave3d_viz_sync.json successfully.')


def main():
    t0 = time.perf_counter()
    if '--part-c-only' not in sys.argv:
        part_a_tightened_gate()
        part_b_weighted_qdeim()
    _, preds14, data14 = part_c_closedloop_nl_replay_ieee14()
    export_viz_sync(preds14, data14)
    log(f'ALL E21 v2 Sync (Parts A/B/C + Sync Viz) finished in {time.perf_counter() - t0:.1f}s.')


if __name__ == '__main__':
    main()
