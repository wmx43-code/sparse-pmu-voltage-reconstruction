"""Unified Hybrid Node-DAE Water Model Experiments (Tests 1-4).

Integrates E1-E14 mathematical heritage into the 36-dim water-model PMU inverter:
  Test 1: Exact pre-event mean-subtraction covariance whitening T^{-1} (A^T T^{-1} A + Lambda)
          vs original A^T A + Lambda on the 36-dim water model.
  Test 2: Unified public static node-selection rule Score(g|src) = Sn_g * |Z_bus[g, src]|
          vs global Sn and nearest |Z| across k = 0, 1, 2, 3, 5, 10, Ng on R4 & R5.
  Test 3: Clean background (no artificial GFM split, PMU-LOO calibrated uniform constants on R4
          with ZERO target truth) + sparse k local DAE generator nodes, tested out-of-sample on R5.
  Test 4: Parameter mismatch robustness (±10% and ±20% on inertia, damping, governor, exciter)
          of the Hybrid Node-DAE 36-dim water model on R5 (new unseen sources + limiter transitions).
"""
from pathlib import Path
import sys, json
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
import numpy as np
from scipy.linalg import cho_factor, cho_solve

_EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from method_b_hybrid_node_dae import *
sys.path.insert(0, str(_EXP_ROOT / 'E15'))
from r5_mismatch import mismatched_public_descriptor

OUT = Path(__file__).resolve().parent / 'Unified_Hybrid_Experiments'


def build_hybrid_descriptor_bg(s, full_d, st, op, dae_buses, bg_params=None):
    """Hybrid descriptor with exact local DAE at dae_buses and customizable uniform generic
    water-model constants at un-read generators.

    If bg_params is None: exact original A0 generic water model (X=0.25, 1/3 GFM, pinned Slack).
    If bg_params is a dict(X, m, damp, tau, gain, unpin_slack, no_gfm): uses those uniform constants
    for all un-read generators (no device DAE parameters read for background nodes!).
    """
    if bg_params is None:
        return build_hybrid_descriptor(s, full_d, st, op, dae_buses)

    dae_set = set(int(b) for b in dae_buses)
    gen_map = map_generator_dae_indices(s)
    n_x = full_d['original_n']
    n_tot = len(full_d['full_mass'])
    nb = len(st['bus_ids'])
    oi = int(np.flatnonzero(st['op_ids'] == op)[0])

    drop = set()
    water_buses = []
    for b in st['gen_bus']:
        b = int(b)
        if b not in dae_set:
            drop.update(gen_map[b])
            water_buses.append(b)

    keep_orig = np.array([i for i in range(n_tot) if i not in drop], dtype=int)
    pos_map = {int(orig_i): new_i for new_i, orig_i in enumerate(keep_orig)}

    mass_sub = full_d['full_mass'][keep_orig].copy()
    J_sub = full_d['full_J'][np.ix_(keep_orig, keep_orig)].copy()
    U_sub = full_d['full_U'][keep_orig].copy()
    C_sub = full_d['full_C'][:2 * nb, keep_orig].copy()

    bus_a_orig = n_x + s.Bus.a.a
    bus_v_orig = n_x + s.Bus.v.a
    sgn_p, sgn_q = -1.0, -1.0

    gen_bus_list = [int(b) for b in st['gen_bus']]
    ref_bus = int(st['reference_bus'])
    unpin = bool(bg_params.get('unpin_slack', True))
    no_gfm = bool(bg_params.get('no_gfm', True))
    gfm_set = set() if no_gfm else set(int(b) for b in st['model_gfm_bus'])
    X_bg = float(bg_params['X'])
    m_bg = float(bg_params['m'])
    damp_bg = float(bg_params['damp'])
    tau_bg = float(bg_params['tau'])
    gain_bg = float(bg_params['gain'])

    dyn_water = [b for b in water_buses if (unpin or b != ref_bus)]
    n_extra = 3 * len(dyn_water)
    n_new = len(keep_orig) + n_extra

    mass = np.zeros(n_new); mass[:len(keep_orig)] = mass_sub
    J = np.zeros((n_new, n_new)); J[:len(keep_orig), :len(keep_orig)] = J_sub
    U = np.zeros((n_new, U_sub.shape[1])); U[:len(keep_orig)] = U_sub
    C = np.zeros((2 * nb, n_new)); C[:, :len(keep_orig)] = C_sub

    V0_arr = st['V0'][oi] * np.exp(1j * st['theta0'][oi])
    Sg0_arr = st['Pg0'][oi] + 1j * st['Qg0'][oi]

    extra_cursor = len(keep_orig)
    for b in water_buses:
        gi = gen_bus_list.index(b)
        ib = list(st['bus_ids']).index(b)
        row_ba = pos_map[int(bus_a_orig[ib])]
        row_bv = pos_map[int(bus_v_orig[ib])]

        v0 = V0_arr[ib]; V0 = abs(v0)
        rat = float(st['model_ratings'][gi])
        yg = rat / (1j * X_bg)
        i0 = (Sg0_arr[gi] / v0).conj()
        e0 = v0 + i0 / yg
        a0 = abs(e0)

        dv_dV = v0 / V0; dv_dth = 1j * v0
        dS_dV = dv_dV * i0.conj() + v0 * (-yg * dv_dV).conj()
        dS_dth = dv_dth * i0.conj() + v0 * (-yg * dv_dth).conj()

        J[row_ba, row_bv] += sgn_p * dS_dV.real
        J[row_ba, row_ba] += sgn_p * dS_dth.real
        J[row_bv, row_bv] += sgn_q * dS_dV.imag
        J[row_bv, row_ba] += sgn_q * dS_dth.imag

        if (not unpin) and b == ref_bus:
            continue

        idx_d, idx_w, idx_a = extra_cursor, extra_cursor + 1, extra_cursor + 2
        extra_cursor += 3

        de_dd = 1j * e0; de_da = e0 / a0
        dS_dd = v0 * (yg * de_dd).conj()
        dS_da = v0 * (yg * de_da).conj()
        J[row_ba, idx_d] += sgn_p * dS_dd.real
        J[row_ba, idx_a] += sgn_p * dS_da.real
        J[row_bv, idx_d] += sgn_q * dS_dd.imag
        J[row_bv, idx_a] += sgn_q * dS_da.imag

        ds_dd = (de_dd * i0.conj() + e0 * (yg * de_dd).conj()) / rat
        ds_da = (de_da * i0.conj() + e0 * (yg * de_da).conj()) / rat
        ds_dV = (e0 * (-yg * dv_dV).conj()) / rat
        ds_dth = (e0 * (-yg * dv_dth).conj()) / rat

        is_gfm = b in gfm_set
        m_val = 0.033 if is_gfm else m_bg
        damp_val = 0.30 if is_gfm else damp_bg
        tau_val = 0.23 if is_gfm else tau_bg
        gain_val = 0.19 if is_gfm else gain_bg
        s0_im = float((e0 * i0.conj() / rat).imag)

        negq = -gain_val / tau_val / (1.0 if is_gfm else a0)
        restoring = (-1.0 + (0.0 if is_gfm else gain_val * s0_im / (a0 ** 2))) / tau_val

        mass[idx_d] = 1.0; J[idx_d, idx_w] = 1.0
        mass[idx_w] = 1.0
        J[idx_w, idx_d] = -ds_dd.real / m_val
        J[idx_w, idx_w] = -damp_val / m_val
        J[idx_w, idx_a] = -ds_da.real / m_val
        J[idx_w, row_bv] = -ds_dV.real / m_val
        J[idx_w, row_ba] = -ds_dth.real / m_val

        mass[idx_a] = 1.0
        J[idx_a, idx_d] = negq * ds_dd.imag
        J[idx_a, idx_a] = negq * ds_da.imag + restoring
        J[idx_a, row_bv] = negq * ds_dV.imag
        J[idx_a, row_ba] = negq * ds_dth.imag

    off = J.copy(); np.fill_diagonal(off, 0.0)
    dead = (mass == 0) & (np.max(abs(off), axis=0) < 1e-12) & (np.max(abs(off), axis=1) < 1e-12)
    dead &= (abs(np.diag(J)) < 1e-7) & (np.max(abs(U), axis=1) == 0) & (np.max(abs(C), axis=0) == 0)
    keep = np.flatnonzero(~dead)
    return dict(
        mass=mass[keep], J=J[np.ix_(keep, keep)], U=U[keep], C=C[:, keep],
        zero_time_constants=int(np.sum(mass[keep] == 0)),
        bus_ids=st['bus_ids'],
    )


def select_dae_buses(st, grid, ib, k, rule, sn_map):
    gen_buses = [int(b) for b in st['gen_bus']]
    if k <= 0:
        return []
    if k >= len(gen_buses):
        return gen_buses
    gen_idx = [list(st['bus_ids']).index(b) for b in gen_buses]
    if rule == 'Sn':
        scores = [sn_map[b] for b in gen_buses]
    elif rule == 'Z':
        scores = [abs(grid.z[gi, ib]) for gi in gen_idx]
    elif rule == 'SnZ':
        scores = [sn_map[b] * abs(grid.z[gi, ib]) for b, gi in zip(gen_buses, gen_idx)]
    elif rule == 'sqrtSnZ':
        scores = [np.sqrt(sn_map[b]) * abs(grid.z[gi, ib]) for b, gi in zip(gen_buses, gen_idx)]
    else:
        raise ValueError(rule)
    return [b for _, b in sorted(zip(scores, gen_buses), key=lambda x: (-x[0], x[1]))][:k]


def eval_hybrid_config(st, data, seed_base, n, desc_by_op, sn_map, *,
                       k=0, rule='SnZ', use_tinv=False, bg_params=None):
    nb = len(st['bus_ids'])
    s_idx = np.array([list(st['bus_ids']).index(b) for b in st['pmu']], dtype=int)
    u_idx = np.setdiff1d(np.arange(nb), s_idx)
    bc = np.r_[s_idx, nb + s_idx]
    ns = len(s_idx); nc = 2 * ns
    sd = np.repeat([old.SIGMA_V, old.SIGMA_A], ns)

    grid_by_op = {op: operating_grid(st, op)[0] for op in desc_by_op}
    # Cache solvers by (op, tuple(sorted(dae_buses))) so static k=0, k=Ng, and rule='Sn' reuse LU factors!
    solver_cache = {}
    ctx_cache = {}
    mses = []; ev_rmses = []

    for i, source in enumerate(data['source_bus']):
        op = int(data['op'][i]); source = int(source)
        key = (op, source)
        if key not in ctx_cache:
            grid = grid_by_op[op]
            ib = list(st['bus_ids']).index(source)
            dae_buses = select_dae_buses(st, grid, ib, k, rule, sn_map)
            skey = (op, tuple(sorted(dae_buses)))
            if skey not in solver_cache:
                s_obj, full_d = desc_by_op[op]
                hyb = build_hybrid_descriptor_bg(s_obj, full_d, st, op, dae_buses, bg_params=bg_params)
                solver_cache[skey] = (hyb, dp.trapezoid_solver(hyb, 0.02 / 4, backend='sparse'))
            hyb, solver = solver_cache[skey]
            k_resp = dp.triangle_kernel(hyb, nt=NT + 2, dt=0.02, substeps=4, width_steps=8,
                                        columns=[ib, nb + ib], solver=solver)
            input_scale = 0.04 / abs(grid.z[ib, ib] * grid.v0[ib])
            shifts = list(range(0, NT, 8))
            X = np.zeros((NT, 2 * nb, 36))
            for part in range(2):
                for j, delay in enumerate(shifts):
                    X[delay:, :, part * 16 + j] = k_resp[:NT - delay, :, part] * input_scale
            X[:, nb:2 * nb, 32:] = wd.PHASE[:, None, :]
            A_mat = (X[:, bc] / sd[None, :, None]).reshape(-1, 36)
            if use_tinv:
                iv = tinv(A_mat, nc)  # T^{-1} A
                cov = cho_solve(cho_factor(A_mat.T @ iv + wd.R), np.eye(36))
                J = cov @ iv.T
            else:
                cov = cho_solve(cho_factor(A_mat.T @ A_mat + wd.R), np.eye(36))
                J = cov @ A_mat.T
            L = X[:, u_idx].reshape(-1, 36)
            ctx_cache[key] = (J, L)

        J, L = ctx_cache[key]
        base_vals = np.column_stack([data['V'][i][:, s_idx], np.unwrap(data['theta'][i][:, s_idx], axis=0)])
        rng = np.random.default_rng(seed_base + [n, i])
        noise = rng.standard_normal((NREPS, PRE + NT, nc))
        z = (noise[:, PRE:] - noise[:, :PRE].mean(1, keepdims=True)).reshape(NREPS, -1)
        yc = (diff(base_vals) / sd).ravel()
        meas = yc[None] + z
        fields = (meas @ J.T) @ L.T
        truth = diff(data['V'][i][:, u_idx]).ravel()
        emse = np.mean((truth[None, :] - fields) ** 2, 1)
        mses.append(emse)
        ev_rmses.append(float(np.sqrt(np.mean(emse))))
    return float(np.sqrt(np.mean(mses))), np.array(ev_rmses)


def calibrate_bg_loo_pmu(st, data, seed_base, n, desc_by_op):
    """Leave-one-PMU-out calibration of 5 uniform generic water constants using ONLY R4 PMU readings.

    Zero target truth read! Evaluates a small clean pre-declared physical grid over
    (X, m, damp, tau, gain) on clean-or-noisy leave-one-PMU-out voltage prediction.
    """
    nb = len(st['bus_ids'])
    s_idx = np.array([list(st['bus_ids']).index(b) for b in st['pmu']], dtype=int)
    ns = len(s_idx)
    # Use a compact, clean physical grid (coordinate search from clean synchronous defaults, 2 passes)
    # Candidate values strictly physical (zero target truth used!)
    cur = dict(X=0.50, m=0.055, damp=0.25, tau=2.4, gain=0.66, unpin_slack=True, no_gfm=True)
    grids = dict(
        X=[0.25, 0.35, 0.50, 0.65],
        m=[0.015, 0.030, 0.055, 0.10],
        damp=[0.02, 0.10, 0.25, 0.60],
        tau=[0.4, 1.0, 2.4, 6.0],
        gain=[-0.20, 0.10, 0.40, 0.66, 1.0],
    )
    # Pre-extract noisy PMU observations (first 4 noise reps per event to keep LOO super fast!)
    n_rep_cal = 4
    sd_v, sd_a = old.SIGMA_V, old.SIGMA_A
    obs_list = []
    for i, source in enumerate(data['source_bus']):
        base_v = data['V'][i][:, s_idx]
        base_a = np.unwrap(data['theta'][i][:, s_idx], axis=0)
        rng = np.random.default_rng(seed_base + [n, i])
        noise = rng.standard_normal((n_rep_cal, PRE + NT, 2 * ns))
        z = noise[:, PRE:] - noise[:, :PRE].mean(1, keepdims=True)
        yv = diff(base_v)[None] + z[:, :, :ns] * sd_v
        ya = diff(base_a)[None] + z[:, :, ns:] * sd_a
        obs_list.append((int(data['op'][i]), int(source), yv, ya))

    # Subsample up to 10 held-out PMUs (all 4 on 14, all 10 on 39, 10 evenly spaced on 118)
    hold_indices = list(range(ns)) if ns <= 10 else np.rint(np.linspace(0, ns - 1, 10)).astype(int).tolist()
    grid_by_op = {op: operating_grid(st, op)[0] for op in desc_by_op}

    def loo_score(params):
        solvers = {}
        for op, (s_obj, full_d) in desc_by_op.items():
            hyb = build_hybrid_descriptor_bg(s_obj, full_d, st, op, [], bg_params=params)
            solvers[op] = (hyb, dp.trapezoid_solver(hyb, 0.02 / 4, backend='sparse'))
        # Precompute X per (op, source)
        x_cache = {}
        se = 0.0; cnt = 0
        for op, source, yv, ya in obs_list:
            key = (op, source)
            if key not in x_cache:
                hyb, solver = solvers[op]
                grid = grid_by_op[op]
                ib = list(st['bus_ids']).index(source)
                k_resp = dp.triangle_kernel(hyb, nt=NT + 2, dt=0.02, substeps=4, width_steps=8,
                                            columns=[ib, nb + ib], solver=solver)
                input_scale = 0.04 / abs(grid.z[ib, ib] * grid.v0[ib])
                shifts = list(range(0, NT, 8))
                X = np.zeros((NT, 2 * ns, 36))
                for part in range(2):
                    for j, delay in enumerate(shifts):
                        X[delay:, :ns, part * 16 + j] = k_resp[:NT - delay, s_idx, part] * input_scale
                        X[delay:, ns:, part * 16 + j] = k_resp[:NT - delay, nb + s_idx, part] * input_scale
                X[:, ns:, 32:] = wd.PHASE[:, None, :]
                # Precompute per-station normal equations for fast exact leave-one-PMU-out!
                Xv = X[:, :ns, :] / sd_v  # (NT, ns, 36)
                Xa = X[:, ns:, :] / sd_a
                AtA_all = np.einsum('tsi,tsj->ij', Xv, Xv) + np.einsum('tsi,tsj->ij', Xa, Xa) + wd.R
                AtA_per = np.einsum('tsi,tsj->sij', Xv, Xv) + np.einsum('tsi,tsj->sij', Xa, Xa)
                x_cache[key] = (X[:, :ns, :], Xv, Xa, AtA_all, AtA_per)
            X_vraw, Xv, Xa, AtA_all, AtA_per = x_cache[key]
            # yv: (R, NT, ns), ya: (R, NT, ns)
            yv_w = yv / sd_v; ya_w = ya / sd_a
            rhs_per = np.einsum('tsi,rts->rsi', Xv, yv_w) + np.einsum('tsi,rts->rsi', Xa, ya_w)  # (R, ns, 36)
            rhs_all = rhs_per.sum(1)  # (R, 36)
            for h in hold_indices:
                H_loo = AtA_all - AtA_per[h]
                rhs_loo = rhs_all - rhs_per[:, h, :]
                coef = cho_solve(cho_factor(H_loo), rhs_loo.T).T  # (R, 36)
                pred_v = coef @ X_vraw[:, h, :].T  # (R, NT)
                se += float(np.mean((yv[:, :, h] - pred_v) ** 2))
                cnt += 1
        return float(np.sqrt(se / cnt))

    best_score = loo_score(cur)
    for _pass in range(2):
        for pname, cand_vals in grids.items():
            best_v = cur[pname]
            for val in cand_vals:
                if val == cur[pname]:
                    continue
                trial = dict(cur); trial[pname] = val
                sc = loo_score(trial)
                if sc < best_score - 1e-9:
                    best_score = sc; best_v = val
            cur[pname] = best_v
    return cur, best_score


def load_descriptors(st, n, delta=0.0):
    desc = {}
    for op in (0, 1):
        if delta == 0.0:
            oi = int(np.flatnonzero(st['op_ids'] == op)[0])
            s = ext118.create(-1) if n == 118 else md.create(n, -1)
            dispatch = {int(b): p for b, p in zip(st['pv_bus'], st['pv_schedule_p'][oi])}
            s.PV.p0.v[:] = [dispatch[int(b)] for b in s.PV.bus.v]
            assert s.PFlow.run()
            d = dp.export_descriptor(s)
            desc[op] = (s, d)
        else:
            oi = int(np.flatnonzero(st['op_ids'] == op)[0])
            s = ext118.create(-1) if n == 118 else md.create(n, -1)
            dispatch = {int(b): p for b, p in zip(st['pv_bus'], st['pv_schedule_p'][oi])}
            s.PV.p0.v[:] = [dispatch[int(b)] for b in s.PV.bus.v]
            from r5_mismatch import perturb_system
            perturb_system(s, n, delta)
            assert s.PFlow.run()
            d = dp.export_descriptor(s)
            desc[op] = (s, d)
    return desc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t1_rows = []; t2_rows = []; t3_rows = []; t4_rows = []
    cal_params_all = {}

    for n, ks in [(14, [0, 1, 2, 3, 5]), (39, [0, 1, 2, 3, 5, 10]), (118, [0, 3, 5, 10, 20, 54])]:
        s_nom = ext118.create(-1) if n == 118 else md.create(n, -1)
        sn_map = {int(b): float(sn) for b, sn in zip(s_nom.GENROU.bus.v, s_nom.GENROU.Sn.v)}
        ng = len(sn_map)
        print(f'\n==================== IEEE {n} (Ng={ng}) ====================', flush=True)

        st4 = read_npz(R4 / f'static_{n}.npz'); data4 = read_npz(R4 / f'events_{n}.npz')
        st5 = read_npz(R5 / f'static_{n}.npz'); data5 = read_npz(R5 / f'events_{n}.npz')
        d4 = load_descriptors(st4, n, 0.0)
        d5_0 = load_descriptors(st5, n, 0.0)
        d5_10 = load_descriptors(st5, n, 0.10)
        d5_20 = load_descriptors(st5, n, 0.20)

        # --- TEST 1: T^{-1} whitening effect on 36-dim water model (k=0 and k=Ng) ---
        print('  [Test 1: T^{-1} covariance whitening in 36-dim water inverter]', flush=True)
        for cohort, st, data, desc, sb in [('R4', st4, data4, d4, [20261129, 11440]), ('R5', st5, data5, d5_0, [20261130, 15550])]:
            for k_val in (0, ng):
                r_std, _ = eval_hybrid_config(st, data, sb, n, desc, sn_map, k=k_val, use_tinv=False)
                r_tinv, _ = eval_hybrid_config(st, data, sb, n, desc, sn_map, k=k_val, use_tinv=True)
                chg = (r_tinv / r_std - 1.0) * 100.0
                t1_rows.append(dict(grid=n, cohort=cohort, k=k_val, rmse_AtA=r_std, rmse_AtTinvA=r_tinv, change_pct=chg))
                print(f'    {cohort} k={k_val:2d}: A^T A = {r_std*1e3:.3f}e-3 | A^T T^-1 A = {r_tinv*1e3:.3f}e-3 ({chg:+.2f}%)', flush=True)

        # --- TEST 2: Unified selection rule Sn*|Z| vs Sn vs |Z| (original generic background) ---
        print('  [Test 2: Node selection rules Sn vs |Z| vs Sn*|Z| (original generic bg)]', flush=True)
        for cohort, st, data, desc, sb in [('R4', st4, data4, d4, [20261129, 11440]), ('R5', st5, data5, d5_0, [20261130, 15550])]:
            base_r, base_ev = eval_hybrid_config(st, data, sb, n, desc, sn_map, k=0)
            for rule in ('Sn', 'Z', 'SnZ'):
                line = f'    {cohort} {rule:4s}:'
                for k in ks:
                    rk, evk = eval_hybrid_config(st, data, sb, n, desc, sn_map, k=k, rule=rule)
                    chg = (rk / base_r - 1.0) * 100.0
                    imp = int(np.sum(evk < base_ev - 1e-12))
                    t2_rows.append(dict(grid=n, cohort=cohort, rule=rule, k=k, ng=ng, rmse=rk, change_pct=chg, improved=imp))
                    line += f' k={k}:{rk*1e3:.3f}({chg:+.1f}%)'
                print(line, flush=True)

        # --- TEST 3: PMU-LOO calibrated generic background (fit ONLY on R4 PMUs!) + sparse k Sn*|Z| DAE nodes ---
        print('  [Test 3: R4 PMU-LOO calibrated generic bg + sparse k local DAE nodes (Sn*|Z|)]', flush=True)
        cal_bg, loo_err = calibrate_bg_loo_pmu(st4, data4, [20261129, 11440], n, d4)
        cal_params_all[str(n)] = dict(bg_params=cal_bg, r4_loo_pmu_rmse=loo_err)
        print(f'    R4 LOO-PMU calibrated bg (ZERO target truth): {cal_bg} (LOO={loo_err*1e3:.3f}e-3)', flush=True)
        for cohort, st, data, desc, sb in [('R4', st4, data4, d4, [20261129, 11440]), ('R5', st5, data5, d5_0, [20261130, 15550])]:
            base_orig, base_ev = eval_hybrid_config(st, data, sb, n, desc, sn_map, k=0, bg_params=None)
            line = f'    {cohort} CalBG+SnZ:'
            for k in ks:
                rk, evk = eval_hybrid_config(st, data, sb, n, desc, sn_map, k=k, rule='SnZ', bg_params=cal_bg)
                chg = (rk / base_orig - 1.0) * 100.0
                imp = int(np.sum(evk < base_ev - 1e-12))
                t3_rows.append(dict(grid=n, cohort=cohort, k=k, ng=ng, base_orig_rmse=base_orig, rmse=rk, change_pct_vs_orig=chg, improved_vs_orig=imp))
                line += f' k={k}:{rk*1e3:.3f}({chg:+.1f}%,{imp}/48)'
            print(line, flush=True)

        # --- TEST 4: Parameter mismatch robustness (±10%, ±20%) on R5 (both orig bg and cal bg) ---
        print('  [Test 4: R5 parameter mismatch (±10%, ±20%) on Hybrid Node-DAE 36-dim water model]', flush=True)
        base5, base5_ev = eval_hybrid_config(st5, data5, [20261130, 15550], n, d5_0, sn_map, k=0)
        k_sparse = 2 if n == 14 else (3 if n == 39 else 10)
        for delta, d5_m in [(0.0, d5_0), (0.10, d5_10), (0.20, d5_20)]:
            for k_val in (k_sparse, ng):
                rk_orig, ev_orig = eval_hybrid_config(st5, data5, [20261130, 15550], n, d5_m, sn_map, k=k_val, rule='SnZ', bg_params=None)
                rk_cal, ev_cal = eval_hybrid_config(st5, data5, [20261130, 15550], n, d5_m, sn_map, k=k_val, rule='SnZ', bg_params=cal_bg)
                t4_rows.append(dict(grid=n, delta=delta, k=k_val, ng=ng, bg='orig', rmse=rk_orig,
                                    change_pct=(rk_orig / base5 - 1.0) * 100.0, improved=int(np.sum(ev_orig < base5_ev - 1e-12))))
                t4_rows.append(dict(grid=n, delta=delta, k=k_val, ng=ng, bg='cal_loo', rmse=rk_cal,
                                    change_pct=(rk_cal / base5 - 1.0) * 100.0, improved=int(np.sum(ev_cal < base5_ev - 1e-12))))
                print(f'    delta=±{int(delta*100):2d}% k={k_val:2d}/{ng:2d}: origBG={rk_orig*1e3:.3f}({(rk_orig/base5-1)*100:+.1f}%) | calBG={rk_cal*1e3:.3f}({(rk_cal/base5-1)*100:+.1f}%)', flush=True)

    write_csv(OUT / 'test1_tinv_whitening.csv', t1_rows)
    write_csv(OUT / 'test2_selection_rules.csv', t2_rows)
    write_csv(OUT / 'test3_calbg_plus_sparse_dae.csv', t3_rows)
    write_csv(OUT / 'test4_r5_mismatch_robustness.csv', t4_rows)
    write_json(OUT / 'calibrated_bg_params.json', cal_params_all)
    print('\nALL TESTS 1-4 COMPLETED.', flush=True)


if __name__ == '__main__':
    main()
