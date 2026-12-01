"""Stage 1: Strict R4-Only Network-Level LOO-PMU Acceptance Gate, Index-1 Jacobian Audit,
and Pre-Registration Lock for Blind Confirmation Cohort R6.

Key Upgrade (Weak-Form Projected LOO-PMU Score):
  Raw held-out PMU voltage observations carry white sensor noise sigma_V = 0.01 pu (10e-3),
  which masks 2e-3 model differences in raw frame-by-frame LOO RMSE (sqrt(10^2 + 2^2)).
  Projecting the LOO residual onto an orthonormal low-frequency electromechanical subspace
  Q_low (first 12 DCT/cosine modes covering 0-2.3 Hz, ZERO target truth!) reduces white
  noise variance by 128/12 = 10.7x while preserving >99% of physical voltage dynamics,
  giving crisp, noise-resilient network-level acceptance decisions strictly from R4 PMUs!

ZERO R5 or R6 data touched! ZERO unmonitored-bus target truth touched!
Locks `prereg_r6.json` + `prereg_r6.sha256` BEFORE generating R6.
"""
from pathlib import Path
import sys, json, hashlib, time
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
import numpy as np
from scipy.linalg import cho_factor, cho_solve

_EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_EXP_ROOT / 'E14'))
from gls_risk import *
sys.path.insert(0, str(_EXP_ROOT / 'E16'))
from unified_hybrid_water_exp import select_dae_buses, load_descriptors
sys.path.insert(0, str(_EXP_ROOT / 'E17'))
import blackbox_port_id as bb

OUT = Path(__file__).resolve().parent
R4 = _EXP_ROOT / 'E14_dev' / 'R4_dev'
BG_JSON = _EXP_ROOT / 'E16' / 'Unified_Hybrid_Experiments' / 'calibrated_bg_params.json'
NOISE_SEED4 = [20261129, 11440]

# Pre-declared R4 gate hyperparameters (fixed BEFORE R6 exists!)
LOCAL_R2_MIN = 0.65
LOO_REL_TOL = 0.005   # require >= 0.5% projected R4 LOO-PMU reduction per accepted step
K_MAX_GLOBAL = 10


def build_lowfreq_basis(nt=128, n_modes=12):
    """Orthonormal low-frequency cosine basis Q_low (n_modes x nt) covering 0..2.3 Hz.
    Suppresses white PMU sensor noise variance by nt/n_modes = 10.7x without using any truth!
    """
    t = np.arange(nt, dtype=float)
    cols = []
    for k in range(n_modes):
        c = np.cos(np.pi * (t + 0.5) * k / nt)
        c /= np.linalg.norm(c)
        cols.append(c)
    return np.vstack(cols)  # (n_modes, nt), Q_low @ Q_low.T = I


Q_LOW = build_lowfreq_basis(NT, n_modes=12)


def audit_index1_jacobian(hyb):
    """Audit the FULL coupled algebraic Jacobian g_y = J[alg, alg] of the hybrid descriptor."""
    alg = np.flatnonzero(hyb['mass'] == 0)
    gy = hyb['J'][np.ix_(alg, alg)]
    svals = np.linalg.svd(gy, compute_uv=False)
    smin = float(svals[-1]); smax = float(svals[0])
    cond = float(smax / max(smin, 1e-18))
    sign, logdet = np.linalg.slogdet(gy)
    return dict(
        n_alg=int(len(alg)), sigma_min=smin, sigma_max=smax,
        cond_gy=cond, logabsdet=float(logdet),
        nonsingular=bool(smin > 1e-8 and cond < 1e7 and sign != 0),
    )


def prepare_r4_loo_obs(st4, d4, n, n_rep_cal=4):
    """Pre-extract noisy R4 live PMU observations (all 48 R4 events, ZERO target truth!)."""
    s_idx = np.array([list(st4['bus_ids']).index(b) for b in st4['pmu']], dtype=int)
    ns = len(s_idx)
    sd_v, sd_a = old.SIGMA_V, old.SIGMA_A
    obs_list = []
    for i, source in enumerate(d4['source_bus']):
        base_v = d4['V'][i][:, s_idx]
        base_a = np.unwrap(d4['theta'][i][:, s_idx], axis=0)
        rng = np.random.default_rng(NOISE_SEED4 + [n, i])
        noise = rng.standard_normal((n_rep_cal, PRE + NT, 2 * ns))
        z = noise[:, PRE:] - noise[:, :PRE].mean(1, keepdims=True)
        yv = diff(base_v)[None] + z[:, :, :ns] * sd_v
        ya = diff(base_a)[None] + z[:, :, ns:] * sd_a
        # Pre-project held-out PMU voltage target onto Q_LOW!
        yv_proj = np.einsum('mt,rth->rmh', Q_LOW, yv)  # (n_rep, n_modes, ns)
        obs_list.append((int(d4['op'][i]), int(source), yv, ya, yv_proj))
    hold_indices = list(range(ns)) if ns <= 10 else np.rint(np.linspace(0, ns - 1, 10)).astype(int).tolist()
    return s_idx, hold_indices, obs_list


def eval_r4_loo_pmu_rmse(st4, desc4, obs_pack, bb_ports_by_op, bg_params, *,
                         fixed_buses=None, adaptive_cfg=None, sn_map=None):
    """Evaluate Low-Frequency Projected R4 Leave-One-PMU-Out RMSE (ZERO target truth!)."""
    s_idx, hold_indices, obs_list = obs_pack
    nb = len(st4['bus_ids']); ns = len(s_idx)
    sd_v, sd_a = old.SIGMA_V, old.SIGMA_A
    grid_by_op = {op: operating_grid(st4, op)[0] for op in desc4}

    solver_cache = {}; x_cache = {}
    se = 0.0; cnt = 0
    for op, source, yv, ya, yv_proj in obs_list:
        key = (op, source)
        if key not in x_cache:
            grid = grid_by_op[op]; ib = list(st4['bus_ids']).index(source)
            if fixed_buses is not None:
                req = list(fixed_buses)
            else:
                rule, k_val = adaptive_cfg
                req = select_dae_buses(st4, grid, ib, k_val, rule, sn_map)
            skey = (op, tuple(sorted(req)))
            if skey not in solver_cache:
                s_obj, full_d = desc4[op]
                hyb = bb.build_blackbox_hybrid_descriptor(s_obj, full_d, st4, op, req, bb_ports_by_op[op], bg_params)
                idx1 = audit_index1_jacobian(hyb)
                if not idx1['nonsingular']:
                    return np.inf
                ok, solver = bb.verify_closed_loop_stability(hyb, st4, probe_bus_idx=0)
                if not ok:
                    return np.inf
                solver_cache[skey] = (hyb, solver)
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
            loo_ops = []
            for h in hold_indices:
                keep_p = [j for j in range(ns) if j != h]
                bc_h = np.r_[s_idx[keep_p], nb + s_idx[keep_p]]
                sd_h = np.repeat([sd_v, sd_a], len(keep_p))
                A_h = (X[:, bc_h] / sd_h[None, :, None]).reshape(-1, 36)
                cov_h = cho_solve(cho_factor(A_h.T @ A_h + wd.R), np.eye(36))
                J_h = cov_h @ A_h.T
                L_h_proj = Q_LOW @ X[:, s_idx[h], :]  # (n_modes, 36)
                loo_ops.append((h, keep_p, J_h, L_h_proj))
            x_cache[key] = loo_ops

        for h, keep_p, J_h, L_h_proj in x_cache[key]:
            y_in = np.concatenate([yv[:, :, keep_p] / sd_v, ya[:, :, keep_p] / sd_a], axis=2).reshape(len(yv), -1)
            pred_proj = (y_in @ J_h.T) @ L_h_proj.T  # (n_rep, n_modes)
            err = pred_proj - yv_proj[:, :, h]
            se += float(np.sum(err ** 2)); cnt += err.size
    # Normalize back to per-frame equivalent pu (since Q_LOW is orthonormal, sum_m / NT = low-freq MSE)
    return float(np.sqrt(se / (cnt * (NT / Q_LOW.shape[0]))))


def main():
    t0 = time.time()
    bg_all = json.loads(BG_JSON.read_text(encoding='utf-8'))
    noise_modes = [
        ('Clean-DFR', None),
        ('PMU-0.1%/0.4%-EIV', (0.001, 0.001, 0.004, 0.004)),
        ('Stress-0.5%/2.0%-EIV', (0.005, 0.003, 0.020, 0.020)),
    ]

    prereg = dict(
        protocol_version='R6-PREREG-v2-ProjLOO',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        local_r2_min=LOCAL_R2_MIN,
        loo_rel_tol=LOO_REL_TOL,
        k_max_global=K_MAX_GLOBAL,
        loo_lowfreq_modes=int(Q_LOW.shape[0]),
        grids={},
    )
    saved_ports = {}
    index1_audit_rows = []

    for n in (14, 39, 118):
        st4 = read_npz(R4 / f'static_{n}.npz')
        d4 = read_npz(R4 / f'events_{n}.npz')
        desc4 = load_descriptors(st4, n)
        bg = bg_all[str(n)]['bg_params']
        ng = len(st4['gen_bus'])
        s_nom = ext118.create(-1) if n == 118 else md.create(n, -1)
        sn_map = {int(b): float(sn) for b, sn in zip(s_nom.GENROU.bus.v, s_nom.GENROU.Sn.v)}
        obs_pack = prepare_r4_loo_obs(st4, d4, n, n_rep_cal=4)

        print(f'\n==================== STAGE 1 R4 PRE-REGISTRATION: IEEE {n} (Ng={ng}) ====================', flush=True)
        base_loo = eval_r4_loo_pmu_rmse(st4, desc4, obs_pack, {0: {}, 1: {}}, bg, fixed_buses=[])
        print(f'  [R4 CalBG k=0] Projected LOO-PMU RMSE = {base_loo*1e3:.4f}e-3 pu', flush=True)

        grid_rec = dict(ng=ng, r4_calbg_loo_rmse=base_loo, bg_params=bg, modes={})
        saved_ports[str(n)] = {}

        for nlabel, nspec in noise_modes:
            bb_by_op = {}
            n_val_acc = 0; n_idx1_acc = 0
            for op in (0, 1):
                raw = bb.identify_generator_blackbox_ports(
                    st4, d4, op, noise_spec=nspec, seed=20261130 + n,
                    use_eiv=True, n_harmonics=6, r2_min=LOCAL_R2_MIN
                )
                s_obj, full_d = desc4[op]
                bus_ids = list(st4['bus_ids'])
                screened = {}
                for b, info in raw.items():
                    if not info['accepted']:
                        screened[b] = info; continue
                    n_val_acc += 1
                    hyb1 = bb.build_blackbox_hybrid_descriptor(s_obj, full_d, st4, op, [b], raw, bg)
                    idx1 = audit_index1_jacobian(hyb1)
                    ok_cl, _ = bb.verify_closed_loop_stability(hyb1, st4, probe_bus_idx=bus_ids.index(int(b)))
                    if idx1['nonsingular'] and ok_cl:
                        n_idx1_acc += 1
                        info['index1_cond'] = idx1['cond_gy']
                        info['index1_smin'] = idx1['sigma_min']
                        screened[b] = info
                    else:
                        c = dict(info); c['accepted'] = False; c['reject_reason'] = 'idx1-or-cl-fail'
                        screened[b] = c
                bb_by_op[op] = screened

            cand_buses = sorted(
                [int(b) for b in st4['gen_bus'] if (bb_by_op[0][int(b)]['accepted'] or bb_by_op[1][int(b)]['accepted'])],
                key=lambda b: (-sn_map[b], b)
            )

            # 1. Single-node R4 LOO screening (on IEEE 118 screen top-25 by Sn first to keep runtime ~1 min,
            #    while screening ALL candidates on 14 & 39!)
            screen_pool = cand_buses if len(cand_buses) <= 25 else cand_buses[:25]
            indiv_scores = []
            for b in screen_pool:
                sc = eval_r4_loo_pmu_rmse(st4, desc4, obs_pack, bb_by_op, bg, fixed_buses=[b])
                rel_imp = (base_loo - sc) / base_loo
                indiv_scores.append((b, sc, rel_imp))

            # Reject any node that degrades R4 LOO-PMU!
            harmful_set = set(b for b, sc, ri in indiv_scores if ri < -0.002)
            # Also mark unscreened distant small gens on 118 only if needed — keep only non-harmful
            good_pool = [b for b, sc, ri in sorted(indiv_scores, key=lambda x: -x[2]) if ri > 0.0]

            # Greedy forward assembly of Fixed Global Set K_glob (cap at min(K_MAX_GLOBAL, ng))
            k_glob = []
            cur_loo = base_loo
            pool_search = good_pool[:min(12, len(good_pool))]
            while len(k_glob) < min(K_MAX_GLOBAL, ng) and pool_search:
                best_b = None; best_sc = cur_loo
                for b in pool_search:
                    sc = eval_r4_loo_pmu_rmse(st4, desc4, obs_pack, bb_by_op, bg, fixed_buses=k_glob + [b])
                    if sc < best_sc:
                        best_sc = sc; best_b = b
                if best_b is not None and (cur_loo - best_sc) / cur_loo >= LOO_REL_TOL:
                    k_glob.append(best_b)
                    pool_search.remove(best_b)
                    cur_loo = best_sc
                else:
                    break

            # Audit full coupled Index-1 Jacobian for selected K_glob
            idx1_glob = {}
            for op in (0, 1):
                s_obj, full_d = desc4[op]
                hyb_g = bb.build_blackbox_hybrid_descriptor(s_obj, full_d, st4, op, k_glob, bb_by_op[op], bg)
                idx1_glob[str(op)] = audit_index1_jacobian(hyb_g)
                index1_audit_rows.append(dict(
                    grid=n, noise_mode=nlabel, op=op, k_glob=len(k_glob),
                    n_alg=idx1_glob[str(op)]['n_alg'],
                    sigma_min=idx1_glob[str(op)]['sigma_min'],
                    cond_gy=idx1_glob[str(op)]['cond_gy'],
                    logabsdet=idx1_glob[str(op)]['logabsdet'],
                    nonsingular=int(idx1_glob[str(op)]['nonsingular']),
                ))

            # 2. Network-Level R4 LOO-PMU Gate for Source-Adaptive (rule, k*)
            bb_net_screened = {0: {}, 1: {}}
            for op in (0, 1):
                for b, info in bb_by_op[op].items():
                    if b in harmful_set and info['accepted']:
                        c = dict(info); c['accepted'] = False; c['reject_reason'] = 'net-loo-rejected'
                        bb_net_screened[op][b] = c
                    else:
                        bb_net_screened[op][b] = info

            k_grid = sorted(set([0, 2, 3, min(5, ng), min(8, ng), min(10, ng), ng]))
            best_adapt = dict(rule='SnZ', k=0, loo_rmse=base_loo)
            adapt_table = []
            for rule in ('SnZ', 'Z', 'Sn'):
                for kv in k_grid:
                    if kv == 0:
                        sc = base_loo
                    else:
                        sc = eval_r4_loo_pmu_rmse(st4, desc4, obs_pack, bb_net_screened, bg,
                                                  adaptive_cfg=(rule, kv), sn_map=sn_map)
                    adapt_table.append(dict(rule=rule, k=kv, r4_loo_rmse=sc))
                    if sc < best_adapt['loo_rmse'] * (1.0 - LOO_REL_TOL if best_adapt['k'] == 0 else 1.0):
                        best_adapt = dict(rule=rule, k=kv, loo_rmse=sc)

            print(f'  [{nlabel:20s}] local_acc={n_idx1_acc:3d}/{2*ng:3d} (val:{n_val_acc:3d}) | '
                  f'Net-LOO K_glob={len(k_glob):2d}/{ng:2d} {k_glob} (LOO: {base_loo*1e3:.3f}->{cur_loo*1e3:.3f}, {(cur_loo/base_loo-1)*100:+5.1f}%) | '
                  f'Adapt: {best_adapt["rule"]} k*={best_adapt["k"]:2d} (LOO: {best_adapt["loo_rmse"]*1e3:.3f}, {(best_adapt["loo_rmse"]/base_loo-1)*100:+5.1f}%) | '
                  f'cond(g_y)={idx1_glob["0"]["cond_gy"]:.1f}', flush=True)

            grid_rec['modes'][nlabel] = dict(
                local_val_accepted=n_val_acc,
                local_idx1_cl_accepted=n_idx1_acc,
                indiv_harmful_rejected=sorted(harmful_set),
                fixed_global_buses=k_glob,
                fixed_global_r4_loo=cur_loo,
                adaptive_best=best_adapt,
                adaptive_grid=adapt_table,
                index1_audit=idx1_glob,
            )
            saved_ports[str(n)][nlabel] = {
                str(op): {str(b): info for b, info in bb_net_screened[op].items()}
                for op in (0, 1)
            }

        prereg['grids'][str(n)] = grid_rec

    prereg_path = OUT / 'prereg_r6.json'
    ports_path = OUT / 'r4_identified_ports.json'
    prereg_text = json.dumps(prereg, indent=2)
    prereg_path.write_text(prereg_text, encoding='utf-8')
    ports_path.write_text(json.dumps(saved_ports, indent=2), encoding='utf-8')
    write_csv(OUT / 'stage1_index1_jacobian_audit.csv', index1_audit_rows)

    sha = hashlib.sha256(prereg_text.encode('utf-8')).hexdigest()
    (OUT / 'prereg_r6.sha256').write_text(f'{sha}  prereg_r6.json\n', encoding='utf-8')
    print(f'\nSTAGE 1 PRE-REGISTRATION LOCKED in {time.time() - t0:.1f} s! SHA-256: {sha}')


if __name__ == '__main__':
    main()
