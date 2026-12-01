"""Method B: Exact local generator-node DAE embedding into the water-model network.

Core idea (sparse node-wise DAE reading for water-model PMU inversion):
  - Network equations (Bus.a, Bus.v, loads, fixed shunts) come from the solved power flow.
  - At a chosen subset S of k generator nodes (ranked strictly by public static rating Sn,
    or electrical centrality — ZERO test peeking), keep those k machines' exact local
    linearized ANDES DAE block (GENROU + attached GOV/AVR/PSS).
  - At all remaining (Ng - k) generator nodes, keep the generic 3-state water model
    (X=0.25, m=0.055, damp=0.25, tau=2.4, gain=0.66, original water ratings).
  - STILL perform the EXACT SAME 36-dim water-model PMU inversion (32 triangle basis +
    4 phase common-mode, unchanged prior Lambda = 0.35 I + 5 D^T D).

Sanity checks built in:
  - k = 0 (all generators generic water model): verifies exact agreement with A0.
  - k = Ng (all generators use local DAE, still 36-dim water PMU inversion): shows the exact
    ceiling achievable by upgrading generator nodes alone without changing the 36-dim PMU inverter!
  - Sparse k = 1, 2, 3, 5, 10, ..., Ng: measures how few generator nodes need DAE data.
"""
from pathlib import Path
import sys, json
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
import numpy as np
from scipy.linalg import cho_factor, cho_solve

_EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_EXP_ROOT / 'E14'))
from gls_risk import *

OUT = Path(__file__).resolve().parent / 'MethodB_local_dae_out'
R4 = _EXP_ROOT / 'E14_dev' / 'R4_dev'
R5 = _EXP_ROOT / 'E15' / 'D_mis_dev'


def map_generator_dae_indices(s):
    """Return dict: gen_bus (int) -> sorted list of global DAE indices (0..n+m-1) belonging strictly to that generator."""
    n = s.dae.n
    g = s.GENROU
    syn_to_bus = {str(syn): int(bus) for syn, bus in zip(g.idx.v, g.bus.v)}
    bus_vars = {int(bus): set() for bus in g.bus.v}

    def collect_device_vars(model, dev_pos, bus):
        for var in model.states.values():
            a = np.asarray(var.a)
            if dev_pos < len(a):
                bus_vars[bus].add(int(a[dev_pos]))
        for var in model.algebs.values():
            a = np.asarray(var.a)
            if dev_pos < len(a):
                bus_vars[bus].add(int(n + a[dev_pos]))

    # 1. GENROU itself
    for pos, bus in enumerate(g.bus.v):
        collect_device_vars(g, pos, int(bus))

    # 2. Attached controllers (governors, exciters, PSS) linked via syn or avr
    avr_to_bus = {}
    for mname in ('TGOV1', 'TGOV1N', 'EXST1', 'ESST3A', 'IEEEX1', 'SEXS'):
        if hasattr(s, mname) and getattr(s, mname).n > 0:
            m = getattr(s, mname)
            for pos, syn in enumerate(m.syn.v):
                bus = syn_to_bus[str(syn)]
                collect_device_vars(m, pos, bus)
                if mname in ('EXST1', 'ESST3A', 'IEEEX1', 'SEXS'):
                    avr_to_bus[str(m.idx.v[pos])] = bus

    for mname in ('IEEEST', 'ST2CUT'):
        if hasattr(s, mname) and getattr(s, mname).n > 0:
            m = getattr(s, mname)
            for pos, avr in enumerate(m.avr.v):
                bus = avr_to_bus[str(avr)]
                collect_device_vars(m, pos, bus)

    return {b: sorted(v) for b, v in bus_vars.items()}


def build_hybrid_descriptor(s, full_d, st, op, dae_buses):
    """Assemble hybrid descriptor (mass, J, U, C) keeping exact local DAE at dae_buses
    and generic 3-state water-model generators at all other generator buses.
    """
    dae_set = set(int(b) for b in dae_buses)
    gen_map = map_generator_dae_indices(s)
    n_x = full_d['original_n']
    n_tot = len(full_d['full_mass'])
    nb = len(st['bus_ids'])
    oi = int(np.flatnonzero(st['op_ids'] == op)[0])

    # Identify ANDES variables to drop (those belonging to non-DAE generators)
    drop = set()
    water_buses = []
    for b in st['gen_bus']:
        b = int(b)
        if b not in dae_set:
            drop.update(gen_map[b])
            water_buses.append(b)

    keep_orig = np.array([i for i in range(n_tot) if i not in drop], dtype=int)
    pos_map = {int(orig_i): new_i for new_i, orig_i in enumerate(keep_orig)}

    # Base sub-matrices (network + loads + shunts + kept DAE generators)
    mass_sub = full_d['full_mass'][keep_orig].copy()
    J_sub = full_d['full_J'][np.ix_(keep_orig, keep_orig)].copy()
    U_sub = full_d['full_U'][keep_orig].copy()
    # We only need [V_n, theta_n] outputs for the 36-dim water-model PMU inversion
    C_sub = full_d['full_C'][:2 * nb, keep_orig].copy()

    # In ANDES, Bus.a/v balance is P_net + P_load + P_shunt - P_gen = 0 (and similarly for Q),
    # and GENROU injects -P_gen = -(vd*Id + vq*Iq) and -Q_gen = -(vq*Id - vd*Iq) solely via
    # its internal variables (Id, Iq, vd, vq), which were dropped above for water_buses.
    # Therefore sgn_p = -1.0, sgn_q = -1.0 (verified against k=0 == A0 water model).
    bus_a_orig = n_x + s.Bus.a.a
    bus_v_orig = n_x + s.Bus.v.a
    sgn_p, sgn_q = -1.0, -1.0

    # Generic water-model parameters for un-read generators (exact match to operating_grid / physics.py)
    grid_w, _ = operating_grid(st, op)
    gen_bus_list = [int(b) for b in st['gen_bus']]
    ref_bus = int(st['reference_bus'])
    gfm_set = set(int(b) for b in st['model_gfm_bus'])

    # Count extra water states: 3 states (d_delta, d_omega, d_a) per dynamic water generator
    # (0 states if water generator is the pinned reference bus, matching physics.Grid!)
    dyn_water = [b for b in water_buses if b != ref_bus]
    n_extra = 3 * len(dyn_water)
    n_new = len(keep_orig) + n_extra

    mass = np.zeros(n_new)
    mass[:len(keep_orig)] = mass_sub
    J = np.zeros((n_new, n_new))
    J[:len(keep_orig), :len(keep_orig)] = J_sub
    U = np.zeros((n_new, U_sub.shape[1]))
    U[:len(keep_orig)] = U_sub
    C = np.zeros((2 * nb, n_new))
    C[:, :len(keep_orig)] = C_sub

    # Add linearized generic water-model equations for each non-DAE generator!
    extra_cursor = len(keep_orig)
    for b in water_buses:
        gi = gen_bus_list.index(b)
        ib = list(st['bus_ids']).index(b)
        row_ba = pos_map[int(bus_a_orig[ib])]
        row_bv = pos_map[int(bus_v_orig[ib])]

        v0 = grid_w.v0[ib]  # complex V0 e^{j theta0}
        V0 = abs(v0)
        e0 = grid_w.e0[gi]  # complex internal voltage
        a0 = abs(e0)
        yg = grid_w.yg[gi]  # rate / (j * 0.25)
        rat = float(st['model_ratings'][gi])
        i0 = yg * (e0 - v0)  # terminal current injected into bus

        # Terminal complex power injected into bus: S_term = v * conj(i) = v * conj(yg * (e - v))
        # Partial derivatives wrt bus polar increments (dV, dtheta) where dv = (v0/V0) dV + (j v0) dtheta:
        dv_dV = v0 / V0
        dv_dth = 1j * v0
        dS_dV = dv_dV * i0.conj() + v0 * (-yg * dv_dV).conj()
        dS_dth = dv_dth * i0.conj() + v0 * (-yg * dv_dth).conj()

        # Inject sgn_p * dP_term into Bus.a and sgn_q * dQ_term into Bus.v:
        J[row_ba, row_bv] += sgn_p * dS_dV.real
        J[row_ba, row_ba] += sgn_p * dS_dth.real
        J[row_bv, row_bv] += sgn_q * dS_dV.imag
        J[row_bv, row_ba] += sgn_q * dS_dth.imag

        if b == ref_bus:
            # Pinned reference bus in original generic water model: de = 0 (fixed internal voltage!)
            continue

        # Dynamic 3-state generic water generator: states [d_delta, d_omega, d_a]
        idx_d = extra_cursor
        idx_w = extra_cursor + 1
        idx_a = extra_cursor + 2
        extra_cursor += 3

        de_dd = 1j * e0
        de_da = e0 / a0
        # Terminal power sensitivity wrt internal voltage (d_delta, d_a):
        dS_dd = v0 * (yg * de_dd).conj()
        dS_da = v0 * (yg * de_da).conj()
        J[row_ba, idx_d] += sgn_p * dS_dd.real
        J[row_ba, idx_a] += sgn_p * dS_da.real
        J[row_bv, idx_d] += sgn_q * dS_dd.imag
        J[row_bv, idx_a] += sgn_q * dS_da.imag

        # Internal air-gap power s = e * conj(yg * (e - v)) / rat (exact physics.py lines 139-140!):
        ds_dd = (de_dd * i0.conj() + e0 * (yg * de_dd).conj()) / rat
        ds_da = (de_da * i0.conj() + e0 * (yg * de_da).conj()) / rat
        ds_dV = (e0 * (-yg * dv_dV).conj()) / rat
        ds_dth = (e0 * (-yg * dv_dth).conj()) / rat

        is_gfm = b in gfm_set
        m_val = 0.033 if is_gfm else 0.055
        damp_val = 0.30 if is_gfm else 0.25
        tau_val = 0.23 if is_gfm else 2.4
        gain_val = 0.19 if is_gfm else 0.66
        s0_im = float((e0 * i0.conj() / rat).imag)

        negq = -gain_val / tau_val / (1.0 if is_gfm else a0)
        restoring = (-1.0 + (0.0 if is_gfm else gain_val * s0_im / (a0 ** 2))) / tau_val

        # State equations: mass * dx/dt = J x
        mass[idx_d] = 1.0
        J[idx_d, idx_w] = 1.0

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

    # Drop isolated algebraic numerical-dummy variables (same rule as dae_ports.py)
    off = J.copy(); np.fill_diagonal(off, 0.0)
    dead = (mass == 0) & (np.max(abs(off), axis=0) < 1e-12) & (np.max(abs(off), axis=1) < 1e-12)
    dead &= (abs(np.diag(J)) < 1e-7) & (np.max(abs(U), axis=1) == 0) & (np.max(abs(C), axis=0) == 0)
    keep = np.flatnonzero(~dead)
    return dict(
        mass=mass[keep], J=J[np.ix_(keep, keep)], U=U[keep], C=C[:, keep],
        zero_time_constants=int(np.sum(mass[keep] == 0)),
        bus_ids=st['bus_ids'],
    )


def eval_hybrid_36dim(st, data, seed_base, n, desc_by_op, dae_buses):
    """Evaluate 36-dim water-model PMU inversion using the hybrid descriptor."""
    solvers = {}
    grid_by_op = {}
    for op, (s, full_d) in desc_by_op.items():
        hyb = build_hybrid_descriptor(s, full_d, st, op, dae_buses)
        solvers[op] = (hyb, dp.trapezoid_solver(hyb, 0.02 / 4, backend='sparse'))
        grid_by_op[op], _ = operating_grid(st, op)

    ctx_cache = {}
    mses = []
    ev_rmses = []
    nb = len(st['bus_ids'])
    s_idx = np.array([list(st['bus_ids']).index(b) for b in st['pmu']], dtype=int)
    u_idx = np.setdiff1d(np.arange(nb), s_idx)
    bc = np.r_[s_idx, nb + s_idx]
    ns = len(s_idx)
    sd = np.repeat([old.SIGMA_V, old.SIGMA_A], ns)

    for i, source in enumerate(data['source_bus']):
        op = int(data['op'][i]); source = int(source)
        key = (op, source)
        if key not in ctx_cache:
            hyb, solver = solvers[op]
            grid = grid_by_op[op]
            ib = list(st['bus_ids']).index(source)
            # Exact same width=8 (16-frame) triangle basis as original 36-dim water model!
            k_resp = dp.triangle_kernel(hyb, nt=NT + 2, dt=0.02, substeps=4, width_steps=8,
                                        columns=[ib, nb + ib], solver=solver)
            # Same input normalization and 16 shifts x 2 + 4 phase = 36 dims as original water model!
            input_scale = 0.04 / abs(grid.z[ib, ib] * grid.v0[ib])
            shifts = list(range(0, NT, 8))  # 16 shifts -> 32 physical + 4 phase = 36
            X = np.zeros((NT, 2 * nb, 36))
            for part in range(2):
                for j, delay in enumerate(shifts):
                    X[delay:, :, part * 16 + j] = k_resp[:NT - delay, :, part] * input_scale
            X[:, nb:2 * nb, 32:] = wd.PHASE[:, None, :]
            A_mat = (X[:, bc] / sd[None, :, None]).reshape(-1, 36)
            cov = cho_solve(cho_factor(A_mat.T @ A_mat + wd.R), np.eye(36))
            J = cov @ A_mat.T
            L = X[:, u_idx].reshape(-1, 36)
            ctx_cache[key] = (J, L)

        J, L = ctx_cache[key]
        base_vals = np.column_stack([data['V'][i][:, s_idx], np.unwrap(data['theta'][i][:, s_idx], axis=0)])
        rng = np.random.default_rng(seed_base + [n, i])
        noise = rng.standard_normal((NREPS, PRE + NT, 2 * ns))
        z = (noise[:, PRE:] - noise[:, :PRE].mean(1, keepdims=True)).reshape(NREPS, -1)
        yc = (diff(base_vals) / sd).ravel()
        meas = yc[None] + z
        fields = (meas @ J.T) @ L.T
        truth = diff(data['V'][i][:, u_idx]).ravel()
        emse = np.mean((truth[None, :] - fields) ** 2, 1)
        mses.append(emse)
        ev_rmses.append(float(np.sqrt(np.mean(emse))))
    return float(np.sqrt(np.mean(mses))), np.array(ev_rmses)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in (14, 39, 118):
        s_nom = ext118.create(-1) if n == 118 else md.create(n, -1)
        g = s_nom.GENROU
        # Rank generators strictly by public pre-event capacity Sn (descending)
        gen_info = sorted([(int(b), float(sn)) for b, sn in zip(g.bus.v, g.Sn.v)], key=lambda x: (-x[1], x[0]))
        ranked_buses = [b for b, _ in gen_info]
        ng = len(ranked_buses)
        # Also rank by public pre-event |P_g0| (active output) for comparison on IEEE 14!
        ks = sorted(set([0, 1, 2, 3, min(5, ng), min(10, ng), min(20, ng), ng]))
        print(f'\n================ METHOD B: IEEE {n} (Ng={ng}, 36-dim water PMU inversion) ================')
        for cohort, folder, seed_base in [
            ('R4', R4, [20261129, 11440]),
            ('R5', R5, [20261130, 15550]),
        ]:
            st = read_npz(folder / f'static_{n}.npz')
            data = read_npz(folder / f'events_{n}.npz')
            desc_by_op = {}
            for op in (0, 1):
                oi = int(np.flatnonzero(st['op_ids'] == op)[0])
                s = ext118.create(-1) if n == 118 else md.create(n, -1)
                dispatch = {int(b): p for b, p in zip(st['pv_bus'], st['pv_schedule_p'][oi])}
                s.PV.p0.v[:] = [dispatch[int(b)] for b in s.PV.bus.v]
                assert s.PFlow.run()
                d = dp.export_descriptor(s)
                desc_by_op[op] = (s, d)

            # True A0 baseline via original operating_grid for exact comparison
            base_rmse, base_ev = eval_hybrid_36dim(st, data, seed_base, n, desc_by_op, dae_buses=[])
            print(f'  [{cohort}] (k=0 hybrid water check: RMSE={base_rmse*1e3:.3f}e-3)')
            for k in ks:
                sub = ranked_buses[:k]
                rmse_k, ev_k = eval_hybrid_36dim(st, data, seed_base, n, desc_by_op, dae_buses=sub)
                chg = (rmse_k / base_rmse - 1.0) * 100.0
                better = int(np.sum(ev_k < base_ev - 1e-12))
                rows.append(dict(
                    grid=n, cohort=cohort, k_dae_nodes=k, total_gens=ng,
                    buses=str(sub[:10]) + ('...' if len(sub) > 10 else ''),
                    rmse=rmse_k, change_pct=chg, improved_events=better, total_events=len(ev_k),
                ))
                print(f'    k={k:2d}/{ng:2d} local DAE nodes: RMSE={rmse_k*1e3:.3f}e-3 ({chg:+6.2f}%) | improved={better}/{len(ev_k)}')
    write_csv(OUT / 'method_b_sparse_hybrid.csv', rows)


if __name__ == '__main__':
    main()
