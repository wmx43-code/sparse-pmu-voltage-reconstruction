"""Fifth prospective round (R5): parameter mismatch (±10%, ±20%) + limiter mode changes + new source positions.

Design:
  - True grid (ANDES nonlinear TDS) runs at fresh R5 operating points (1.5x redispatch),
    new source positions (12/12 disjoint from R4 on IEEE 39 & 118; both unseen buses included
    on IEEE 14), fresh switching times (1.49 / 2.17 s), and stronger amplitudes (hold 0.70 /
    Q/P=0.55; pulse 1.15 / Q/P=0.85) so controller limiter transitions occur genuinely and are
    audited per event.
  - Control-room public DAE is evaluated at three pre-locked mismatch levels on the EXACT SAME
    frozen 144 R5 ground-truth events:
      * 0%   (matched parameters — isolates new sources + stronger nonlinearity + limiter switching)
      * ±10% (inertia M, damping D/PSS KS, governor R/T1/T2/T3, exciter gains & time constants)
      * ±20% (same deterministic per-device sign pattern, doubled magnitude)
  - Evaluates BOTH:
      1. Water-model-as-target (36-dim original estimator) vs DAE baseline estimators (GLS, Ridge1, Ridge10)
      2. DAE-estimator-as-target (predicting whether adding 1 meter to DAE-Ridge10 itself helps or hurts)
  - Strict freeze protocol: static -> freeze lock.json -> generate 144 events -> predict ALL grids &
    mismatch levels and commit SHAs -> score -> independent check.
"""
from pathlib import Path
import os, sys, json, argparse
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')
import numpy as np
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

_EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_EXP_ROOT / 'E14'))
from gls_risk import *
sys.path.insert(0, str(_EXP_ROOT / 'cross_grid'))
import cross_run as first
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r4_dae_baseline import dae_estimator_context, prepare_dae_predictor, predict_dae_fast, score_dae_event_fast

HERE15 = Path(__file__).resolve().parent
OUT5 = HERE15 / 'D_mis_dev'
ON5, OFF5 = 1.49, 2.17
MISMATCH_LEVELS = (0.0, 0.10, 0.20)
SHIFT_MULT = 1.50
SHAPES5 = (('hold', 0.70, 0.55), ('pulse', 1.15, 0.85))
NOISE_SEED5 = [20261130, 15550]
BOOT_SEED5 = [20261130, 15551]
PERTURB_SEED5 = 20261130


def configure5():
    first.OUT = OUT5
    first.ON_CROSS, first.OFF_CROSS = ON5, OFF5


def perturb_system(s, n, delta, seed=PERTURB_SEED5):
    """Apply deterministic ±delta parameter mismatch to inertia, damping, governor, and exciter.

    Modifies only dynamic parameters (leaves pre-event power flow solution unchanged).
    """
    if delta == 0.0:
        return {}
    rng = np.random.default_rng([int(seed), int(n)])
    applied = {}

    def scale(mname, pname):
        if not hasattr(s, mname):
            return
        m = getattr(s, mname)
        if m.n == 0 or not hasattr(m, pname):
            return
        p = getattr(m, pname)
        v = np.asarray(p.v, float).copy()
        signs = rng.choice([-1.0, 1.0], size=len(v))
        nz = np.abs(v) > 0
        if nz.any():
            v[nz] = v[nz] * (1.0 + signs[nz] * delta)
            p.v[:] = v
            applied[f'{mname}.{pname}'] = dict(count=int(nz.sum()), delta=float(delta), signs=signs[nz].astype(int).tolist())

    # 1. Inertia & Damping
    scale('GENROU', 'M')
    if n == 39:
        # GENROU.D is identically 0 in IEEE 39; perturb PSS damping gain KS and add nonzero damping mismatch
        scale('IEEEST', 'KS')
        d_add = rng.uniform(0.5, 1.5, size=s.GENROU.n) * (2.0 * delta)
        s.GENROU.D.v[:] = np.asarray(s.GENROU.D.v, float) + d_add
        applied['GENROU.D_add'] = dict(count=int(s.GENROU.n), scale=float(2.0 * delta))
    else:
        scale('GENROU', 'D')

    # 2. Governor
    for gm in ('TGOV1', 'TGOV1N'):
        for gp in ('R', 'T1', 'T2', 'T3'):
            scale(gm, gp)

    # 3. Exciter
    for em, eps in [
        ('EXST1', ('KA', 'TA', 'TB', 'TC', 'KF', 'TF')),
        ('ESST3A', ('KA', 'TA', 'TB', 'TC', 'KM', 'KG', 'KP', 'KI')),
        ('IEEEX1', ('KA', 'TA', 'TE', 'KF1', 'TF1')),
        ('SEXS', ('K', 'TE', 'TB', 'TATB')),
    ]:
        for ep in eps:
            scale(em, ep)
    return applied


def mismatched_public_descriptor(st, op, delta):
    n = len(st['bus_ids'])
    oi = int(np.flatnonzero(st['op_ids'] == op)[0])
    s = ext118.create(-1) if n == 118 else md.create(n, -1)
    dispatch = {int(b): p for b, p in zip(st['pv_bus'], st['pv_schedule_p'][oi])}
    s.PV.p0.v[:] = [dispatch[int(b)] for b in s.PV.bus.v]
    applied = perturb_system(s, n, delta)
    if not s.PFlow.run():
        raise RuntimeError(f'Public mismatched PFlow failed: grid={n} op={op} delta={delta}')
    d = dp.export_descriptor(s)
    assert np.array_equal(d['bus_ids'], st['bus_ids']) and np.array_equal(d['gen_bus'], st['gen_bus'])
    actual = d['base_output'][:n] * np.exp(1j * d['base_output'][n:2 * n])
    expected = st['V0'][oi] * np.exp(1j * st['theta0'][oi])
    discrepancy = float(np.max(abs(actual - expected)))
    if discrepancy > 2e-6:
        raise ArithmeticError(('Mismatched public operating point discrepancy', n, op, delta, discrepancy))
    return d, discrepancy, applied


def select_r5_sources(bus_ids, r4_sources):
    r4_set = set(int(x) for x in r4_sources)
    all_b = [int(x) for x in bus_ids]
    unseen = [b for b in all_b if b not in r4_set]
    if len(unseen) >= 12:
        idx = np.rint(np.linspace(0, len(unseen) - 1, 12)).astype(int)
        chosen = [unseen[i] for i in idx]
    else:
        # Include ALL unseen buses + evenly spaced remainder from seen buses
        seen = [b for b in all_b if b in r4_set]
        need = 12 - len(unseen)
        idx = np.rint(np.linspace(0, len(seen) - 1, need)).astype(int)
        chosen = sorted(unseen + [seen[i] for i in idx])
    assert len(set(chosen)) == 12
    n_unseen = sum(b not in r4_set for b in chosen)
    return np.array(chosen, int), int(n_unseen)


def snapshot_limiters(s):
    snap = {}
    for idx, item in enumerate(s.antiwindups):
        key = f'aw_{idx}_{getattr(item, "owner", type(item)).__class__.__name__}_{getattr(item, "name", idx)}'
        snap[key] = (
            np.asarray(item.zi).astype(int).copy(),
            np.asarray(item.zl).astype(int).copy(),
            np.asarray(item.zu).astype(int).copy(),
        )
    for idx, item in enumerate(getattr(s, 'limiters', [])):
        key = f'lim_{idx}_{getattr(item, "owner", type(item)).__class__.__name__}_{getattr(item, "name", idx)}'
        snap[key] = (
            np.asarray(item.zi).astype(int).copy(),
            np.asarray(item.zl).astype(int).copy(),
            np.asarray(item.zu).astype(int).copy(),
        )
    return snap


def count_limiter_changes(s, pre_snap):
    """Compare discrete limiter flags at current TDS state vs pre-event snapshot."""
    cur = snapshot_limiters(s)
    changed_devices = 0
    changed_models = []
    for k, (zi0, zl0, zu0) in pre_snap.items():
        zi1, zl1, zu1 = cur[k]
        diff_mask = (zi0 != zi1) | (zl0 != zl1) | (zu0 != zu1)
        cnt = int(np.sum(diff_mask))
        if cnt > 0:
            changed_devices += cnt
            changed_models.append(f'{k}:{cnt}')
    return changed_devices, changed_models


def prepare_static():
    assert not (OUT5 / 'lock.json').exists(), 'Frozen R5 cohort cannot be regenerated'
    assert not any((OUT5 / f'events_{n}.npz').exists() for n in (14, 39, 118))
    OUT5.mkdir(parents=True, exist_ok=True)
    first_protocol = CROSS / 'E5_cross_lock/protocol.json'
    p0 = json.loads(first_protocol.read_text(encoding='utf-8'))
    r4_audit = json.loads((_EXP_ROOT / 'E14_dev/R4_dev/static_audit.json').read_text(encoding='utf-8'))
    shifts = {n: {b: SHIFT_MULT * value for b, value in vv.items()} for n, vv in p0['shifts'].items()}
    write_json(OUT5 / 'protocol.json', dict(
        cohort='R5 prospective parameter-mismatch, limiter-switching, and new-source-position confirmation',
        grids=[14, 39, 118],
        mismatch_levels=list(MISMATCH_LEVELS),
        mismatch_parameter_groups=['GENROU.M (inertia)', 'GENROU.D / IEEEST.KS (damping)',
                                   'TGOV1/TGOV1N R,T1,T2,T3 (governor)',
                                   'EXST1/ESST3A/IEEEX1/SEXS gains & time constants (exciter)'],
        perturb_seed=PERTURB_SEED5,
        shifts=shifts,
        dispatch_rule=f'{SHIFT_MULT}x first-panel feasible redispatch; two opposite dispatch states',
        pmu=p0['pmu'], on=ON5, off=OFF5,
        source_rule='Disjoint from R4 sources (12/12 unseen on IEEE 39 & 118; all unseen buses included on IEEE 14)',
        source_known=True, noise='unchanged E1 physical per-channel standard deviations',
        pre_frames=PRE, window_frames=NT, dt=0.02, noise_repeats=NREPS,
        noise_seed=NOISE_SEED5, bootstrap_seed=BOOT_SEED5,
        event_shapes=[list(x) for x in SHAPES5],
        events_per_grid=48, total_events=144, Q_primary=0.05, Q_sensitivity=0.01,
        thresholds=dict(sign=0.8, spearman=0.5),
        target_estimators=['water_36dim', 'dae_ridge10_68dim'],
        dae_baselines=['zero', 'water_base', 'dae_gls_lam0', 'dae_ridge_lam1', 'dae_ridge_lam10'],
        terminal_numerical_rule='All jobs: false TDS.run allowed only if |last_time - stop| <= 1e-10 s, TDS.test_ok, and all physical checks pass',
        static_preparation_utc=datetime.now(timezone.utc).isoformat(),
    ))
    configure5()
    jobs = []; audits = []; sources_by_grid = {}; unseen_counts = {}; mismatch_preflight = []
    for n in (14, 39, 118):
        first.configure(n)
        oldst = read_npz(CROSS / f'E5_cross_lock/static_{n}.npz')
        states = []
        for op in (0, 1):
            common, state = first.ext118.static_state(op, pmu=p0['pmu'][str(n)], shift=md.MW_SHIFT[n]) if n == 118 else md.static_state(n, op)
            states.append(state)
            audits.append(dict(grid=n, op=op, status='valid'))
        common.update(model_ratings=oldst['model_ratings'], model_gfm_bus=oldst['model_gfm_bus'])
        assert np.array_equal(common['bus_ids'], np.sort(common['bus_ids']))
        sources, n_unseen = select_r5_sources(common['bus_ids'], r4_audit['sources'][str(n)])
        sources_by_grid[str(n)] = sources.tolist()
        unseen_counts[str(n)] = n_unseen
        st_path = OUT5 / f'static_{n}.npz'
        np.savez_compressed(st_path, **common, **{k: np.stack([st[k] for st in states]) for k in states[0]})
        st_loaded = read_npz(st_path)
        # Verify pre-event mismatched descriptors are valid BEFORE locking
        for delta in MISMATCH_LEVELS:
            for op in (0, 1):
                d, disc, app = mismatched_public_descriptor(st_loaded, op, delta)
                mismatch_preflight.append(dict(
                    grid=n, op=op, delta=delta, discrepancy=disc,
                    pegged_pre_event=len(d['pegged_state_names']),
                    perturbed_groups=len(app),
                ))
        for op in (0, 1):
            meanload = float(np.sum(states[op]['Pload0'])) / n
            for source in sources:
                ib = list(common['bus_ids']).index(source)
                for level, (kind, factor, ratio) in enumerate(SHAPES5):
                    jobs.append((n, op, int(source), 'cross_grid_round5', level, kind,
                                 factor * meanload / states[op]['V0'][ib] ** 2, ratio))
        print(f'R5 static {n}: sources={sources.tolist()} (unseen_from_R4={n_unseen}/12)', flush=True)
    assert len(jobs) == 144
    write_json(OUT5 / 'jobs.json', jobs)
    write_json(OUT5 / 'static_audit.json', dict(
        states=audits, sources=sources_by_grid, unseen_from_R4=unseen_counts,
        mismatch_preflight=mismatch_preflight,
        files={str(OUT5 / f): sha(OUT5 / f) for f in ['protocol.json', 'jobs.json', 'static_14.npz', 'static_39.npz', 'static_118.npz']},
    ))


def freeze():
    assert not (OUT5 / 'lock.json').exists()
    assert not any((OUT5 / f'events_{n}.npz').exists() for n in (14, 39, 118))
    files = [
        Path(__file__).resolve(),
        HERE15 / 'r4_dae_baseline.py',
        _EXP_ROOT / 'E14/gls_risk.py',
        _EXP_ROOT / 'E13/exact_phase_risk.py',
        _EXP_ROOT / 'E11/dae_ports.py',
        _EXP_ROOT / 'E11/port_risk.py',
        OUT5 / 'protocol.json', OUT5 / 'jobs.json', OUT5 / 'static_audit.json',
        OUT5 / 'static_14.npz', OUT5 / 'static_39.npz', OUT5 / 'static_118.npz',
    ]
    deps = {str(f.resolve()): sha(f) for f in files}
    write_json(OUT5 / 'lock.json', dict(
        utc=datetime.now(timezone.utc).isoformat(),
        files=deps,
        mismatch_levels=list(MISMATCH_LEVELS),
        events_planned=144, grids=[14, 39, 118],
        final_data_absent=True,
    ))
    print('R5 LOCKED:', sha(OUT5 / 'lock.json'), flush=True)


def lock_check():
    path = OUT5 / 'lock.json'
    assert path.is_file(), 'Must freeze R5 before generating/predicting/scoring'
    lock = json.loads(path.read_text(encoding='utf-8'))
    for name, h in lock['files'].items():
        assert sha(name) == h, f'Lock mismatch: {name}'
    return lock


def simulate_r5(job):
    n, op, source, layer, level, kind, g, ratio = job
    configure5()
    first.configure(n)
    key = dict(grid=n, op=op, source_bus=source, source_stratum=layer, level=level, kind=kind,
               g=g, q_p_ratio=ratio, event_id=f'round5_cross{n}_d{op}_b{source}_{kind}_g{round(g*100)}_r{round(ratio*100)}')
    s = first.create_grid(n, op, (source, kind, g, ratio))
    idx = s.Shunt.idx.v.index('test_mixed_pulse')
    s.TDS.init()
    assert s.TDS.test_ok
    pre_lim = snapshot_limiters(s)
    status = []; terminal_checks = []
    lim_changed_mid = 0; lim_models_mid = []
    for stop in (1.60, 3.56):
        s.TDS.config.tf = stop
        returned = bool(s.TDS.run())
        last_time = float(s.dae.ts.t[-1])
        terminal_only = (not returned) and abs(last_time - stop) <= 1e-10
        terminal_checks.append(dict(requested=stop, returned=returned, last_time=last_time, endpoint_roundoff_accepted=terminal_only))
        assert (returned or terminal_only) and s.TDS.test_ok, f'TDS failed {key} at {stop}'
        c_now, m_now = count_limiter_changes(s, pre_lim)
        if c_now > lim_changed_mid:
            lim_changed_mid = c_now
            lim_models_mid = m_now
        status.append(int(s.Shunt.u.v[idx]))
    # Also detect any transient mid-trajectory discrete flag transition via s.dae.ts.z:
    zz = np.asarray(s.dae.ts.z) if hasattr(s.dae.ts, 'z') and len(s.dae.ts.z) > 0 else None
    ts_z_changes = int(np.sum(np.any(zz != zz[:1], axis=0))) if (zz is not None and zz.ndim == 2 and zz.shape[0] > 1) else 0
    lim_changed_mid = max(lim_changed_mid, ts_z_changes)
    ts = np.asarray(s.dae.ts.t)
    assert status == [1, int(kind == 'hold')] and ts[-1] > 3.54
    yy = np.asarray(s.dae.ts.y)
    sample = lambda a: np.stack([np.interp(md.TIMES, ts, c) for c in a.T], axis=1)
    v = sample(yy[:, s.Bus.v.a]); theta = sample(np.unwrap(yy[:, s.Bus.a.a], axis=0))
    order = np.argsort(s.GENROU.bus.v)
    gen = np.array(s.GENROU.bus.v, int)[order]
    pg = sample(yy[:, s.GENROU.Pe.a[order]]); qg = sample(yy[:, s.GENROU.Qe.a[order]])
    assert np.isfinite(np.column_stack([v, theta, pg, qg])).all()
    i1, i2, network = md.network_fields(s, v, theta); loads = md.load_fields(s, v); fixed = md.fixed_shunts(s, v)
    switched = np.zeros_like(loads)
    on = (md.TIMES > md.ON) & ((md.TIMES < md.OFF) if kind == 'pulse' else True)
    ib = md.bus_index(s, [source])[0]
    switched[:, ib] = (g + 1j * g * ratio) * v[:, ib] ** 2 * on
    injected = (pg + 1j * qg) @ md.scatter(s, gen) - loads - fixed - switched
    residual = injected - network; vc = v * np.exp(1j * theta)
    err_i = float(abs((injected / vc).conj() - (i1 @ md.scatter(s, s.Line.bus1.v) + i2 @ md.scatter(s, s.Line.bus2.v))).max())
    ep = float(abs(residual.real).max()); eq = float(abs(residual.imag).max())
    branch = md.independent_line_check(s, v, theta, i1, i2)
    drift = float(max(abs(v[:PRE] - v[:1]).max(), abs(theta[:PRE] - theta[:1]).max()))
    peak = float(abs(v[PRE:] - v[:PRE].mean(0)).max())
    assert max(ep, eq, err_i) < 2e-4 and branch < 5e-9 and drift < 1e-4 and peak > 1e-7, (key, ep, eq, err_i, branch, drift, peak)
    audit = dict(**key, status='valid', kcl_P_max=ep, kcl_Q_max=eq, kcl_I_max=err_i,
                 terminal_PQ_max=branch, pre_va_drift=drift, peak_voltage_change=peak,
                 final_time=float(ts[-1]),
                 limiter_transitions=int(lim_changed_mid),
                 limiter_models=';'.join(lim_models_mid),
                 endpoint_roundoff_accepted=any(t['endpoint_roundoff_accepted'] for t in terminal_checks),
                 terminal_checks=str(terminal_checks))
    arrays = dict(V=v, theta=theta, Qg=qg, Pg=pg, I_from=i1, I_to=i2, Qnet=network.imag, Pnet=network.real)
    return key, audit, arrays


def _job_run(job):
    try:
        return job, simulate_r5(job), None
    except Exception as exc:
        return job, None, repr(exc)


def generate():
    lock_check()
    configure5()
    jobs = json.loads((OUT5 / 'jobs.json').read_text(encoding='utf-8'))
    assert not any((OUT5 / f'events_{n}.npz').exists() for n in (14, 39, 118))
    records = {n: [] for n in (14, 39, 118)}; audits = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for job, result, error in pool.map(_job_run, jobs):
            if error:
                audits.append(dict(grid=job[0], status='failed', error=error, event=str(job)))
            else:
                key, a, arrays = result
                records[job[0]].append({**key, **arrays}); audits.append(a)
            print('R5 generated', len(audits), '/', len(jobs), audits[-1]['status'],
                  f"lim={audits[-1].get('limiter_transitions', 0)}", flush=True)
    fields = list(dict.fromkeys(k for a in audits for k in a))
    write_csv(OUT5 / 'solver_audit.csv', [{k: a.get(k, '') for k in fields} for a in audits])
    assert len(audits) == 144 and all(a['status'] == 'valid' for a in audits), 'R5 generation had failures; preserve audit!'
    lim_summary = {str(n): int(sum(a['limiter_transitions'] > 0 for a in audits if a['grid'] == n)) for n in (14, 39, 118)}
    for n, rows in records.items():
        assert len(rows) == 48
        out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        st = read_npz(OUT5 / f'static_{n}.npz')
        for k in ('bus_ids', 'gen_bus', 'edge_from', 'edge_to'):
            out[k] = st[k]
        out['t'] = md.TIMES
        np.savez_compressed(OUT5 / f'events_{n}.npz', **out)
    write_json(OUT5 / 'generation.json', dict(
        events=144, lock_sha=sha(OUT5 / 'lock.json'),
        event_sha={str(n): sha(OUT5 / f'events_{n}.npz') for n in records},
        events_with_limiter_transitions=lim_summary,
        no_event_filtering=True,
    ))
    print('R5 generation complete. Limiter transitions per grid:', lim_summary, flush=True)


def dtag(delta):
    return f'm{int(round(delta * 100)):02d}'


def predict_grid(n):
    """Predict & commit for all 3 mismatch levels (0%, ±10%, ±20%) on BOTH water and DAE-Ridge10 targets."""
    lock_check()
    st = read_npz(OUT5 / f'static_{n}.npz')
    data = read_npz(OUT5 / f'events_{n}.npz')
    for delta in MISMATCH_LEVELS:
        tag = dtag(delta)
        ds = {}; last = None
        ans_water = []; ans_dae = []; audits = []
        for i, source in enumerate(data['source_bus']):
            op = int(data['op'][i]); source = int(source); key = (op, source)
            if op not in ds:
                ds[op], disc, app = mismatched_public_descriptor(st, op, delta)
                audits.append(dict(op=op, discrepancy=disc, perturbed_groups=len(app)))
            if key != last:
                c_w, adds_w = context(st, op, source)
                Z, R, a_k = response_design(c_w, st, op, source, ds[op], width=4, substeps=4)
                p_gls, rank_audit = gls_posterior(c_w, Z)
                prep_w = prepare_finite_angle(c_w, p_gls, adds_w, st, op)
                c_dae, adds_dae = dae_estimator_context(c_w, Z, R, lam=10.0, need_adds=True)
                prep_dae = prepare_dae_predictor(c_dae, p_gls, adds_dae, st, op)
                audits.append(dict(op=op, source=source, identifiability=rank_audit))
                last = key
            ix = c_w['basecols'][:c_w['ns']]
            base = np.column_stack([data['V'][i][:, ix], np.unwrap(data['theta'][i][:, ix], axis=0)])
            obs = observe(c_w, base, NOISE_SEED5 + [n, i])
            y = obs['yc'][None] + obs['z']
            ans_water.append(finite_angle_coefficients(c_w, p_gls, y, adds_w, prep_w))
            ans_dae.append(predict_dae_fast(c_dae, p_gls, y, adds_dae, prep_dae))
            if (i + 1) % 12 == 0:
                print(f'R5 predict grid={n} {tag}: {i+1}/48', flush=True)
        for target_name, answers in (('water', ans_water), ('dae10', ans_dae)):
            pfile = OUT5 / f'predictions_{target_name}_{tag}_{n}.npz'
            np.savez_compressed(pfile, **{k: np.stack([r[k] for r in answers]) for k in answers[0]})
            write_json(OUT5 / f'prediction_commit_{target_name}_{tag}_{n}.json', dict(
                utc=datetime.now(timezone.utc).isoformat(),
                target=target_name, delta=delta, grid=n,
                prediction_sha=sha(pfile),
                event_sha=sha(OUT5 / f'events_{n}.npz'),
                lock_sha=sha(OUT5 / 'lock.json'),
                audits=audits if target_name == 'water' else [],
            ))


def score_grid(n):
    lock_check()
    # Require ALL 3 grids x 3 mismatch levels x 2 targets committed before scoring any grid!
    for j in (14, 39, 118):
        for delta in MISMATCH_LEVELS:
            for tname in ('water', 'dae10'):
                assert (OUT5 / f'prediction_commit_{tname}_{dtag(delta)}_{j}.json').exists(), (j, delta, tname)
    st = read_npz(OUT5 / f'static_{n}.npz')
    data = read_npz(OUT5 / f'events_{n}.npz')
    rng = np.random.default_rng(BOOT_SEED5 + [n])
    sources = np.unique(data['source_bus'])
    boot = [np.concatenate([np.flatnonzero(data['source_bus'] == s) for s in rng.choice(sources, len(sources), replace=True)]) for _ in range(2000)]
    sign = lambda z: np.where(z > TOL, 1, np.where(z < -TOL, -1, 0))

    # 1. Score ground-truth water-model moments ONCE (independent of DAE mismatch!)
    last = None; w_moments = []; w_base = []; w_exact = []; zero_mse = []
    for i, source in enumerate(data['source_bus']):
        key = (int(data['op'][i]), int(source))
        if key != last:
            c_w, adds_w = context(st, *key); last = key
        raw = old.channel_array(data, i)
        obs = observe(c_w, raw[:, c_w['basecols']], NOISE_SEED5 + [n, i])
        truth = diff(data['V'][i][:, c_w['hidden']]).ravel()
        zero_mse.append(np.full(NREPS, float(np.mean(truth ** 2))))
        bh, _, b, _ = score_event(c_w, obs, raw, truth, adds_w)
        w_moments.append(bh); w_base.append(b)
        z0 = c_w['L'] @ (c_w['J'] @ obs['yc']); e0 = truth - z0; gg = []
        for spec, a in zip(specs_for(c_w), adds_w):
            _, kind, q, cols = spec
            ya = (diff(raw[:, cols]) / old.sigmas(kind, q)).ravel()
            dl = c_w['L'] @ (a['Jb'] @ obs['yc'] + a['Je'] @ ya) - z0
            gg.append(float(2 * np.mean(e0 * dl) - np.mean(dl ** 2) + 2 * a['Bnoise'] - a['Hnoise']))
        w_exact.append(gg)
    w_bh = np.array(w_moments); w_base = np.array(w_base); w_exact = np.array(w_exact)
    w_rawgain = 2 * w_bh[:, :, :, 0] - w_bh[:, :, :, 1]
    cat = specs_for(c_w)

    all_metrics = []; baseline_rows = []
    for delta in MISMATCH_LEVELS:
        tag = dtag(delta)
        # Score water target under this mismatch level's predictions:
        pr_w = read_npz(OUT5 / f'predictions_water_{tag}_{n}.npz')
        w_corr = 2 * pr_w['alpha'] * w_bh[:, :, :, 0] - pr_w['alpha'] ** 2 * w_bh[:, :, :, 1]
        for kind, q in [('V', .05), ('I', .05), ('Q', .05), ('Q', .01)]:
            ids = [j for j, r in enumerate(cat) if r[1] == kind and r[2] == q]
            pp = pr_w['gain'][:, :, ids].mean((0, 1)); aa = w_exact[:, ids].mean(0)
            acc = float(np.mean(sign(pp) == sign(aa))); rho = float(spearmanr(pp, aa).statistic)
            bacc = [float(np.mean(sign(pr_w['gain'][ix][:, :, ids].mean((0, 1))) == sign(w_exact[ix][:, ids].mean(0)))) for ix in boot]
            brho = [float(spearmanr(pr_w['gain'][ix][:, :, ids].mean((0, 1)), w_exact[ix][:, ids].mean(0)).statistic) for ix in boot]
            risk = w_base[:, :, None] - w_corr[:, :, ids]
            all_metrics.append(dict(
                grid=n, mismatch=delta, target='water', kind=kind, q_sigma=q, meters=len(ids),
                actual_negative_meters=int(np.sum(aa < -TOL)),
                sign_accuracy=acc, spearman=rho, passes=bool(acc >= 0.8 and rho >= 0.5),
                sign_ci_lower=float(np.quantile(bacc, 0.025)), sign_ci_upper=float(np.quantile(bacc, 0.975)),
                rho_ci_lower=float(np.nanquantile(brho, 0.025)), rho_ci_upper=float(np.nanquantile(brho, 0.975)),
                event_mean_sign_accuracy=float(np.mean(sign(pr_w['gain'][:, :, ids].mean(1)) == sign(w_exact[:, ids]))),
                record_realized_sign_accuracy=float(np.mean(sign(pr_w['gain'][:, :, ids]) == sign(w_rawgain[:, :, ids]))),
                base_rmse=float(np.sqrt(w_base.mean())),
                full_rmse=float(np.sqrt((w_base[:, :, None] - w_rawgain[:, :, ids]).mean())),
                corrected_rmse=float(np.sqrt(risk.mean())),
                corrected_rmse_improvement=float(1 - np.sqrt(risk.mean() / w_base.mean())),
                harmful_correction_record_fraction=float(np.mean(w_corr[:, :, ids] < -TOL)),
            ))

        # Score DAE baselines (GLS, Ridge1, Ridge10) AND DAE-Ridge10-as-target under this mismatch:
        ds = {}; last = None
        d_bh = []; d_base = []; d_exact = []
        d_gls_mse = []; d_r1_mse = []
        for i, source in enumerate(data['source_bus']):
            op = int(data['op'][i]); source = int(source); key = (op, source)
            if op not in ds:
                ds[op], _, _ = mismatched_public_descriptor(st, op, delta)
            if key != last:
                c_w, _ = context(st, op, source)
                Z, R, _ = response_design(c_w, st, op, source, ds[op], width=4, substeps=4)
                cd0, _ = dae_estimator_context(c_w, Z, R, lam=0.0, need_adds=False)
                cd1, _ = dae_estimator_context(c_w, Z, R, lam=1.0, need_adds=False)
                cd10, ad10 = dae_estimator_context(c_w, Z, R, lam=10.0, need_adds=True)
                last = key
            raw = old.channel_array(data, i)
            obs = observe(c_w, raw[:, c_w['basecols']], NOISE_SEED5 + [n, i])
            y = obs['yc'][None] + obs['z']
            truth = diff(data['V'][i][:, c_w['hidden']]).ravel()
            t_norm2 = float(np.mean(truth ** 2))
            for cd_tmp, arr in ((cd0, d_gls_mse), (cd1, d_r1_mse)):
                g_t = (cd_tmp['L'].T @ truth) / len(cd_tmp['L'])
                c0_t = (y @ cd_tmp['iv']) @ cd_tmp['cov'].T
                arr.append(t_norm2 - 2.0 * (c0_t @ g_t) + np.einsum('bi,ij,bj->b', c0_t, cd_tmp['W'], c0_t))
            bh_d, b_d, ex_d = score_dae_event_fast(cd10, obs, raw, truth, ad10)
            d_bh.append(bh_d); d_base.append(b_d); d_exact.append(ex_d)
        d_bh = np.array(d_bh); d_base = np.array(d_base); d_exact = np.array(d_exact)
        d_rawgain = 2 * d_bh[:, :, :, 0] - d_bh[:, :, :, 1]
        pr_d = read_npz(OUT5 / f'predictions_dae10_{tag}_{n}.npz')
        d_corr = 2 * pr_d['alpha'] * d_bh[:, :, :, 0] - pr_d['alpha'] ** 2 * d_bh[:, :, :, 1]

        baseline_rows.append(dict(
            grid=n, mismatch=delta,
            zero_rmse=float(np.sqrt(np.mean(zero_mse))),
            water_base_rmse=float(np.sqrt(w_base.mean())),
            dae_gls_rmse=float(np.sqrt(np.mean(d_gls_mse))),
            dae_ridge1_rmse=float(np.sqrt(np.mean(d_r1_mse))),
            dae_ridge10_rmse=float(np.sqrt(d_base.mean())),
        ))

        for kind, q in [('V', .05), ('I', .05), ('Q', .05), ('Q', .01)]:
            ids = [j for j, r in enumerate(cat) if r[1] == kind and r[2] == q]
            pp = pr_d['gain'][:, :, ids].mean((0, 1)); aa = d_exact[:, ids].mean(0)
            acc = float(np.mean(sign(pp) == sign(aa))); rho = float(spearmanr(pp, aa).statistic)
            bacc = [float(np.mean(sign(pr_d['gain'][ix][:, :, ids].mean((0, 1))) == sign(d_exact[ix][:, ids].mean(0)))) for ix in boot]
            brho = [float(spearmanr(pr_d['gain'][ix][:, :, ids].mean((0, 1)), d_exact[ix][:, ids].mean(0)).statistic) for ix in boot]
            risk = d_base[:, :, None] - d_corr[:, :, ids]
            all_metrics.append(dict(
                grid=n, mismatch=delta, target='dae10', kind=kind, q_sigma=q, meters=len(ids),
                actual_negative_meters=int(np.sum(aa < -TOL)),
                sign_accuracy=acc, spearman=rho, passes=bool(acc >= 0.8 and rho >= 0.5),
                sign_ci_lower=float(np.quantile(bacc, 0.025)), sign_ci_upper=float(np.quantile(bacc, 0.975)),
                rho_ci_lower=float(np.nanquantile(brho, 0.025)), rho_ci_upper=float(np.nanquantile(brho, 0.975)),
                event_mean_sign_accuracy=float(np.mean(sign(pr_d['gain'][:, :, ids].mean(1)) == sign(d_exact[:, ids]))),
                record_realized_sign_accuracy=float(np.mean(sign(pr_d['gain'][:, :, ids]) == sign(d_rawgain[:, :, ids]))),
                base_rmse=float(np.sqrt(d_base.mean())),
                full_rmse=float(np.sqrt((d_base[:, :, None] - d_rawgain[:, :, ids]).mean())),
                corrected_rmse=float(np.sqrt(risk.mean())),
                corrected_rmse_improvement=float(1 - np.sqrt(risk.mean() / d_base.mean())),
                harmful_correction_record_fraction=float(np.mean(d_corr[:, :, ids] < -TOL)),
            ))
        print(f'R5 scored grid={n} {tag}', flush=True)

    write_csv(OUT5 / f'metrics_{n}.csv', all_metrics)
    write_csv(OUT5 / f'baselines_{n}.csv', baseline_rows)
    write_json(OUT5 / f'results_{n}.json', dict(baselines=baseline_rows, metrics=all_metrics, lock_sha=sha(OUT5 / 'lock.json')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['static', 'freeze', 'generate', 'predict', 'score'])
    ap.add_argument('--grid', type=int)
    args = ap.parse_args()
    if args.stage == 'static':
        prepare_static()
    elif args.stage == 'freeze':
        freeze()
    elif args.stage == 'generate':
        generate()
    elif args.stage == 'predict':
        predict_grid(args.grid)
    elif args.stage == 'score':
        score_grid(args.grid)
