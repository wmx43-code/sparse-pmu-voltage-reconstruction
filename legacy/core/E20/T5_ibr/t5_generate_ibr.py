"""Frozen-design ANDES smoke cohort on a NEW weighted WSCC9 topology.
No fitting, model selection, old waveforms, or R6/R7 scores. This is NOT an accuracy experiment.
Uses existing runtime read-only; -I -B required. Every run writes a NEW subdirectory.
GFL current limits/LVRT are represented by REECA1. Stock REGCV1 has NO current limiter.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import scipy
HERE = Path(__file__).resolve().parent
RUNTIME = Path('F:/claude1/tmp/review4/runtime')
sys.path.insert(0, str(HERE))
from t5_xlsx_reader import read_tables
sys.path.append(str(RUNTIME))
import andes
andes.config_logger(stream_level=40, file=False)

SEED = [20261201, 205, 9003]
PLAN = {
    'name': 'T5_NEW_WSCC9_FIXED_MECHANISM_SMOKE_v4',
    'instrumentation_amendment': 'v3 exposed stock z-buffer mismatch (60 allocated vs 89 input flags). v4 snapshots named control flags independently at each dae.store call; unchanged v2 physics',
    'engineering_amendment': 'v1 preserved: initialization failed because REECA1.PMAX is not automatically power-base converted; v2 uses 2.2 system pu = 1.1 device pu at Sn=200MVA',
    'purpose': 'fixed-design simulator/port instrumentation check; NOT authorized model training',
    'case': 'wscc9/wscc9.xlsx', 'topology_change': 'all non-transformer line x multiplied by 1.031',
    'sources': [5, 7], 'source_identity': '(weighted topology SHA256, bus ID), not bare bus number',
    'seed': SEED, 'on': 1.10, 'off': 1.27, 'tf': 3.0, 'tstep': 0.002,
    'sample_dt': 0.02, 'pmu_buses': [1, 4, 8],
    'shapes': [('small', 0.04, -0.08), ('medium', 0.15, -0.40), ('large', 0.40, -1.20)],
    'device_roles': {'1': 'GENROU constant mechanical/field inputs',
                     '2': 'GFL PLL2+REGCP1+REECA1; explicit current priority/LVRT',
                     '3': 'GFM REGCV1 VSG; NO stock current limiter'},
    'no_post_failure_rescaling': True, 'no_event_selection': True,
    'new_cohort_usage': 'quarantined mechanism data; never fit/select models without new authorization',
    'no_claims': ['real hardware', 'IBR generalization', 'GFM current-limited truth', 'four-arm RMSE improvement'],
}
DEVICE_ROWS = [
    ('GENROU', dict(idx='SG1', bus=1, gen=1, Sn=500., Vn=16.5, M=6., D=2.,
                    xd=1.9, xq=1.7, xd1=0.35, xq1=0.55, xd2=0.25, xq2=0.25,
                    xl=0.10, Td10=8., Td20=0.04, Tq10=0.8, Tq20=0.02)),
    ('PLL2', dict(idx='PLL2_GFL2', bus=2, Kp=0.10, Ki=1.0)),
    ('REGCP1', dict(idx='GFL2', bus=2, gen=2, Sn=200., Tg=0.03, pll='PLL2_GFL2',
                    Rrpwr=10., Brkpt=0.8, Zerox=0.4, Lvplsw=1., Lvpl1=1.1,
                    Volim=1.2, Lvpnt1=0.9, Lvpnt0=0.4, Iolim=0., Tfltr=0.02,
                    Khv=0.7, Iqrmax=10., Iqrmin=-10., Accel=0.)),
    ('REECA1', dict(idx='CTRL_GFL2', reg='GFL2', PFFLAG=0, VFLAG=0, QFLAG=0, PFLAG=0, PQFLAG=0,
                    Vdip=0.85, Vup=1.1, Trv=0.02, dbd1=-0.02, dbd2=0.02, Kqv=2.0,
                    Iqh1=1.1, Iql1=-1.1, Vref0=1.0, Iqfrz=0., Thld=0.0, Thld2=0.05,
                    Tp=0.05, QMax=1.1, QMin=-1.1, VMAX=1.1, VMIN=-1.1,
                    Kqp=1., Kqi=0.1, Kvp=1., Kvi=0.1, Vref1=1., Tiq=0.02,
                    dPmax=10., dPmin=-10., PMAX=2.2, PMIN=0., Imax=1.1, Tpord=0.02,
                    Vq1=0.0, Iq1=1.1, Vq2=0.4, Iq2=1.1, Vq3=0.8, Iq3=1.1, Vq4=1.2, Iq4=1.1,
                    Vp1=0.0, Ip1=0., Vp2=0.4, Ip2=0.5, Vp3=0.8, Ip3=1.1, Vp4=1.2, Ip4=1.1)),
    ('REGCV1', dict(idx='GFM3', bus=3, gen=3, Sn=100., M=6., D=15., kw=10., kv=0.02,
                    ra=0., xs=0.15, Tc=0.01, Kpvd=0.5, Kivd=0.02,
                    Kpvq=0.5, Kivq=0.02, KpId=0.2, KiId=0.01, KpIq=0.2, KiIq=0.01)),
]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def strict_add(s, model, row):
    data = {k: v for k, v in row.items() if k != 'uid'}
    unknown = sorted(set(data) - set(s.models[model].params))
    if unknown:
        raise ValueError(f'{model}: UNKNOWN parameters must never be silently ignored: {unknown}')
    s.add(model, data)

def build(tables, src, g, b, out):
    s = andes.System(no_undill=True, no_output=True, default_config=True,
                     output_path=str(out), autogen_stale=False)
    # Private read-only loader deliberately avoids undill(), whose fallback generates global files.
    if not s._load_calls():
        raise RuntimeError('Existing generated equations unavailable; no global code generation permitted')
    stale = s._find_stale_models()
    if stale:
        raise RuntimeError('Existing generated equations stale; create a separate approved local cache first')
    for model, rows in tables.items():
        if model not in s.models:
            raise ValueError(f'Unknown workbook sheet {model}')
        for row in rows:
            strict_add(s, model, row)
    for model, row in DEVICE_ROWS:
        strict_add(s, model, row)
    strict_add(s, 'Shunt', dict(idx='T5_PERT', bus=src, u=0, g=g, b=b))
    strict_add(s, 'Toggle', dict(idx='T5_ON', model='Shunt', dev='T5_PERT', t=PLAN['on']))
    strict_add(s, 'Toggle', dict(idx='T5_OFF', model='Shunt', dev='T5_PERT', t=PLAN['off']))
    s.setup()
    s.TDS.config.store_z = 0  # independent named snapshots below avoid the stock allocation/order mismatch
    s.TDS.config.tstep = PLAN['tstep']
    s.TDS.config.fixt = 1
    s.TDS.config.criteria = 0
    s.TDS.config.tf = PLAN['tf']
    s.TDS.config.save_mode = 'manual'
    return s

def install_named_flag_recorder(s):
    """Instance-only observer. No simulator source edits and no control-state mutation."""
    spec = [(model_name, key, pos, str(idx))
            for model_name in ('REGCP1','REECA1')
            for key in s.models[model_name]._input_z
            for pos,idx in enumerate(s.models[model_name].idx.v)]
    s._t5_flag_names = [f'{key} {name} {idx}' for name,key,pos,idx in spec]
    s._t5_flags = {}
    original_store = s.dae.store
    def snapshot():
        s._t5_flags[float(s.dae.t)] = np.array([
            float(s.models[name]._input_z[key][pos]) for name,key,pos,idx in spec])
    def observed_store():
        original_store()
        snapshot()
    s.dae.store = observed_store
    snapshot()


def sample(t, values, grid):
    return np.column_stack([np.interp(grid, t, col) for col in values.T])

def record(s, event_path):
    t = np.asarray(s.dae.ts.t, float)
    y, x = np.asarray(s.dae.ts.y, float), np.asarray(s.dae.ts.x, float)
    z = np.stack([s._t5_flags[float(tt)] for tt in t])
    # Never extend a failed trajectory by repeating its last value.
    last_sample = min(PLAN['tf'], float(t[-1]))
    target_t = np.arange(0., last_sample + 1e-10, PLAN['sample_dt'])
    V = sample(t, y[:, s.Bus.v.a], target_t)
    theta = sample(t, np.unwrap(y[:, s.Bus.a.a], axis=0), target_t)
    pcols = [s.GENROU.Pe.a[0], s.REGCP1.Pe.a[0], s.REGCV1.Pe.a[0]]
    qcols = [s.GENROU.Qe.a[0], s.REGCP1.Qe.a[0], s.REGCV1.Qe.a[0]]
    Pg, Qg = sample(t, y[:, pcols], target_t), sample(t, y[:, qcols], target_t)
    pll = sample(t, x[:, s.PLL2.am.a], target_t)
    active = (target_t >= PLAN['on']) & (target_t <= PLAN['off'])
    z_names = s._t5_flag_names
    if z.ndim != 2 or len(z_names) != z.shape[1]:
        raise RuntimeError('Independent discrete-state snapshot schema mismatch')
    z_meta = []
    if z.ndim == 2 and len(z):
        for j, name in enumerate(z_names):
            if j >= z.shape[1] or 'REECA1' not in name:
                continue
            z_meta.append({'name': name, 'start': float(z[0,j]), 'min': float(z[:,j].min()),
                           'max': float(z[:,j].max()), 'transitions': int(np.count_nonzero(np.diff(z[:,j])))})
    v2 = V[:, list(s.Bus.idx.v).index(2)]
    gfl_i_pu = np.abs(Pg[:,1] + 1j*Qg[:,1]) / np.maximum(v2, 1e-9) / 2.0
    result = dict(n_samples=len(target_t), final_time=float(t[-1]), min_voltage=float(V.min()),
                  fault_min_gfl_voltage=float(v2[active].min()) if active.any() else None,
                  peak_gfl_current_device_pu=float(gfl_i_pu.max()),
                  gfl_declared_current_limit_device_pu=1.1,
                  gfl_vdip_crossed=bool(np.any(v2[active] < 0.85)),
                  gfl_pll_max_relative_angle=float(np.max(np.abs(pll[:,0]-theta[:,list(s.Bus.idx.v).index(2)]))),
                  limiter_flags=z_meta, gfm_current_limiting='ABSENT in stock REGCV1',
                  scoring_status='mechanism instrumentation only; no prediction model scored')
    np.savez_compressed(event_path, t=target_t, V=V, theta=theta, Pg=Pg, Qg=Qg,
                        bus_ids=np.array(s.Bus.idx.v), gen_bus=np.array([1,2,3]),
                        pll_angle=pll, raw_t=t, raw_x=x, raw_y=y, raw_z=z,
                        x_names=np.array(s.dae.x_name), y_names=np.array(s.dae.y_name), z_names=np.array(z_names))
    core = [list(s.Bus.idx.v).index(b) for b in PLAN['pmu_buses']]
    stream = int(hashlib.sha256(event_path.name.encode('utf-8')).hexdigest()[:8],16)
    rng = np.random.default_rng(SEED+[stream])
    observation_path = event_path.with_name('pmu_'+event_path.name)
    np.savez_compressed(observation_path, t=target_t, pmu_buses=np.array(PLAN['pmu_buses']),
                        V=V[:,core]+0.01*rng.standard_normal((len(target_t),len(core))),
                        theta=theta[:,core]+0.01*rng.standard_normal((len(target_t),len(core))))
    result['pmu_artifact'] = observation_path.name
    result['truth_hidden_states_for_scoring_only'] = True
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE/'generation_run_001')
    ap.add_argument('--max-events', type=int, default=6, help='Prefix of predeclared jobs; never quality-selected')
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise ValueError('Only a new subdirectory under T5 is writable')
    out.mkdir(parents=True, exist_ok=False)
    case = Path(andes.get_case(PLAN['case']))
    tables = read_tables(case)
    for row in tables['Line']:
        if not row.get('trans', 0):
            row['x'] *= 1.031
    rng = np.random.default_rng(SEED)
    # Fixed random job ordering: every requested prefix is determined before any simulation.
    jobs = [dict(source=src, level=level, g=g, b=b) for src in PLAN['sources'] for level,g,b in PLAN['shapes']]
    order = rng.permutation(len(jobs))
    jobs = [jobs[int(j)] for j in order][:max(0, min(args.max_events, len(jobs))) ]
    topo_text = json.dumps(tables, sort_keys=True, ensure_ascii=False)
    manifest = dict(plan=PLAN, device_rows=DEVICE_ROWS, requested_jobs=jobs,
                    topology_sha256=hashlib.sha256(topo_text.encode('utf-8')).hexdigest(),
                    stock_case_sha256=sha(case), generator_sha256=sha(__file__),
                    parser_sha256=sha(HERE/'t5_xlsx_reader.py'), andes=andes.__version__,
                    numpy=np.__version__, scipy=scipy.__version__,
                    legacy_waveform_paths=[], training_performed=False)
    (out/'source_generator.py.txt').write_bytes(Path(__file__).read_bytes())
    (out/'source_xlsx_reader.py.txt').write_bytes((HERE/'t5_xlsx_reader.py').read_bytes())
    dump(out/'plan_before_generation.json', manifest)
    (out/'plan_before_generation.sha256').write_text(sha(out/'plan_before_generation.json')+'\n', encoding='ascii')
    dump(out/'topology_tables.json', tables)
    outcomes = []
    for index, job in enumerate(jobs):
        tick = time.perf_counter()
        rec = dict(index=index, **job, status='not_started')
        s = None
        try:
            s = build(tables, job['source'], job['g'], job['b'], out)
            if not s.PFlow.run():
                raise RuntimeError('Power flow did not converge')
            s.TDS.init()
            if not s.TDS.test_ok:
                raise RuntimeError('TDS initialization test failed')
            install_named_flag_recorder(s)
            ok = s.TDS.run()
            if not ok or s.dae.t < PLAN['tf']-1e-8 or not s.TDS.test_ok:
                raise RuntimeError(f'TDS failed: returned={ok} time={s.dae.t} test_ok={s.TDS.test_ok}')
            rec['solver_completed'] = True
            path = out/f'event_{index:02d}_b{job["source"]}_{job["level"]}.npz'
            rec.update(record(s, path))
            rec.update(status='completed', artifact=path.name, sha256=sha(path))
        except Exception as exc:
            rec.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
            if s is not None and float(s.dae.t) > 0:
                try:
                    partial = out/f'partial_{index:02d}_b{job["source"]}_{job["level"]}.npz'
                    rec['partial_diagnostics'] = record(s, partial)
                    rec['partial_artifact'] = partial.name
                    rec['partial_usage'] = 'invalid full-event outcome; diagnostic prefix ONLY'
                except Exception as capture_error:
                    rec['partial_capture_error'] = repr(capture_error)
        rec['elapsed_seconds'] = time.perf_counter()-tick
        outcomes.append(rec)
        dump(out/f'event_{index:02d}_audit.json', rec)
        print(index, job, rec['status'], rec.get('error', ''), flush=True)
    dump(out/'generation_summary.json', {'plan_sha256': sha(out/'plan_before_generation.json'),
                                       'jobs': outcomes, 'all_failures_retained': True,
                                       'four_arm_accuracy_test': 'NOT RUN; no authorized IBR training support'})
    print('Complete. New mechanism data only; no four-arm accuracy or generalization claim.', flush=True)

if __name__ == '__main__':
    main()
