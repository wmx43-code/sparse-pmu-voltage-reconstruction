"""R9 Step 3: Verify R9 Method Freeze Lock, then Generate 96 Brand-New Unseen WECC 243-Bus
Mixed-ZIP Blind Events (24 unseen non-PMU sources x 4 bands, shifted ops 0.95x / 1.04x,
clearing 0.22 s) and Issue Cryptographic Data Lock r9_data_lock.json.
"""
from __future__ import annotations
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

R9_ROOT = Path(__file__).resolve().parent
E21_ROOT = R9_ROOT.parent
sys.path.insert(0, str(R9_ROOT))
sys.path.insert(0, str(E21_ROOT))
sys.path.insert(0, 'F:/claude1/tmp/review4/runtime')

import r9_wecc240_common as rc
from step1_wecc240_dev_and_freeze import sim_one_event

FREEZE_DIR = R9_ROOT / 'prereg'
LOCK_JSON = FREEZE_DIR / 'r9_method_lock.json'
BLIND_DIR = R9_ROOT / 'blind_data'
BLIND_DIR.mkdir(parents=True, exist_ok=True)
BLIND_NPZ = BLIND_DIR / 'events_r9_wecc240_blind.npz'
DATA_LOCK = BLIND_DIR / 'r9_data_lock.json'


def main():
    assert LOCK_JSON.exists(), 'Freeze R9 protocol first via step2_freeze_r9_protocol.py!'
    if DATA_LOCK.exists():
        raise RuntimeError('[R9 GUARD] r9_data_lock.json already exists! Blind data is immutable.')

    lock = json.loads(LOCK_JSON.read_text(encoding='utf-8'))
    lock_sha = rc.sha256_lf(LOCK_JSON)
    # Verify frozen code integrity before generating blind data
    for fname, exp_sha in lock['frozen_code_sha256_lf'].items():
        p = (E21_ROOT / fname) if fname.startswith('e21_') else (R9_ROOT / fname)
        got = rc.sha256_lf(p)
        assert got == exp_sha, f'Frozen code mismatch for {fname}: {got} != {exp_sha}'

    blind_srcs = lock['disjoint_sources']['r9_blind_sources_24']
    dev_srcs = lock['disjoint_sources']['dev_sources_24']
    assert len(set(blind_srcs) & set(dev_srcs)) == 0, 'Source leakage detected!'

    t0 = time.time()
    # Alternate shifted operating points op=1 (0.95x) and op=2 (1.04x) across the 24 unseen sources
    tasks = []
    for idx_s, src in enumerate(blind_srcs):
        op = 1 if (idx_s % 2 == 0) else 2
        for band in rc.BANDS:
            tasks.append((op, int(src), band, 0.22))

    print(f'=== R9 Step 3: Generating {len(tasks)} unseen WECC 243-bus Mixed-ZIP blind events ===', flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(sim_one_event, t): t for t in tasks}
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            if r is not None:
                recs.append(r)
            if done % 16 == 0 or done == len(tasks):
                print(f'  R9 blind sim progress: {done}/{len(tasks)} (ok={len(recs)}, elapsed={time.time()-t0:.1f}s)', flush=True)

    b_ord = {b: i for i, b in enumerate(rc.BANDS)}
    recs.sort(key=lambda r: (r['source_bus'], b_ord[r['band']]))
    assert len(recs) == len(tasks), f'Only {len(recs)}/{len(tasks)} R9 blind events succeeded!'

    ev_dict = dict(
        op=np.array([r['op'] for r in recs], dtype=int),
        source_bus=np.array([r['source_bus'] for r in recs], dtype=int),
        band=np.array([r['band'] for r in recs]),
        xf=np.array([r['xf'] for r in recs], dtype=float),
        rf=np.array([r['rf'] for r in recs], dtype=float),
        dip=np.array([r['dip'] for r in recs], dtype=float),
        min_v=np.array([r['min_v'] for r in recs], dtype=float),
        V=np.stack([r['V'] for r in recs], axis=0),
        A=np.stack([r['A'] for r in recs], axis=0),
    )
    np.savez_compressed(BLIND_NPZ, **ev_dict)

    band_summary = {}
    for b in rc.BANDS:
        m = ev_dict['band'] == b
        band_summary[b] = dict(
            count=int(m.sum()),
            dip_min=round(float(ev_dict['dip'][m].min()), 4),
            dip_median=round(float(np.median(ev_dict['dip'][m])), 4),
            dip_max=round(float(ev_dict['dip'][m].max()), 4),
        )
        print(f'  R9 Blind {b:10s}: {band_summary[b]}', flush=True)

    dlock = dict(
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        r9_freeze_lock_sha_lf=lock_sha,
        shred_frozen_sha256=lock['frozen_assets_sha256']['r9_shred_frozen_wecc240.pkl'],
        lbnl_noise_bank_sha256=lock['frozen_assets_sha256']['lbnl_noise_bank.npz'],
        blind_events_file='events_r9_wecc240_blind.npz',
        blind_events_sha256=rc.sha256_file(BLIND_NPZ),
        n_events=len(recs),
        n_unseen_sources=len(blind_srcs),
        op_counts={'op1_0.95x': int((ev_dict['op'] == 1).sum()), 'op2_1.04x': int((ev_dict['op'] == 2).sum())},
        band_summary=band_summary,
    )
    DATA_LOCK.write_text(json.dumps(dlock, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'R9 Data Lock issued in {time.time()-t0:.1f}s: LF SHA-256 = {rc.sha256_lf(DATA_LOCK)}', flush=True)


if __name__ == '__main__':
    main()
