"""Read ONLY NPZ headers and whitelisted source/device metadata; never waveforms/scores.
Run with the prescribed interpreter -I -B. Outputs must be a NEW directory below this script.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
META_KEYS = {'grid', 'op', 'source_bus', 'kind', 'bus_ids', 'gen_bus', 'edge_from', 'edge_to', 't', 'lim_changed'}

def header_only(zf, name):
    with zf.open(name) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version in ((2, 0), (3, 0)):
            shape, order, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f'Unsupported NPY header {version}')
    return {'shape': list(shape), 'dtype': str(dtype), 'fortran_order': order}

def inspect_npz(path):
    record = {'path': str(path.relative_to(EXP)), 'exists': path.is_file()}
    if not path.is_file():
        return record
    fields, metadata = {}, {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith('.npy'):
                continue
            key = name[:-4]
            fields[key] = header_only(zf, name)
            if key in META_KEYS:
                with zf.open(name) as stream:
                    a = np.lib.format.read_array(stream, allow_pickle=False)
                if key == 't':
                    metadata[key] = {'n': a.size, 'start': float(a.min()), 'end': float(a.max()),
                                     'median_dt': float(np.median(np.diff(a))) if a.size > 1 else None}
                elif key == 'lim_changed':
                    metadata[key] = {'count_flagged': int(np.count_nonzero(a)), 'n': int(a.size),
                                     'meaning': 'aggregate flags only; does not prove IBR current limiter activity'}
                else:
                    metadata[key] = np.unique(a).tolist()
    record.update(fields=fields, metadata=metadata,
                  waveform_payloads_read=False,
                  limiter_time_series_present=any(('limit' in k.lower() or k.startswith('z_')) for k in fields))
    return record

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE / 'metadata_run_001')
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise ValueError('Output must be a new subdirectory of T5_ibr')
    out.mkdir(parents=True, exist_ok=False)
    paths = []
    for label, folder in [('R4', 'E14_dev/R4_dev'),
                           ('D_mis_R5', 'E15/D_mis_dev')]:
        for n in (14, 39, 118):
            paths.append((label, EXP / folder / f'events_{n}.npz'))
    r6 = EXP / 'E18/R6'
    paths.extend([('historical_IBR_development_not_R4_whitelist', r6/'events_ibr39_dev.npz'),
                  ('already_scored_IBR_test_FORBIDDEN_FOR_TUNING', r6/'events_ibr39_r6_blind.npz')])
    records = []
    for label, path in paths:
        rec = inspect_npz(path)
        rec['role'] = label
        records.append(rec)
    report = {'audit_version': 1, 'read_policy': 'NPY headers plus exact metadata whitelist only',
              'whitelist': sorted(META_KEYS), 'records': records,
              'source_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'negative_claim_scope': 'Only listed cohorts and inspected generators; no universal claim about every disk file.'}
    (out/'inventory.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for r in records:
        print(r['role'], r['path'], 'source=', r.get('metadata', {}).get('source_bus'),
              'Vshape=', r.get('fields', {}).get('V', {}).get('shape'),
              'limiter_series=', r.get('limiter_time_series_present'))
    print('No waveforms, reconstructed predictions, or scored metrics were loaded.')

if __name__ == '__main__':
    main()
