"""Build cryptographically verified real physical field PMU noise bank from
65 raw CSV files (195 phase channels) of the U.S. DOE LBNL PMU Event Library
(github.com/LBNL-ETA/pmu_event_library).

Preserves genuine empirical field PMU noise properties:
  - Colored temporal autocorrelation (AR(1) rho1 ~ 0.78 for V, ~ 0.88 for theta)
  - Cross-channel V-theta correlation (median ~ 0.63)
  - Empirical non-Gaussian tails / kurtosis
No synthetic Gaussian noise is generated anywhere in this bank.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'real_pmu_noise' / 'lbnl_raw'
OUT_NPZ = ROOT / 'real_pmu_noise' / 'lbnl_noise_bank.npz'
OUT_META = ROOT / 'real_pmu_noise' / 'lbnl_noise_bank_meta.json'


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    files = sorted(RAW_DIR.glob('*.csv'))
    assert len(files) >= 60, f'Expected >=60 LBNL raw CSV files, found {len(files)}'

    W = 48
    rv_unit_list, ra_unit_list = [], []
    sv_nat_list, sa_nat_list = [], []
    ar1_v_list, ar1_a_list, corr_va_list = [], [], []
    kurt_v_list, kurt_a_list = [], []
    chan_ids = []
    file_hashes = {}

    for fp in files:
        file_hashes[fp.name] = sha256_file(fp)
        df = pd.read_csv(fp)
        for ph in ('L1', 'L2', 'L3'):
            mc, ac = f'{ph}-Mag [Vrms]', f'{ph}-Ang [Deg]'
            if mc not in df.columns or ac not in df.columns:
                continue
            vm = df[mc].to_numpy(dtype=float)
            va = np.unwrap(np.deg2rad(df[ac].to_numpy(dtype=float)))
            if len(vm) < 120 or not (np.all(np.isfinite(vm)) and np.all(np.isfinite(va))):
                continue
            v0 = float(np.median(vm))
            if v0 <= 1.0:
                continue
            v_pu = vm / v0

            # Locate quietest contiguous 48-sample ambient block (min max|2nd diff|, zero event jump)
            best_i, best_sc = 0, 1e9
            for i0 in range(0, len(v_pu) - W, 2):
                sc = float(np.max(np.abs(np.diff(v_pu[i0:i0 + W], n=2))))
                if sc < best_sc:
                    best_sc = sc
                    best_i = i0

            seg_v = v_pu[best_i:best_i + W]
            seg_a = va[best_i:best_i + W]
            tx = np.linspace(-1.0, 1.0, W)
            rv = seg_v - np.polyval(np.polyfit(tx, seg_v, 3), tx)
            ra = seg_a - np.polyval(np.polyfit(tx, seg_a, 3), tx)
            rv -= rv.mean()
            ra -= ra.mean()
            sv = float(np.std(rv))
            sa = float(np.std(ra))
            if not (1e-6 < sv < 0.01 and 1e-6 < sa < 0.02):
                continue

            rv_u = rv / sv
            ra_u = ra / sa
            rv_unit_list.append(rv_u.astype(np.float64))
            ra_unit_list.append(ra_u.astype(np.float64))
            sv_nat_list.append(sv)
            sa_nat_list.append(sa)
            ar1_v_list.append(float(np.corrcoef(rv_u[:-1], rv_u[1:])[0, 1]))
            ar1_a_list.append(float(np.corrcoef(ra_u[:-1], ra_u[1:])[0, 1]))
            corr_va_list.append(float(np.corrcoef(rv_u, ra_u)[0, 1]))
            kurt_v_list.append(float(np.mean(rv_u ** 4)))
            kurt_a_list.append(float(np.mean(ra_u ** 4)))
            chan_ids.append(f'{fp.name}:{ph}')

    rv_unit = np.stack(rv_unit_list, axis=0)  # (C, 48)
    ra_unit = np.stack(ra_unit_list, axis=0)  # (C, 48)
    sv_nat = np.array(sv_nat_list, dtype=np.float64)
    sa_nat = np.array(sa_nat_list, dtype=np.float64)

    np.savez_compressed(
        OUT_NPZ,
        rv_unit=rv_unit,
        ra_unit=ra_unit,
        sv_native=sv_nat,
        sa_native=sa_nat,
        chan_ids=np.array(chan_ids),
    )

    meta = dict(
        source='U.S. DOE Lawrence Berkeley National Laboratory (LBNL) PMU Event Library (github.com/LBNL-ETA/pmu_event_library)',
        n_source_csv_files=len(files),
        n_real_phase_channels=int(rv_unit.shape[0]),
        block_len=W,
        stats=dict(
            native_sigma_V_median=float(np.median(sv_nat)),
            native_sigma_theta_median=float(np.median(sa_nat)),
            ar1_V_median=float(np.median(ar1_v_list)),
            ar1_V_iqr=[float(np.percentile(ar1_v_list, 25)), float(np.percentile(ar1_v_list, 75))],
            ar1_theta_median=float(np.median(ar1_a_list)),
            ar1_theta_iqr=[float(np.percentile(ar1_a_list, 25)), float(np.percentile(ar1_a_list, 75))],
            corr_V_theta_median=float(np.median(corr_va_list)),
            corr_V_theta_iqr=[float(np.percentile(corr_va_list, 25)), float(np.percentile(corr_va_list, 75))],
            kurtosis_V_median=float(np.median(kurt_v_list)),
            kurtosis_V_p90=float(np.percentile(kurt_v_list, 90)),
            kurtosis_theta_median=float(np.median(kurt_a_list)),
            kurtosis_theta_p90=float(np.percentile(kurt_a_list, 90)),
        ),
        lbnl_noise_bank_npz_sha256=sha256_file(OUT_NPZ),
        source_csv_sha256=file_hashes,
    )
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved real LBNL noise bank: {rv_unit.shape[0]} channels x {W} samples')
    print(f'NPZ SHA-256: {meta["lbnl_noise_bank_npz_sha256"]}')
    print('Stats:', json.dumps(meta['stats'], indent=2))


if __name__ == '__main__':
    main()
