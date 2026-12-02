# Dynamic Voltage Reconstruction from Sparse Synchrophasors — Code and Blind-Test Locks

Code, preregistration protocols, SHA-256 lock files, and audit results for the manuscript

> Mingxiang Wang (Zhejiang University of Technology, Hangzhou, China), *"Dynamic Voltage Reconstruction from Sparse Synchrophasors via a Black-Box Port Backbone and a Spatio-Temporal Graph Residual Field,"* submitted to *IEEE Transactions on Power Systems*.

The large simulated event files (30 `*.npz` files, 566 MB raw / 461 MB compressed across 5 modular zip archives) are archived on Zenodo at **[https://doi.org/10.5281/zenodo.24752824](https://doi.org/10.5281/zenodo.24752824)**. Their SHA-256 hashes, with the exact paths where they belong, are listed in [`DATA_MANIFEST.sha256`](DATA_MANIFEST.sha256).

## Lean proofs for the reconstruction model

The model has thirteen machine-checked theorems in Lean 4.19.0 with mathlib v4.19.0. The proof source and a theorem-by-theorem guide are in [formal/VoltageReconstruction.lean](formal/VoltageReconstruction.lean) and [formal/README.md](formal/README.md).

| Result in the revised manuscript | What Lean verifies |
|---|---|
| Representation error on hidden buses (Proposition 1) | On fixed scoring rows, least-squares orthogonality splits squared error into the representation floor and the fitting error. For finite probability laws, the latter separates into squared bias and variance, with a coordinate expansion of the covariance trace. A two-row counterexample shows why the floor can change when a new PMU changes which buses are scored. |
| Precision ordering and placement (Proposition 2 and the interpolation identity) | Adding measurement rows with the basis and regularization fixed decreases the inverse-precision quadratic form. An interpolant that reproduces the chosen basis acts only on the component outside that basis. |
| Passive-bus current balance | A correction in the kernel of the passive-bus constraint preserves the backbone's KCL residual. Exact balance of the combined estimate therefore requires a balanced backbone. |
| Residual solver and gate | The scalar modal update minimizes its frozen positive quadratic, the Rayleigh coefficient is invariant to eigenvector sign, the edge operator is invariant under the stated whitening conditions, and closing the gate returns the backbone. |

The proofs use exact real arithmetic with explicit hypotheses. Floating-point solver accuracy and event-level performance are assessed separately by the R8 and R9 evaluations. The archived solver uses a different modal contraction from the Rayleigh coefficient.

To check the proofs from the repository root with Elan installed, run

```sh
cd formal
lake update
lake exe cache get
lake build
lake env lean -DwarningAsError=true VoltageReconstruction.lean
```

## Blind-test locks cited in the paper

| Test | Method lock | Data lock | Prediction lock |
|---|---|---|---|
| R8 v3.1 (IEEE 14/39/118, IEEE 39 with 30% IBR; 408 events) | `6ec3298f…` | `7c204f02…` | `5617ec6d…` |
| R9 (WECC-243, DOE LBNL PMU noise; 96 events) | `2bf20b1e…` | `eaf8219a…` | `fef92af3…` |

| Lock | File |
|---|---|
| R8 method lock and protocol | `method/r8_prereg_v3.1/r8_v3.1_method_lock.json`, `r8_v3.1_protocol.md` (v3 → v3.1 change log in the same folder) |
| R8 data lock | `method/r8_blind_run/data/r8_data_lock.json` |
| R8 prediction lock and verdict | `method/r8_blind_run/r8_pred_lock.json`, `r8_v31_final_verdict.json` |
| R9 method lock and protocol | `method/r9_wecc243/prereg/r9_method_lock.json`, `r9_protocol.md` |
| R9 data lock | `method/r9_wecc243/blind_data/r9_data_lock.json` |
| R9 prediction lock and verdict | `method/r9_wecc243/r9_pred_lock.json`, `r9_final_verdict.json` |
| LBNL noise bank | `method/r9_wecc243/real_pmu_noise/lbnl_noise_bank.npz` (`b49d9b9a0900…`) |

Check all of them with

```bash
python verify_locks.py
```

The locks hash file text with **LF** line endings (`*_sha_lf` in the lock files). `verify_locks.py` normalises line endings first. A plain `sha256sum -c` on the `.sha256` sidecars of the JSON lock files can report a false mismatch on a CRLF checkout. `.gitattributes` turns off line-ending conversion, so a clone gets the files exactly as frozen.

## What changed for this public release

The code was developed in a working tree with internal (Chinese-language) folder names. For this release the folders and files were renamed to the English layout below. Renaming does not change any content hash.

Three locked code files hard-code folder names in path strings, so those lines had to change:

- `method/e21_common.py`
- `method/e21_ibr30_benchmark.py`
- `method/r9_wecc243/step4_eval_r9_oneshot.py`

Only path strings (and the matching folder names in comments and in the forbidden-path guard) were edited. The frozen versions are kept byte-for-byte in [`locked_originals/`](locked_originals), and their hashes are the ones recorded in the locks. To see the edits:

```bash
git diff --no-index locked_originals/method/e21_common.py method/e21_common.py
```

All other locked files, lock JSONs, protocols and result files are unchanged. Their **contents** are as frozen, so some of them (protocols, lock JSONs, earlier development reports) are written in Chinese and refer to the original folder names.

## Repository layout

| Folder | Content |
|---|---|
| `method/` | Main method: `e21_wave3d.py` (graph residual field: `Port` = correction in the passive-bus KCL null space, `Full` = soft KCL, radial EB gate, weighted Q-DEIM), `e21_nl_port.py`, `e21_nl_replay.py`, `e21_shred_baseline.py` (GRU/ESN-SHRED baselines), development scripts, `results/` |
| `method/r8_prereg_v3/`, `method/r8_prereg_v3.1/` | R8 preregistration, method locks and evaluation template |
| `method/r8_blind_run/` | R8 one-shot blind run: `step1` (train and freeze SHRED), `step2` (generate blind data), `step3` (one-shot evaluation), `posthoc_r8_audit.py`; blind data go in `data/` |
| `method/r9_wecc243/` | R9 WECC-243 blind run: `cases/` (NREL/PNNL WECC 240-bus model files), `prereg/`, `build_lbnl_noise_bank.py`, `step1`–`step4`, `posthoc_r9_audit.py`, `real_pmu_noise/`; data go in `dev_data/` and `blind_data/` |
| `experiments/` | Exploratory and diagnostic experiments for the TPWRS submission: noise sweep (`exp_p03`), linearized true-parameter KF-UI comparison (`exp_p04`), post-hoc nadir metrics and timing (`exp_p12_p13`), reviewer-defense diagnostics (`diag_reviewer_defenses.py` / `reviewer_defenses_diag.json`: approximate variance-ratio online $\hat{\sigma}_V$ gate, true-50 Hz resampled LBNL noise, WECC Bus 2617 clearing-edge decomposition, and ANDES IBR30 Bus 37 `REGCV1` timestep audit), figure scripts (`plot_fig1_fig2_fig4.py`, `plot_fig3_noise_oracle_cdf.py`), and result JSONs |
| `legacy/core/` | Earlier modules (numbered `E1`–`E20`, `cross_grid`) that the black-box backbone (`E20/T4_backbone`, `E20/T6_pal`) and the R8 data and evaluation pipeline import. Development data go in `E14_dev/R4_dev/`, `E15/D_mis_dev/`, `E20/D_deep_dev/` and `E18/R6/` |
| `legacy/aux_*/` | Small helper modules from the same earlier work, imported by `legacy/core` |
| `locked_originals/` | Frozen versions of the three path-edited locked files |

The legacy modules are included for traceability, so that every import of the method can be resolved. They are not needed to re-score R8 or R9 from the locked predictions.

## Environment

Python 3.11+ with the packages in [`requirements.txt`](requirements.txt). The experiments used ANDES 1.10.1 for the phasor-domain simulations.

All timings in the paper were measured single-threaded:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Reproducing

1. Download all 5 dataset zip archives (`part1_*.zip`–`part5_*.zip`) from Zenodo (<https://doi.org/10.5281/zenodo.24752824>) and unpack them at the repository root, so each `*.npz` lands at the path listed in `DATA_MANIFEST.sha256`.
2. Check the data: `sha256sum -c DATA_MANIFEST.sha256`
3. Check the locks: `python verify_locks.py`
4. Re-score R9 from the locked predictions: `python method/r9_wecc243/posthoc_r9_audit.py`
5. Run the exploratory and diagnostic experiments, for example `python experiments/exp_p03_noise_sweep.py` or `python experiments/diag_reviewer_defenses.py`

Known limitations:

- Some scripts insert a machine-specific folder into `sys.path` (for example `F:/claude1/tmp/review4/runtime`). On other machines this has no effect; install the packages from `requirements.txt` instead. These lines sit in frozen files and were left unchanged.
- The raw LBNL CSV files are not redistributed. To rebuild the noise bank, download them from <https://github.com/LBNL-ETA/pmu_event_library> into `method/r9_wecc243/real_pmu_noise/lbnl_raw/`.

## Data sources

- ANDES — Cui, Li, Tomsovic, "Hybrid symbolic-numeric framework for power system modeling and analysis," IEEE TPWRS, 2021.
- NREL/PNNL 240-bus WECC test system (Yuan et al., 2020).
- DOE / LBNL Distribution µPMU Event Library: <https://github.com/LBNL-ETA/pmu_event_library>

## License

MIT, see [`LICENSE`](LICENSE).
