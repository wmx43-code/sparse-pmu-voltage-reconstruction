"""Generate cryptographic SHA-256 freeze lock for R8 v3.1
BEFORE generating or reading any R8 confirmation blind data.
Preserves R8_v3_* completely untouched and links cryptographically to R8 v3 SHA.
"""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path

E21_ROOT = Path(__file__).resolve().parent.parent
R8_V3_DIR = E21_ROOT / 'r8_prereg_v3'
R8_V31_DIR = Path(__file__).resolve().parent


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def sha256_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    code_files = [
        E21_ROOT / 'e21_common.py',
        E21_ROOT / 'e21_nl_port.py',
        E21_ROOT / 'e21_wave3d.py',
        E21_ROOT / 'e21_nl_replay.py',
        E21_ROOT / 'e21_ibr30_benchmark.py',
        E21_ROOT / 'e21_shred_baseline.py',
        R8_V3_DIR / 'r8_v3_eval_template.py',
    ]
    hashes = {}
    for p in code_files:
        assert p.exists(), f'Missing code file: {p}'
        hashes[p.name] = dict(
            sha256_lf=sha256_lf(p),
            sha256_raw=sha256_raw(p),
            bytes=p.stat().st_size,
        )

    v3_lock_sha = sha256_lf(R8_V3_DIR / 'r8_v3_method_lock.json')
    v3_proto_sha = sha256_lf(R8_V3_DIR / 'r8_v3_protocol.md')

    freeze_obj = dict(
        schema='E21-R8-v3.1-PreRegistration-Freeze',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        r8_data_generated_at_freeze=False,
        upstream_chain=dict(
            r8_v2_freeze_sha='3aa7cb9dbbcd885ca1a0e9870a5ca3f8a1c842bb77b05843429ba06cb14b70ec',
            r8_v3_freeze_sha_lf=v3_lock_sha,
            r8_v3_protocol_sha_lf=v3_proto_sha,
        ),
        primary_arm=dict(
            name='3D-STGW(Port) on R4-LOO-Gated Linear BB Backbone',
            note='Closed-loop Lur_e-NLPort is NOT in the primary arm pending network-level LOO gating.',
            applies_to=['IEEE-14', 'IEEE-39', 'IEEE-118', 'IEEE-39-IBR30'],
            hyperparameters=dict(
                lam0=0.35,
                alpha_t=18.0,
                alpha_disp=4.0,
                eps0=0.08,
                beta_theta=0.35,
                z_eb=2.0,
                tau_g=0.055,
                delta_g=0.025,
                angle_override_rho_a=8.0,
                collapse_pmu_v_thresh=0.50,
                collapse_base_bounds=[0.20, 1.80],
            ),
        ),
        secondary_arms=[
            dict(
                name='3D-STGW(Full-SoftKCL-IRLS)',
                role='general_non_constant_Z_secondary',
                hyperparameters=dict(
                    lam0=0.35, alpha_t=18.0, mu_kcl=50.0,
                    lam_src=0.12, irls_steps=2, eps0=0.08, z_eb=2.0,
                ),
            ),
            dict(
                name='Lur_e-NLPort (Single-Port Offline Nonlinear Identification)',
                role='single_port_holdout_only_pending_network_loo_gate',
                hyperparameters=dict(
                    kappa_q=12.0, kappa_v=25.0, gamma_max=0.65,
                    excitation_v_thresh=0.04, local_r2_min=0.65,
                ),
            ),
            dict(
                name='Hub-Weighted Q-DEIM Wave-Antinode Placement',
                role='exploratory_pmu_placement_comparison',
                hyperparameters=dict(weighted=True, gen_bonus_scale=0.35, rg_ratio=0.60),
            ),
        ],
        confirmation_family=dict(
            endpoint='log(RMSE_primary) - log(RMSE_ref), hidden buses, full-band 128 frames, source-cluster averaged',
            test='one-sided paired sign-flip (alpha=0.05), per-grid Holm-Bonferroni',
            per_grid_family_size=dict(
                IEEE_14=dict(m=3, hypotheses=['H1a', 'H1b', 'H2'], secondary=['H1c_DeepCV', 'SHRED_R4'],
                             rationale='14-bus cap (n_src=14) yields <0.35 power for -3.7% effect vs GRU-SHRED(DeepCV)'),
                IEEE_39=dict(m=4, hypotheses=['H1a', 'H1b', 'H1c_DeepCV', 'H2'], n_src_planned=24,
                             rationale='Dev -16.0% vs GRU-SHRED(DeepCV); power > 0.93 at n_src=24, alpha/4=0.0125'),
                IEEE_118=dict(m=4, hypotheses=['H1a', 'H1b', 'H1c_DeepCV', 'H2'], n_src_planned=24,
                              rationale='Dev -48.1% vs GRU-SHRED(DeepCV); power > 0.999 at n_src=24, alpha/4=0.0125'),
            ),
            hypotheses=[
                dict(id='H1a', tier='Fault (>=0.15 pu)', claim='3D-STGW(Port) < BB-PMU', margin=0.0),
                dict(id='H1b', tier='Fault (>=0.15 pu)', claim='3D-STGW(Port) < LSE-Graph', margin=0.0),
                dict(id='H1c_DeepCV', tier='Fault (>=0.15 pu)',
                     claim='3D-STGW(Port) < GRU-SHRED(Dev-Deep: trained on R4+D_deep full-grid truth)',
                     margin=0.0, primary_grids=['IEEE-39', 'IEEE-118'], secondary_grids=['IEEE-14']),
                dict(id='H2', tier='Mild (<0.02 pu)', claim='3D-STGW(Port) <= 1.01 * BB-PMU', margin='log(1.01)'),
            ],
            external_baselines=[
                'LSE-Graph (static graph Laplacian interpolation)',
                'GRU-SHRED(Dev-Deep) (primary strong SHRED comparator: trained on R4 + D_deep full-grid truth, frozen before R8)',
                'ESN-SHRED(Dev-Deep) (multi-scale leaky Echo-State SHRED, trained on R4 + D_deep full-grid truth)',
                'GRU-SHRED(R4) (auxiliary same-budget zero-fault-transfer reference; NOT used as primary confirmation endpoint)',
            ],
            exploratory_ibr_hypotheses=[
                dict(id='H3a', subset='IBR30 non-collapse fault', claim='3D-STGW(Port) < BB-PMU, < LSE-Graph, and < GRU-SHRED(IBR-Dev)'),
                dict(id='H3b', subset='IBR30 voltage collapse (>=0.9 pu)', claim='Collapse-safe 3D-STGW(Port) < BB-PMU, < LSE-Graph, and < GRU-SHRED(IBR-Dev)'),
                dict(id='H3c', subset='IBR30 GFL/GFM local port holdout',
                     claim='Lur_e-NLPort improves GFL R2_V while preserving Index-1 Schur pivot negativity in voltage-stable region J_{Q,V} > 0'),
            ],
        ),
        strict_exclusions=[
            'R4', 'D_mis', 'D_deep', 'R6/D_blind', 'R7/D_strat', 'events_ibr39_dev', 'events_ibr39_r6_blind',
        ],
        noise_seed_schema='[20261221, grid_id, source_idx, slot_id, replica_id]',
        frozen_code_hashes=hashes,
    )

    lock_path = R8_V31_DIR / 'r8_v3.1_method_lock.json'
    lock_text = json.dumps(freeze_obj, ensure_ascii=False, indent=2) + '\n'
    lock_path.write_text(lock_text, encoding='utf-8')
    lock_sha = sha256_lf(lock_path)
    (R8_V31_DIR / 'r8_v3.1_method_lock.sha256').write_text(f'{lock_sha}  r8_v3.1_method_lock.json\n', encoding='utf-8')
    print('R8_V31_LOCK_SHA256_LF =', lock_sha)
    print('UPSTREAM_V3_LOCK_SHA  =', v3_lock_sha)
    print('UPSTREAM_V3_PROTO_SHA =', v3_proto_sha)


if __name__ == '__main__':
    main()
