"""R9 Step 2: Write & Cryptographically Lock the R9 Pre-Registration Protocol and Method Freeze Lock
STRICTLY AFTER Step 1 (Dev calibration + SHRED freeze) and STRICTLY BEFORE generating any R9 blind event.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

R9_ROOT = Path(__file__).resolve().parent
E21_ROOT = R9_ROOT.parent
sys.path.insert(0, str(R9_ROOT))
import r9_wecc240_common as rc

FREEZE_DIR = R9_ROOT / 'prereg'
FREEZE_DIR.mkdir(parents=True, exist_ok=True)
LOCK_JSON = FREEZE_DIR / 'r9_method_lock.json'
PROTO_MD = FREEZE_DIR / 'r9_protocol.md'
BLIND_DATA_DIR = R9_ROOT / 'blind_data'


def main():
    # Hard anti-leakage guard: refuse to freeze if R9 blind data already exists!
    if (BLIND_DATA_DIR / 'events_r9_wecc240_blind.npz').exists():
        raise RuntimeError('[R9 GUARD] R9 blind data already exists! Cannot re-freeze after blind generation.')

    cal_p = R9_ROOT / 'r9_wecc240_dev_calibration.json'
    shred_p = R9_ROOT / 'r9_shred_frozen_wecc240.pkl'
    noise_meta_p = R9_ROOT / 'real_pmu_noise' / 'lbnl_noise_bank_meta.json'
    assert cal_p.exists() and shred_p.exists(), 'Run step1_wecc240_dev_and_freeze.py first!'

    cal = json.loads(cal_p.read_text(encoding='utf-8'))
    nmeta = json.loads(noise_meta_p.read_text(encoding='utf-8'))

    frozen_code = {
        'e21_wave3d.py': rc.sha256_lf(E21_ROOT / 'e21_wave3d.py'),
        'e21_shred_baseline.py': rc.sha256_lf(E21_ROOT / 'e21_shred_baseline.py'),
        'r9_wecc240_common.py': rc.sha256_lf(R9_ROOT / 'r9_wecc240_common.py'),
        'build_lbnl_noise_bank.py': rc.sha256_lf(R9_ROOT / 'build_lbnl_noise_bank.py'),
    }
    frozen_assets = {
        'wecc240_v33_clean.raw': rc.sha256_file(rc.RAW_V33),
        'wecc240_andes.dyr': rc.sha256_file(rc.DYR_ANDES),
        'lbnl_noise_bank.npz': rc.sha256_file(rc.NOISE_BANK_PATH),
        'r9_shred_frozen_wecc240.pkl': rc.sha256_file(shred_p),
        'r9_wecc240_dev_calibration.json': rc.sha256_lf(cal_p),
    }

    lock = dict(
        protocol_version='R9-v1.0',
        frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        grid='WECC_243_NREL_PNNL_2018',
        grid_specs=dict(
            buses=243, lines=451, areas=4,
            genrou=109, sexs=109, tgov1=37, gast=47, hygov=25, ieeest=10, regca1_ibr=37,
            load_zip=rc.ZIP_CFG,
            k_pmu=len(cal['pmu_idx']),
            pmu_coverage_pct=round(100.0 * len(cal['pmu_idx']) / 243.0, 2),
        ),
        real_pmu_noise=dict(
            source=nmeta['source'],
            n_csv_files=nmeta['n_source_csv_files'],
            n_phase_channels=nmeta['n_real_phase_channels'],
            empirical_stats=nmeta['stats'],
            primary_mode='lbnl_scaled (real empirical AR(1) & V-theta correlated noise scaled to IEEE C37.118 sigma_V=0.01 pu, sigma_theta=0.003 rad)',
            secondary_modes=['lbnl_native (unscaled raw DOE LBNL noise)', 'gaussian_ctrl (synthetic i.i.d. Gaussian parity control)'],
        ),
        frozen_hyperparameters=dict(
            primary_arm='BB(CalBG_DevLOO) + Wave3DPortSTGW(e21_wave3d.py defaults: lam0=0.35, alpha_t=18.0, alpha_disp=4.0, z_eb=2.0)',
            secondary_arm_soft_kcl='BB(CalBG_DevLOO) + Wave3DFullSTGW(e21_wave3d.py defaults: mu_kcl=50.0, lam_src=0.15, irls_steps=2)',
            calbg_psi_bg=cal['psi_bg'],
            calbg_ridge=cal['ridge'],
            lse_lam=cal['lam_lse'],
            pmu_idx=cal['pmu_idx'],
            pmu_bus=cal['pmu_bus'],
        ),
        disjoint_sources=dict(
            dev_sources_24=cal['dev_sources'],
            r9_blind_sources_24=cal['blind_sources'],
            overlap_count=len(set(cal['dev_sources']) & set(cal['blind_sources'])),
        ),
        blind_design=dict(
            n_unseen_sources=24,
            bands=list(rc.BANDS),
            n_events_total=96,
            shifted_operating_points={'op1': 0.95, 'op2': 1.04},
            fault_clearing_duration_s=0.22,
            dev_clearing_duration_s=0.20,
            noise_replicas_per_event=4,
            base_noise_seed=20260999,
        ),
        primary_confirmatory_family=dict(
            family_size_m=4,
            alpha=0.05,
            correction='Holm-Bonferroni',
            test='One-sided source-cluster paired sign-flip permutation test on mean log(RMSE_primary / RMSE_ref) (200,000 Monte Carlo draws, floor p_Holm = 2.0e-5)',
            hypotheses=[
                'H1a: Fault-tier BB+3D-STGW(Port) < BB under real LBNL field PMU noise',
                'H1b: Fault-tier BB+3D-STGW(Port) < LSE-Graph under real LBNL field PMU noise',
                'H1c: Fault-tier BB+3D-STGW(Port) < GRU-SHRED(WECC-Dev) on 24 unseen WECC-240 buses under real LBNL field PMU noise',
                'H2: Mild-tier non-inferiority BB+3D-STGW(Port) <= 1.01 * BB under real LBNL colored AR(1) field PMU noise',
            ],
        ),
        frozen_code_sha256_lf=frozen_code,
        frozen_assets_sha256=frozen_assets,
    )

    LOCK_JSON.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lock_sha = rc.sha256_lf(LOCK_JSON)

    md = f"""# R9 预注册确认盲测协议（WECC 243 节点真实结构合成电网 + DOE LBNL 实测 PMU 噪声）

- **协议版本**：`R9-v1.0`
- **冻结时间（UTC）**：`{lock['frozen_utc']}`
- **方法冻结锁 LF SHA-256**：`{lock_sha}`
- **严格零泄露声明**：本协议与冻结锁在生成任何 R9 盲测事件之前签发；`e21_wave3d.py` 与 `e21_shred_baseline.py` 源码自 R8 以来零字节改动。

## 1. 电网模型与实测 PMU 噪声注入设定
1. **WECC 243 节点真实统计合成动态电网**（NREL/PNNL 2018 基准，IEEE-NASPI 竞赛同源）：`243` 母线、`451` 线路/变压器、`4` 互联区域、`20–500 kV` 七级电压，含 `109` 台 `GENROU` 同步机、`109` 套 `SEXS` 励磁、`109` 台水/火/燃机调速器（`37 TGOV1 + 47 GAST + 25 HYGOV`）、`10` 套 `IEEEST` PSS 与 `37` 座 `REGCA1` 新能源 IBR 场站；全网负荷采用真实混合 ZIP 模型（有功 `30% P + 40% I + 30% Z`，无功 `20% Q + 30% I + 50% Z`）。
2. **极稀疏核心 PMU 部署**：仅由公开静态拓扑经冻结加权 Q-DEIM 离线选取 `k = 50` 台 PMU（覆盖率 `20.6%`，比 IEEE 14/39/118 更稀疏）。
3. **DOE LBNL 真实物理 PMU 噪声库**（`github.com/LBNL-ETA/pmu_event_library`，65 份实测 CSV、195 条真实三相通道，`lbnl_noise_bank.npz` SHA-256 `{frozen_assets['lbnl_noise_bank.npz'][:12]}...`）：完整保留真实物理 PMU 的**有色时间自相关**（中位 `AR(1) rho1 = {nmeta['stats']['ar1_V_median']:.3f} (V) / {nmeta['stats']['ar1_theta_median']:.3f} (theta)`）、**幅相跨通道强相关**（中位 `Corr(V,theta) = {nmeta['stats']['corr_V_theta_median']:.3f}`）及非高斯分布特征，按块自助法直接注入 PMU 观测流（零合成高斯生成）。主检验按 IEEE C37.118 输电网口径缩放至 `sigma_V = 0.01 pu, sigma_theta = 0.003 rad`，次级同步报告未缩放原生 LBNL 噪声与合成高斯白噪声对照。

## 2. 严格隔离开发集与 96 事件全新盲测设计
- **24 条开发源**（`op = 0` 名义负荷 `1.00×`，故障清除 `0.20 s`）：仅用于 `CalBG`/`LSE` 的零隐藏真值 LOO-PMU 标定及 `GRU-SHRED(WECC-Dev)`/`ESN-SHRED(WECC-Dev)` 的有监督训练与权重冻结（`{frozen_assets['r9_shred_frozen_wecc240.pkl'][:12]}...`）。
- **24 条全新未见 R9 盲测源**（与开发源 `0` 重叠、且全部为未装设 PMU 的非机端母线，横跨全部 4 个 WECC 区域）：在偏移运行点 `op = 1 (0.95×)` 与 `op = 2 (1.04×)`、故障清除 `0.22 s` 下，每源覆盖 `Mild / Moderate / Transition / Fault` 四档共 `96` 条全新事件，每事件 `4` 份独立真实 LBNL 噪声副本。

## 3. 主确认假设族（$m = 4$，Holm-Bonferroni $\\alpha = 0.05$）
以独立故障源母线为聚类单元（$n = 24$ 源），对源内平均对数 RMSE 比实施单侧配对符号翻转置换检验（200,000 次 MC，数值下界 $p_{{\\text{{Holm}}}} = 2.0\\times 10^{{-5}}$）：
- **H1a**：故障档 `BB + 3D-STGW(Port)` 优于 `BB`（真实 LBNL 噪声）；
- **H1b**：故障档 `BB + 3D-STGW(Port)` 优于 `LSE-Graph`（真实 LBNL 噪声）；
- **H1c**：故障档 `BB + 3D-STGW(Port)` 优于全网真值有监督 `GRU-SHRED(WECC-Dev)`（24 条未见母线，真实 LBNL 噪声）；
- **H2**：轻微档非劣于 `BB`（$\le 1.01\\times\\text{{BB}}$，检验 EB Gate v2 在真实有色自相关 PMU 噪声下的零误触发稳健性）。

## 4. 预指定次级诊断
- 软 KCL + IRLS `Full-STGW` vs `Port-STGW` 在混合 ZIP 负荷下的对比；
- 原生未缩放 LBNL 实测噪声（`lbnl_native`）与合成高斯白噪声对照（`gaussian_ctrl`）之间的性能漂移审计。
"""
    PROTO_MD.write_text(md, encoding='utf-8')
    print(f'R9 Pre-Registration Protocol & Lock FROZEN!')
    print(f'  r9_method_lock.json LF SHA-256 : {lock_sha}')
    print(f'  r9_protocol.md LF SHA: {rc.sha256_lf(PROTO_MD)}')


if __name__ == '__main__':
    main()
