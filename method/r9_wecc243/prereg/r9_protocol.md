# R9 预注册确认盲测协议（WECC 243 节点真实结构合成电网 + DOE LBNL 实测 PMU 噪声）

- **协议版本**：`R9-v1.0`
- **冻结时间（UTC）**：`2026-12-01T13:59:16Z`
- **方法冻结锁 LF SHA-256**：`2bf20b1ea2ef8f313905ba6f0c101f135fdcf6b4bdcf8077f3c54baca95d1c77`
- **严格零泄露声明**：本协议与冻结锁在生成任何 R9 盲测事件之前签发；`e21_wave3d.py` 与 `e21_shred_baseline.py` 源码自 R8 以来零字节改动。

## 1. 电网模型与实测 PMU 噪声注入设定
1. **WECC 243 节点真实统计合成动态电网**（NREL/PNNL 2018 基准，IEEE-NASPI 竞赛同源）：`243` 母线、`451` 线路/变压器、`4` 互联区域、`20–500 kV` 七级电压，含 `109` 台 `GENROU` 同步机、`109` 套 `SEXS` 励磁、`109` 台水/火/燃机调速器（`37 TGOV1 + 47 GAST + 25 HYGOV`）、`10` 套 `IEEEST` PSS 与 `37` 座 `REGCA1` 新能源 IBR 场站；全网负荷采用真实混合 ZIP 模型（有功 `30% P + 40% I + 30% Z`，无功 `20% Q + 30% I + 50% Z`）。
2. **极稀疏核心 PMU 部署**：仅由公开静态拓扑经冻结加权 Q-DEIM 离线选取 `k = 50` 台 PMU（覆盖率 `20.6%`，比 IEEE 14/39/118 更稀疏）。
3. **DOE LBNL 真实物理 PMU 噪声库**（`github.com/LBNL-ETA/pmu_event_library`，65 份实测 CSV、195 条真实三相通道，`lbnl_noise_bank.npz` SHA-256 `b49d9b9a0900...`）：完整保留真实物理 PMU 的**有色时间自相关**（中位 `AR(1) rho1 = 0.779 (V) / 0.876 (theta)`）、**幅相跨通道强相关**（中位 `Corr(V,theta) = 0.630`）及非高斯分布特征，按块自助法直接注入 PMU 观测流（零合成高斯生成）。主检验按 IEEE C37.118 输电网口径缩放至 `sigma_V = 0.01 pu, sigma_theta = 0.003 rad`，次级同步报告未缩放原生 LBNL 噪声与合成高斯白噪声对照。

## 2. 严格隔离开发集与 96 事件全新盲测设计
- **24 条开发源**（`op = 0` 名义负荷 `1.00×`，故障清除 `0.20 s`）：仅用于 `CalBG`/`LSE` 的零隐藏真值 LOO-PMU 标定及 `GRU-SHRED(WECC-Dev)`/`ESN-SHRED(WECC-Dev)` 的有监督训练与权重冻结（`e2b3cc53c34b...`）。
- **24 条全新未见 R9 盲测源**（与开发源 `0` 重叠、且全部为未装设 PMU 的非机端母线，横跨全部 4 个 WECC 区域）：在偏移运行点 `op = 1 (0.95×)` 与 `op = 2 (1.04×)`、故障清除 `0.22 s` 下，每源覆盖 `Mild / Moderate / Transition / Fault` 四档共 `96` 条全新事件，每事件 `4` 份独立真实 LBNL 噪声副本。

## 3. 主确认假设族（$m = 4$，Holm-Bonferroni $\alpha = 0.05$）
以独立故障源母线为聚类单元（$n = 24$ 源），对源内平均对数 RMSE 比实施单侧配对符号翻转置换检验（200,000 次 MC，数值下界 $p_{\text{Holm}} = 2.0\times 10^{-5}$）：
- **H1a**：故障档 `BB + 3D-STGW(Port)` 优于 `BB`（真实 LBNL 噪声）；
- **H1b**：故障档 `BB + 3D-STGW(Port)` 优于 `LSE-Graph`（真实 LBNL 噪声）；
- **H1c**：故障档 `BB + 3D-STGW(Port)` 优于全网真值有监督 `GRU-SHRED(WECC-Dev)`（24 条未见母线，真实 LBNL 噪声）；
- **H2**：轻微档非劣于 `BB`（$\le 1.01\times\text{BB}$，检验 EB Gate v2 在真实有色自相关 PMU 噪声下的零误触发稳健性）。

## 4. 预指定次级诊断
- 软 KCL + IRLS `Full-STGW` vs `Port-STGW` 在混合 ZIP 负荷下的对比；
- 原生未缩放 LBNL 实测噪声（`lbnl_native`）与合成高斯白噪声对照（`gaussian_ctrl`）之间的性能漂移审计。
