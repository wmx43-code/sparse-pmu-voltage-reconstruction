"""Render a Markdown result report from frozen predictions and independent scores."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
import csv

def readcsv(name):
 with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def num(x,fmt='.5g'):
 return 'NA' if x is None or x=='' else format(float(x),fmt)

def main():
 lock=json.loads((OUT/'T4_frozen_config.json').read_text(encoding='utf-8'));coverage=json.loads((OUT/'T4_dev_coverage.json').read_text(encoding='utf-8'))
 rows=readcsv('T4_hidden_score_summary.csv');loo=readcsv('T4_core_pmu_loo_summary.csv');pairs=readcsv('T4_paired_test.csv')
 lines=['# T4 开发集结果：C02 + C01 + C04','',
 '**结论边界：只用R4，未运行R6/R7。候选是研究结果，最终三个猜想全部冻结为“无改动”。** 这不是声称三个猜想均无价值，而是授权开发覆盖与五分层保护要求不匹配；无故障档数据，不能据浅扰动宣称保住118故障优势。','',
 '所有背景、端口和节点选择在四个按源外层训练折内重训；表内BB-PMU为该交叉拟合版本，不能与论文全R4拟合/盲测绝对误差直接等同。C04若标pilot，只是有限机制试验，不伪装为完整外层LOO。',
 '', '## 1. 数据覆盖与冻结','',f'- 配置SHA-256：`{sha(OUT/"T4_frozen_config.json")}`',f'- 事前方案SHA-256：`{lock["prereg_sha256"]}`','- 隐藏母线只在预测与配置哈希冻结之后评分；所有选择使用有噪核心PMU LOO。','- 所有新文件都在本目录；未修改旧模型、原生成器或包；未安装依赖。','',
 '| 网 | 事件/源 | 最小/中位/最大跌落pu | Mild | Moderate | Transition | Fault |','|---|---:|---|---:|---:|---:|---:|']
 for c in coverage:lines.append(f'| {c["grid"]} | {c["n_events"]}/{c["n_sources"]} | {c["depth_min"]:.4g}/{c["depth_median"]:.4g}/{c["depth_max"]:.4g} | {c["mild"]} | {c["moderate"]} | {c["transition"]} | {c["fault"]} |')
 lines+=['','分档为<0.02、0.02–0.08、0.08–0.15、≥0.15pu。空档=NA，不是零误差。未额外生成深跌落开发事件；故障结论只能标“物理外推，开发集未验证”。','',
 '## 2. 每折开发选择与可观测性','',
 '| 网 | 折 | C02 edf | C01 (kg,kt,残差edf) | 接入BB节点 |','|---|---:|---:|---|---|']
 for n in (14,39,118):
  for f in range(4):
   c=json.loads((OUT/f'choice_{n}_{f}.json').read_text(encoding='utf-8'));fit=json.loads((OUT/f'fit_{n}_{f}.json').read_text(encoding='utf-8'))
   lines.append(f'| {n} | {f} | {c["C02"]} | {tuple(c["C01"])} | {fit["buses"]} |')
 lines+=['','C02的36是未收缩GLS对照，不是原岭。C01零残差4种重复组合去重，实际13个唯一模型。每折训练36、外层12个事件；所有同源噪声副本与工况同折。','',
 '| 网 | 模型 | 外层LOO秩范围 | smin范围 | 条件数范围 | 总edf中位 | 输出噪声RMS中位pu |','|---|---|---|---|---|---:|---:|']
 for n in (14,39,118):
  ds=json.loads((OUT/f'linear_diagnostics_{n}.json').read_text(encoding='utf-8'))
  for m in ('BB-PMU','BB-GLS','C02-36','C02','C01'):
   sub=[d for d in ds if d['stage']=='outer-loo' and d['model']==m]
   def rg(k):return f'{min(d[k] for d in sub):.4g}–{max(d[k] for d in sub):.4g}'
   lines.append(f'| {n} | {m} | {rg("rank")} | {rg("smin")} | {rg("condition")} | {np.median([d["edf"] for d in sub]):.3f} | {np.median([d["noise_rms"] for d in sub]):.4g} |')
 lines+=['','逐LOO完整秩/奇异值/条件数、实际edf、目标噪声传播和最坏L2增益在`linear_diagnostics_*.json`。C02以P/Q=1、相角=.003rad的固定坐标缩放与精确静默均值协方差白化；其他模型的基底条件数不可不加区分地横比。C01报告的残差Schur杠杆edf不等于总edf增量。','',
 '## 3. 核心PMU外层LOO（选择指标）','',
 'RMSE单位pu，low频为12个DCT模式的残差能量/128；目标是带噪留出站，不是隐藏真值。全频和前16帧指标见CSV。分档标签在冻结后才使用。','',
 '| 网 | 档 | 模型 | n | 低频LOO | 全频LOO |','|---|---|---|---:|---:|---:|']
 for r in loo:
  if r['band']=='Transition':continue
  lines.append(f'| {r["grid"]} | {r["band"]} | {r["model"]} | {r["n"]} | {num(r["lowfreq_rmse"])} | {num(r["fullfreq_rmse"])} |')
 lines+=['','## 4. 冻结后的隐藏母线评分','',
 '按事件等权MSE再开方；排除全部核心PMU。负的相对变化表示优于参照。纯负荷隐藏母线列单列，未把已测站混入主指标。','',
 '| 网 | 档 | 模型 | n | 隐藏RMSE | 负荷RMSE | 对BB% | 对CalBG% | 对LSE% |','|---|---|---|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  if r['band']=='Transition':continue
  lines.append(f'| {r["grid"]} | {r["band"]} | {r["model"]} | {r["n"]} | {num(r["hidden_rmse"])} | {num(r["load_rmse"])} | {num(r["rel_BB_pct"],"+.2f")} | {num(r["rel_CalBG_pct"],"+.2f")} | {num(r["rel_LSE_pct"],"+.2f")} |')
 lines+=['','## 5. 源簇配对统计与保护分层','',
 '主统计为源簇MSE差的单侧全枚举符号翻转；12簇时4096种，簇bootstrap 10000次。正差=候选更差。下表p为未校正、开发描述性；非独立外层训练集与对称性假设限制其确认性解释。最终部署不据这些探索p值改变。完整对CalBG/LSE、分档及逐事件Wilcoxon（描述性）见`T4_paired_test.csv`。','',
 '| 网 | 模型 | 指标 | 源簇 | ΔMSE | 95%簇CI | 单侧p |','|---|---|---|---:|---:|---|---:|']
 for r in pairs:
  if r['band']=='ALL' and r['reference']=='BB-PMU':
   lines.append(f'| {r["grid"]} | {r["model"]} | {r["metric"]} | {r["clusters"]} | {num(r["delta_mse"])} | [{num(r["ci_low"])}, {num(r["ci_high"])}] | {num(r["p_one_sided"],".4g")} |')
 lines+=['','**研究候选在可覆盖的保护层是否受损（不拿跨网平均掩盖）：**','']
 for n in (39,118):
  for g in ('Mild','Moderate'):
   for m in ('C02','C01'):
    rr=next(r for r in rows if int(r['grid'])==n and r['band']==g and r['model']==m)
    x=float(rr['rel_BB_pct']) if rr['rel_BB_pct'] else None
    label='NA，无事件' if x is None else ('损伤' if x>1e-8 else '保住/改善')
    lines.append(f'- IEEE{n} {g}，{m}：{label}，相对折内BB {num(x,"+.2f")}%（只是在当前开发样本上的均值，不是逐事件保证）。')
 lines+=['- IEEE118 Fault：开发无事件，候选不可验证；不声称通过硬保护。','- **最终部署**采用原SG分支不变，因此旧模型性能在相同输入/噪声下按构造不变；本任务没有重新评测R6/R7，也没有证明新候选任意外推非劣。','',
 '## 6. C04：精确AC网络机制试验与回退','',
 '仅第二臂（精确网络+原线性黑箱/背景/负荷项）已实现；第三臂背景非线性延拓未实现。公共描述器的非发电母线仍有局部dP/dV、dQ/dV，和static恒功率ZIP标签不一致；没有偷改原基线来消除此项。网络跨母线雅可比的符号另行核验通过。线性极限、解析灵敏度与相角规范测试使用公共静态网络，不读取隐藏事件真值。','']
 for n in (14,39,118):
  tp=OUT/f'tests_ac_{n}.json'
  if tp.exists():
   a=json.loads(tp.read_text(encoding='utf-8'));lines.append(f'- IEEE{n}：线性回放最大差{a["linear_replay_max_error"]:.3g}，切线最大差{a["tangent_max_error"]:.3g}，解析敏感度相对差{a["nonlinear_sensitivity_relative_error"]:.3g}，公共相移功率差{a["common_phase_power_error"]:.3g}。')
  ap=OUT/f'ac_complete_{n}.json'
  if ap.exists():
   a=json.loads(ap.read_text(encoding='utf-8'));records=a['records'];fail=sum(r['fallback'] for r in records)
   lines.append(f'- IEEE{n}运行口径：{"限定pilot（不是全LOO）" if a["pilot"] else "完整外层"}，{len(a["event_indices"])}事件；回退{fail}/{len(records)}={100*fail/max(len(records),1):.2f}%（含全核心与留站求解）。每个失败保留原BB预测。')
   acrows=readcsv(f'ac_scored_{n}.csv')
   ar=np.sqrt(np.mean([float(r['C04_rmse'])**2 for r in acrows]));br=np.sqrt(np.mean([float(r['paired_BB_rmse'])**2 for r in acrows]))
   lines.append(f'  同子集、同噪声副本隐藏RMSE：C04={ar:.6g}，BB={br:.6g}，变化{100*(ar/br-1):+.2f}%。不能与全48事件×4副本表直接混比。')
   coreac=np.sqrt(np.mean([r['C04'][0] for r in a['loo']]));corebb=np.sqrt(np.mean([r['BB_PMU'][0] for r in a['loo']]))
   successful=[r for r in records if not r['fallback']]
   lines.append(f'  同子集核心低频LOO：C04={coreac:.6g}，BB={corebb:.6g}。')
   if successful:lines.append(f'  成功求解的局部edf中位={np.median([r["local_edf"] for r in successful]):.3f}，局部噪声RMS中位={np.median([r["local_noise_rms"] for r in successful]):.4g}；仅为全网电压的局部线性传播，与上方LOO留站噪声RMS目标不同，不能直接横比。')
   lines+=['','| pilot档 | n | C04 | 同副本BB | 同副本CalBG | 同副本LSE | 对BB% | 对CalBG% | 对LSE% |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
   for rr in readcsv(f'ac_summary_{n}.csv'):
    lines.append(f'| {rr["band"]} | {rr["n"]} | {num(rr["C04_rmse"])} | {num(rr["paired_BB_rmse"])} | {num(rr["paired_CalBG_rmse"])} | {num(rr["paired_LSE_rmse"])} | {num(rr["rel_BB_pct"],"+.2f")} | {num(rr["rel_CalBG_pct"],"+.2f")} | {num(rr["rel_LSE_pct"],"+.2f")} |')
   lines.append('')
  else:lines.append(f'- IEEE{n}未完成C04事件LOO，不能给出事件级精度/回退率；最终无改动。')
 lines+=['','C04的条件数只在每次回放的0/中间/末帧采样，原GLS高斯风险恒等式没有被宣称延伸到非线性估计。故障档完全未覆盖；物理上支路AC非线性优先于负荷，但本实验不能检验深故障改善。','',
 '## 7. 验收与限制','',
 '- `t4_tests.py`覆盖白化、C02/C01 edf、原正规方程和C01零/无穷惩罚位级回退。','- `T4_frozen_config.json`和SHA256锁最终无改动，同时记录折内研究配置和全部预测承诺；独立评分先验证哈希。','- `t4_common.py`拒绝新目录外写入及测试集事件结果读取；初始拟合未依赖旧全R4拟合参数。','- 仅48事件/网、12源簇；缺少深故障；未做新生成、IBR、HIL或真实现场验证。','- 没有安装包、没有改旧脚本、没有用R6/R7逐事件结果选择任何模型。T1/T7仅用于了解既有诊断与覆盖限制。','- 对旧优势的严格保护由最终保持原分支实现，不能包装为新模型已经通过五分层确认。','',
 '复跑步骤、方程、噪声与基线口径详见`T4_implementation_notes.md`。工程失败与修订见`T4_engineering_changelog.md`。']
 (OUT/'T4_dev_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');log('result report rendered')

if __name__=='__main__':main()
