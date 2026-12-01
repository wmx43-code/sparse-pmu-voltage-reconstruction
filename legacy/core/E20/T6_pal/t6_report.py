"""Render frozen development results; never changes model or predictions."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t6_common import *
import csv

def rows(name):
 with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def fmt(x,d=3):return 'NA' if x in ('',None) else f'{float(x):.{d}f}'
def run():
 lock=readj(OUT/'T6_frozen_config.json');complete=readj(OUT/'score_complete.json');rr=rows('T6_hidden_score_summary.csv');ll=rows('T6_core_pmu_loo_summary.csv');ac=rows('T6_strict_pairing_vs_C04.csv');phys=rows('T6_truth_invariant_diag_scoring_only.csv')
 lines=['# T6 激进新工具：有限深度端口湮灭提升（PAL）','','**这是开发集原型，不是新盲测。最终部署仍为 `no_change`，旧SG估计器和已拟合文件未被替换。**','',
 '本轮完整评估一个新组合工具N01；另提出N02深度流逆响应重整化、N03活动面端口商空间。没有IBR精度实验，不宣称“IBR难题已攻克”。','',
 '## 1. 定义、证明与退化','','**N01 PAL（已实现）**：令复电压u=V exp(jθ)，端口P=全部发电端口+已知扰动源，K=(Ybus+diag(y_load))[非端口行,:]。恒Z负荷下任意深度均有Ku=0，机组内部可以未知。把完整BB幅相预测提升至矩形坐标，在ker(K)中按观测奇异模态正则修正，再以|u|返回幅值。它改变物理坐标/可容许空间，不是又加一组低频图残差。Kirchhoff、Kron、SVD和岭本身均为经典工具，创新优先权未检索。','',
 '每个DCT模态最小化 ||A c-y||²+λ_m||c-Uᵀx_BB||²，λ_m=λ[1+(m/k)^4]并对DC静默均值方差作工作修正。候选off+4λ×3k共13个；off直接返回原BB电压，**λ→∞不是原BB**而是投影后的BB。复杂量测权重是工作点近似，不能称精确非线性GLS或无偏。','',
 '**已证条件性命题**：①恒Z且端口完备/拓扑正确时，Ku=0跨深度严格成立；②观测唯一性等价ker(MU)=0，PMU不足时无方法能靠此不变量唯一恢复；③固定A的误差=H⁻¹Aᵀ噪声+λH⁻¹先验误差，观测扰动算子范数≤1/(2√λ)；④模长映射1-Lipschitz。不能从这些命题推出模型选好后隐藏RMSE必降。','',
 '**14网的重要障碍**：4个PMU少于5或6个自由端口，至少存在2或4个实不可观测方向，删去一个站后更多。PAL只能减少可观测/约束违规误差，不能创造缺失信息。经验斜率0.986不是数学极限，本报告不以一组新斜率值冒称突破普适上界。','',
 '**N02 DFIS（未实现）**：沿幅值壳层F(z(a),a,c)=0运送逆响应R=F_z⁻¹，dz/da=-RF_a，dR/da=-R(dF_z/da)R。隐函数恒等式已证，跨折叠/切换稳定和误差优势仍是猜想；退回a=0固定切线即原字典，完整Newton接近C04。','',
 '**N03 AFPQ（未实现IBR估计）**：把端口自由空间与真实限流活动面/法锥相交，以切空间与去nuisance的信息矩阵表达PLL/限流可辨性。固定凸投影性质已知，切换泛化和准确率未知。T5旧GFM的imax被运行时忽略，不能当限流真值；纯SG仍原函数精确路由。','',
 '详尽形式化陈述、证明路线、反例和预注册：[T6_tool_definition_prereg.md](T6_tool_definition_prereg.md)。','',
 '## 2. 协议与覆盖','','- 复用T4已逐源排除重训的背景/端口/节点，未使用全R4拟合器。四个源分组外折；训练源上全部14/39站、固定10个118站LOO；每事件4个配对噪声副本。','- R4和D_mis各自以内层可见站选择，R4-fixed臂按同折配置迁移；D_mis-selected不是统一部署配置。','- 如包含D_deep，它仅用R4固定配置，无深数据再选择；仍完整预定站LOO和4副本。它已被T4看过，绝不叫盲测。','- 只取48静默+128后帧，dt=.02。D_deep原轨迹304但t仅176，尾128帧不在本次范围。','- 隐藏真值只在预测及选择JSON+SHA冻结后进入独立评分进程。数据文件需解压整个NumPy块，但拟合/选择只拿核心PMU切片，隐藏列被置NaN。','- 负荷恒Z语义由公开static与生成源码验证；不是用评分真值决定模型族。','',
 '| 队列 | 网 | 事件/源 | 跌落范围pu | 轻微 | 中等 | 过渡 | 故障 |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for c in complete['coverage']:lines.append(f"| {c['cohort']} | {c['grid']} | {c['events']}/{c['sources']} | {c['depth_min']:.3f}–{c['depth_max']:.3f} | {c['Mild']} | {c['Moderate']} | {c['Transition']} | {c['Fault']} |")
 lines+=['','## 3. 全档隐藏RMSE：负数改善，正数损伤','','| 队列 | 网 | 臂 | RMSE pu | 对BB % | 对LSE % | 对T4-C02 % | 对T4-C01 % |','|---|---:|---|---:|---:|---:|---:|---:|']
 for r in rr:
  if r['band']=='ALL' and r['model'].startswith('N01'):
   lines.append(f"| {r['cohort']} | {r['grid']} | {r['model']} | {fmt(r['hidden_rmse'],6)} | {fmt(r['rel_BB_pct'])} | {fmt(r['rel_LSE_pct'])} | {fmt(r['rel_C02_pct'])} | {fmt(r['rel_C01_pct'])} |")
 lines+=['','T4-C02在R4为原交叉选择配置，外队列为同折R4固定迁移；T4-C01是原同折R4固定配置。没有在这些结果里事后挑一个“最佳臂”再省去其他对照。','',
 '## 4. 故障档与T4-C04的严格配对','','| 队列 | 网 | 臂 | 事件 | 单副本RMSE | 对C04 % | 对BB % | 对LSE % |','|---|---:|---|---:|---:|---:|---:|---:|']
 faults=[r for r in ac if r['band']=='Fault' and r['model'].startswith('N01')]
 for r in faults:lines.append(f"| {r['cohort']} | {r['grid']} | {r['model']} | {r['events']} | {fmt(r['hidden_rmse'],6)} | {fmt(r['rel_C04_pct'])} | {fmt(r['rel_BB_pct'])} | {fmt(r['rel_LSE_pct'])} |")
 if not faults:lines+=['| R4/D_mis | 14/39/118 | N01 | 0 | NA | NA | NA | NA |','', '**未覆盖故障档，不能判断是否攻克故障/LSE差距。**']
 lines+=['','这里为严格配对C04，PAL也只取副本0和C04实际运行的事件。PAL主分析仍4副本全事件；C04原范围只全核心+1LOO，不能把本次PAL完整LOO当作C04补全。全部范围的C04对照见`T6_strict_pairing_vs_C04.csv`。','',
 '## 5. 39/118轻微与中等保护（≤2%点估计损伤）','','| 队列 | 网 | 档 | 臂 | 对BB RMSE % | ≤2%点门 |','|---|---:|---|---|---:|---|']
 protection=[]
 for r in rr:
  if r['grid'] in ('39','118') and r['band'] in ('Mild','Moderate') and r['model'].startswith('N01'):
   verdict='NA' if not r['point_protection'] else '通过' if r['point_protection']=='True' else '**失败**'
   lines.append(f"| {r['cohort']} | {r['grid']} | {r['band']} | {r['model']} | {fmt(r['rel_BB_pct'])} | {verdict} |")
   if r['point_protection']:protection.append(r)
 lines+=['','点门不等于有统计置信保证的非劣证明；NA不算通过。没有以全档或跨网平均改善抵消某一保护档退化。','',
 '## 6. 可见LOO与选择','','| 队列 | 网 | 各折N01配置(λ,k)，0=off |','|---|---:|---|']
 for cohort in lock['cohorts']:
  for n in (14,39,118):
   c=readj(OUT/f'{cohort}_complete_{n}.json');cs=[x['selected'] for x in c['choices']]
   lines.append(f'| {cohort} | {n} | {cs} |')
 lines+=['','源簇精确符号翻转与bootstrap95%区间见`T6_source_cluster_paired_test.csv`。p值容差按数据尺度处理，不重复T4的浮点边界问题。各队列、模型、分层多重探索未作为确认性显著结论；副本/帧/母线不当成独立样本。内外层训练重叠也使简单随机化交换性不能自动保证，p值仅开发描述。','',
 '## 7. 数值、失败与不变量审计','','| 队列 | 网 | 新求解回退日志数 | 配对BB最大差 | 最小/最大可观测秩（激活全核心） |','|---|---:|---:|---:|---|']
 nf=0;nulls=[]
 for cohort in lock['cohorts']:
  for n in (14,39,118):
   c=readj(OUT/f'{cohort}_complete_{n}.json');rank=[x['observable_rank'] for x in c['diagnostics'] if 'observable_rank' in x];nf+=len(c['fallbacks'])
   lines.append(f"| {cohort} | {n} | {len(c['fallbacks'])} | {c['max_base_diff']:.3g} | {min(rank) if rank else 'NA'}/{max(rank) if rank else 'NA'} |")
 for cohort in lock['cohorts']:
  subset=[float(x['absolute_true_kcl_max']) for x in phys if x['cohort']==cohort]
  lines.append(f'- {cohort}冻结后真值不变量最大残差：{max(subset):.6g} pu current（只诊断，不据此重新设K或筛事件）。')
 t=readj(OUT/'tests.json')
 lines+=['',f"- 6个公开网/工况代数测试与{t['synthetic_trials']}组通用扰动恒等式通过；SVD/直接解最大差{t['max_svd_direct_error']:.3g}，规范协变最大差{t['max_gauge_error']:.3g}。",'- 首轮曾因诊断字典`nullity`重复失败，已保留原锁与前缀，v2只改日志merge后完整重跑；没有按隐藏结果调参。见`T6_engineering_changelog.md`。','',
 '## 8. 结论与下一步','','本轮只支持条件性结构与开发集结果，不能据此宣布通用新物理定律、14网误差上限被打破或IBR限流/PLL已验证。N01若在某些层改善而其他层失败，应按上表原样保留。','',
 '下一步在另立冻结方案后做：①独立新源/新噪声确认；②恒PQ/ZIP、拓扑误差和未知端口的失配反例；③对不可观测端口增加合法端口观测或引入N03活动面约束，不伪造隐藏端口数据；④仅在获准的新IBR开发集上，先验证真实限流/PLL语义再评估。不要用本报告的隐藏评分反向挑λ或在线门。','',
 '## 9. 可复跑与完整性','','解释器：`F:\\claude1\\ai-control-ideas\\gridlab\\.venv\\Scripts\\python.exe -I -B`；不安装包。复制本工具脚本/方案到新的、同层版本目录再完整运行，已冻结目录拒绝覆盖。旧T4依赖及数据只读。','',
 '1. `t6_common.py`记录旧文件/输入快照，`t6_public_audit.py`检查公开KCL/负荷，`t6_tests.py`验证代数。','2. 每网` t6_run.py --grid N --cohort R4`，随后`--cohort D_mis`；若已有明确授权再`--cohort D_deep`，否则不要创建授权文件。','3. `t6_score.py --freeze --cohorts R4 D_mis`（授权深队列时追加D_deep）；另一个进程运行`--score`。','4. `t6_report.py`和`t6_validate.py`只核验/汇总，不改模型。','',
 f"- 冻结SHA256：`{complete['freeze_sha']}`。",f"- 本次快照{complete['old_integrity']['snapshot_files']}个已有文件与原T4依赖{complete['old_integrity']['old_dependency_files']}项均哈希不变。",'- 完整模型/预测/原始输入/源码锁见冻结JSON和各complete.json；初始失败文件保留，但评分只引用v2完成记录。']
 (OUT/'T6_pal.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 log('report rendered from locked scores')
if __name__=='__main__':run()
