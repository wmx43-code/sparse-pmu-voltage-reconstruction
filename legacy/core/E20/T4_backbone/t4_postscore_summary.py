"""Post-freeze descriptive summary/statistics only. Never changes models, choices or lock."""
from pathlib import Path
import sys,csv,json
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from t4_common import *
from t4_freeze_score import paired,csv_out

def rc(name):
 with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
 lockhash=sha(OUT/'T4_frozen_config.json');rows=rc('T4_hidden_score_summary.csv');out=[];texts=[]
 for m in ('C02','C01'):
  vals=[float(next(r for r in rows if r['model']==m and r['band']=='ALL' and int(r['grid'])==n)['rel_BB_pct']) for n in (14,39,118)]
  texts.append(f'- **{m}**：全开发隐藏RMSE相对折内BB-PMU，14/39/118网为'+ ' / '.join(f'{x:+.2f}%' for x in vals)+'；负值表示改善。')
 texts+=['- C02对39和118的轻微/中等保护层均有损伤；C01在39的约0.23%微小改善没有通过开发源簇检验，118四折全部选零残差。','- 因此“无改动”不仅因为缺故障覆盖，也因为浅扰动开发结果没有显示可接受的稳定净收益。BB-GLS协方差修正臂亦不是本轮选出的部署升级。','- IEEE118的折内重训BB本身比同折CalBG差5.26%；不能把“C01保持该折内BB”写成“重新证实旧模型对CalBG的既有优势”。旧模型的保护只来自最终不改原部署分支。']
 for n in (14,39,118):
  ar=rc(f'ac_scored_{n}.csv');src=np.array([int(r['source']) for r in ar]);a=np.array([float(r['C04_rmse'])**2 for r in ar])
  for ref in ('BB','CalBG','LSE'):
   b=np.array([float(r['paired_'+ref+'_rmse'])**2 for r in ar]);out.append(dict(grid=n,model='C04-pilot',reference=ref,metric='hidden_MSE_postscore',n_events=len(ar),**paired(a,b,src)))
  ac=json.loads((OUT/f'ac_complete_{n}.json').read_text(encoding='utf-8'));emap={int(r['event']):int(r['source']) for r in ar}
  a=np.array([r['C04'][0] for r in ac['loo']]);b=np.array([r['BB_PMU'][0] for r in ac['loo']]);ss=np.array([emap[r['event']] for r in ac['loo']])
  out.append(dict(grid=n,model='C04-pilot',reference='BB',metric='core_lowfreq_LOO_MSE_postscore',n_events=len(ar),**paired(a,b,ss)))
 csv_out('T4_C04_pilot_paired_test.csv',out)
 av=[float(rc(f'ac_summary_{n}.csv')[0]['rel_BB_pct']) for n in (14,39,118)]
 texts.append('- **C04固定pilot**：三网各8事件、仅4个源，结果恰好全部落在轻微档；14/39/118相对同副本BB的隐藏RMSE变化为'+' / '.join(f'{x:+.2f}%' for x in av)+'。数值回退0/48次（每网16次求解），不代表无泛化风险。没有完成全开发LOO，也没验证中等/故障改进。')
 texts.append('- C01残差edf=0在9/12个外层折被选中（75%，这叫结构退化，不是数值失败回退）；线性求解无被隐藏/剔除的失败。')
 texts+=['','**C04补充配对检验（选择后描述性、未用于调参）**：固定pilot只有4源簇，精确单侧符号翻转最小可达p=1/16=0.0625，不足以通过0.05显著性线。','',
 '| 网 | 对照 | 指标 | ΔMSE | 95%源簇CI | p |','|---|---|---|---:|---|---:|']
 for r in out:texts.append(f'| {r["grid"]} | {r["reference"]} | {r["metric"]} | {r["delta_mse"]:.4g} | [{r["ci_low"]:.4g}, {r["ci_high"]:.4g}] | {r["p_one_sided"]:.4g} |')
 texts+=['','这是冻结后的报告补充，不改变冻结文件、预测、统计选择门或算法。实际PQ负荷评分集合是隐藏站∩static.load_bus∖gen_bus。完整C04 LOO与第三臂未完成；若要继续，应另行确认计算范围，不根据本次隐藏评分反向改参数。']
 p=OUT/'T4_dev_results.md';text=p.read_text(encoding='utf-8');start='<!--T4_postscore_summary-->';end='<!--T4_postscore_summary_end-->'
 if start in text:text=text[:text.index(start)]+text[text.index(end)+len(end):]
 first,rest=text.split('\n',1)
 p.write_text(first+'\n\n'+start+'\n## 结果速读\n\n'+'\n'.join(texts)+'\n'+end+'\n'+rest,encoding='utf-8')
 save_json('T4_post_selection_statement.json',dict(freeze_sha256=lockhash,script_sha256=sha(__file__),purpose='descriptive report and C04 paired statistics only; no selector/model edits',inputs={f'ac_scored_{n}.csv':sha(OUT/f'ac_scored_{n}.csv') for n in (14,39,118)}))
 assert sha(OUT/'T4_frozen_config.json')==lockhash
 log('postscore report/statistics supplement completed; freeze unchanged')

if __name__=='__main__':main()
