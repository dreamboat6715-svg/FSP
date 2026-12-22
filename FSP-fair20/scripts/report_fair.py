"""Write the numeric sections from the audited, per-seed summaries."""
from pathlib import Path
import json,csv
import numpy as np
HOME=Path(__file__).resolve().parents[1]
ROOT=HOME/'results/fair'
OUT=ROOT/'summary'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def tab(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def human(name):
    return name.removeprefix('Gate_').removeprefix('Tuned_').removeprefix('Same_').replace('_','-')
def report():
    meta=read(OUT/'summary20.json')
    info=read(ROOT/'audit.json')
    assert meta['version']==info['version']
    stats=meta['experiments']
    lines=['# FSP 配对实验数据表','',
         '每行使用 20 个种子。运营损失以任务秒计，误报率、发现率和制动概率以百分比计，误切换按每回合次数计。括号内为所在表按未舍入均值的名次。与第一行比较的检验在各表内独立校正。','']
    def avg(v,k): return v[k]['mean']
    def cell(v,k,scale,digits):
        return f"{avg(v,k)*scale:.{digits}f} ({v[k]['rank']})"
    def section(key,title):
        z=stats[key]
        lines.extend([f'## {title}','',f'[柱状图]({key}.png) · [矢量图]({key}.pdf) · {z["family_size"]} 项配对检验','',
         '| 方法 | 最大场景损失 ↓ | 误报率 ↓ | 事件发现率 ↑ | 误切换 ↓ | 制动概率 ↓ |',
         '|---|---:|---:|---:|---:|---:|'])
        for name,v in z['methods'].items():
            text=name if key=='components' else human(name)
            lines.append(f"| {text} | {cell(v,'L_max',1,5)} | {cell(v,'FPR',100,5)} | {cell(v,'DR',100,5)} | {avg(v,'false_switches'):.6f} | {100*avg(v,'braking_prob'):.4f} |")
        lines.append('')
        if key in ('comparison','tuned','ablation','ablation_deployment','components'):
            lines.extend(['| 对照 | 指标 | 首行减对照 | 配对差 95% 区间 | 胜 / 平 / 负 | Holm 校正 p |',
                          '|---|---|---:|---:|---:|---:|'])
            for row in z['paired']:
                scale=1 if row['metric']=='L_max' else 100
                label=dict(L_max='损失',FPR='误报率（百分点）',DR='发现率（百分点）')[row['metric']]
                a,b,c=[row[k]*scale for k in ('mean_diff','ci95_lo','ci95_hi')]
                lines.append(f"| {row['other']} | {label} | {a:+.6f} | [{b:+.6f}, {c:+.6f}] | {row['wins']} / {row['ties']} / {row['losses']} | {row['p_holm']:.5g} |")
            lines.append('')
    for k,title in [('comparison','原始主对比'),('tuned','独立调优全表'),('tuned_primary','独立调优主表子集'),
        ('shared','共享部署变换'),('comparison_neural','神经网络与已有学习对照'),
        ('comparison_reference','原始工程参考与等权池'),('deployment_reference','调优 FSP 与工程参考'),
        ('components','结构先验与动作概率'),('support','切换回退方式'),('ablation','原始消融'),
        ('ablation_deployment','部署消融')]:
        section(k,title)
    lines.extend(['## 外部评估','',
       '各列为种子均值。公共集包含六个固定场景及共同对手。扩展集再加入该方法专属的独立响应。留出值使用另一批随机样本重新评价扩展集选中的候选。','',
       '| 条件 | 公共集最大值 | 扩展集最大值 | 留出值 | 下界 | 上界 | 自评低估量 |',
       '|---|---:|---:|---:|---:|---:|---:|'])
    for k in ('comparison','tuned','ablation','ablation_deployment'):
        for m,v in stats[k]['methods'].items():
            cells=['—' if avg(v,j) is None else f'{avg(v,j):.5f}' for j in ('W_common','W_mean','W_holdout','W_lo','W_hi','delta_under')]
            lines.append('| '+m+' | '+' | '.join(cells)+' |')
    lines.extend(['','## 独立的零误报诊断',''])
    panel=read(ROOT/'zero_fpr.json')
    assert panel['lock']==info['lock']
    lines.append(f"在每个固定场景 {panel['n']:,} 回合、共 {panel['upper']['counts']['events']:,} 个事件的独立面板上，离散历史策略在误报数严格为零时至多发现 {panel['upper']['counts']['detected_events']:,} 个事件，发现率为 {100*panel['upper']['DR']:.4f}%。IUI 使用额外连续信息，误报率为 {100*panel['IUI']['FPR']:.4f}%，发现率为 {100*panel['IUI']['DR']:.4f}%。该上限只适用于这个有限面板。")
    lines.extend(['','## 审核记录','', '每个独立训练任务仅计一次交互。评估费用按条件逐项核算，训练、调优和评估分别记账。','',
        '| 项目 | 数量 |','|---|---:|'])
    for k,v in info['totals'].items():
        lines.append(f'| {k} | {v:,} |')
    lines.extend(['','[配对差明细](paired.csv) · [方法均值及样本标准差](methods.csv) · [逐个种子](seeds.csv) · [完整审核](../audit.json)',''])
    (OUT/'数据表.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__': report()
