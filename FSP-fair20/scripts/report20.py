"""Generate the Chinese results note and the supplementary paired tables from verified runs."""
import sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.storage20 import ROOT,read,put,hashfile
from summarize20 import METHODS,PRIMARY,describe,adjust_holm,sign_test,write_csv,BOOTSTRAPS,RNG_SEED
from supplement20 import identity
D=ROOT/'final'
OUT=D/'summary'
MAIN=('L_max','FPR','DR','false_switches','braking_prob')
METRICS=MAIN+('L_mean','idle_false_switches','idle_loss')
ZH=dict(L_max='运营损失',FPR='误报率',DR='事件发现率',false_switches='误切换次数',braking_prob='制动概率',
        L_mean='六场景平均损失',idle_false_switches='无攻击误切换次数',idle_loss='无攻击损失')
WIDTHS=['运营损失 ↓','误报率 ↓','事件发现率 ↑','误切换 ↓','制动概率 ↓']
CHECKS={'raw':'未校准 FSP','v1':'第一版校准','uniform':'均匀概率加相同校准','final':'最终校准 FSP'}
def fmt(k,x):
    if x is None:
        return '—'
    return f'{100*x:.3f}%' if k in ('FPR','DR','braking_prob') else f'{x:.5f}'
def table(cols,rows):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']+['---:']*(len(cols)-1))+' |']+
                      ['| '+' | '.join(row)+' |' for row in rows])
def sup_data():
    dest=[]
    ident=identity()
    for t in ('TierA','TierB'):
        block=[read(ROOT/'supplement'/t/f'seed_{s:02d}.json') for s in range(20)]
        for s,record in enumerate(block):
            assert record['code']==ident
            assert len(record['results'])==(6 if t=='TierA' else 4)
            if t=='TierB':
                assert record['train']==600000 and record['policy_sha256']==hashfile(ROOT/'supplement'/f'model_{s:02d}.npz')
            assert all(r['budget']==(100000 if t=='TierA' else 1200000) for r in record['results'].values())
        for m in block[0]['results']:
            rows=[r['results'][m] for r in block]
            means={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
            dest.append(dict(tier=t,method=m,**{k:means.get(k) for k in
             ('B','exact_gap','exact_two_sided','rounds','violated','v_hi_A','W_hi','nodes','budget')}))
    write_csv(OUT/'supplement.csv',dest)
    return dest
def report():
    audit=read(D/'audit.json')
    data=read(OUT/'summary20.json')
    assert audit['version']==data['version']==read(D/'manifest.json')['version']
    assert read(D/'manifest.json')['settings']==[.97,.9,1.,.1,500.,1.]
    for f,h in data['inputs_sha256'].items():
        assert h==hashfile(D/f)
    results=data['experiments']
    sup=sup_data()
    zero=read(D/'zero_fpr.json')
    assert zero['code']==hashfile(Path(__file__).with_name('zero_fpr20.py'))
    assert zero['optimal']['counts']['fp']==0
    assert zero['optimal']['counts']['detected_events']==sum(zero['best_hits_by_prefix'])
    draws=np.random.default_rng(RNG_SEED).integers(0,20,(BOOTSTRAPS,20))
    cal=[]
    tests=[]
    scenario=[]
    raw_abl=[]
    cert=[]
    for g,names in METHODS.items():
        ref=next(iter(names))
        full=[read(D/g/f'seed_{s:02d}.json')['reports'] for s in range(20)]
        records=[r[ref] for r in full]
        old=[read(ROOT/g/f'seed_{s:02d}.json')['reports'][ref] for s in range(20)]
        groups={'raw':[r['before_calibration'] for r in records],'v1':old,
                'uniform':[r['uniform_instead_of_learned'] for r in records],'final':records}
        for label,rows in groups.items():
            for k in METRICS:
                x=np.array([r[k] for r in rows])
                cal.append(dict(experiment=g,variant=label,metric=k,**describe(x,draws)))
                if label!='final' and k in MAIN:
                    delta=np.array([r[k] for r in records])-x
                    directed=delta if k=='DR' else -delta
                    won=int(np.sum(directed>0))
                    lost=int(np.sum(directed<0))
                    tests.append(dict(experiment=g,reference='final',other=label,metric=k,**describe(delta,draws),
                                      wins=won,losses=lost,ties=20-won-lost,p_sign=sign_test(won,lost)))
        for m in names:
            rows=[r[m] for r in full]
            for sc in rows[0]['scenarios']:
                rr=[r['scenarios'][sc] for r in rows]
                out=dict(experiment=g,method=m,scenario=sc)
                for k in ('loss','FPR','DR','false_switches','braking_prob','first_delay_mean','conditional_event_detection'):
                    values=[r[k] for r in rr]
                    out[k]=None if None in values else float(np.mean(values))
                scenario.append(out)
            if g=='E4':
                for k in MAIN:
                    x=np.array([r['before_calibration'][k] for r in rows])
                    raw_abl.append(dict(method=m,metric=k,**describe(x,draws)))
            mu={}
            for k in ('W_mean','W_lo','W_hi','self_eval_dJ','delta_under','mean_minus_self','raw_training_B',
                      'raw_training_rounds','idle_loss','idle_false_switches'):
                x=[r.get(k) for r in rows]
                mu[k]=float(np.mean(x)) if None not in x else None
            cert.append(dict(experiment=g,method=m,**mu,upper_lower_separation_vs_reference=sum(
                r[ref]['W_hi']<r[m]['W_lo'] for r in full)))
    adjust_holm(tests)
    for name,rows in [('calibration',cal),('calibration_paired',tests),('scenario_means',scenario),
                      ('ablation_raw',raw_abl),('confidence',cert)]:
        write_csv(OUT/(name+'.csv'),rows)
    def value(g,m,k):
        return results[g]['methods'][m][k]['mean']
    def rank(g,k):
        return results[g]['methods'][next(iter(METHODS[g]))][k]['rank']
    def cm(g,v,k):
        return next(x['mean'] for x in cal if x['experiment']==g and x['variant']==v and x['metric']==k)
    def ctable(g):
        return table(['策略']+WIDTHS,[[label]+[fmt(k,cm(g,v,k)) for k in MAIN] for v,label in CHECKS.items()])
    def res_table(g):
        rows=[]
        for m,label in METHODS[g].items():
            values=results[g]['methods'][m]
            def cell(k):
                val=fmt(k,values[k]['mean'])
                return '**'+val+'**' if values[k].get('rank')==1 else val
            rows.append([label]+[cell(k) for k in MAIN]+[fmt('L_max',values['L_max']['sd'])])
        return table(['方法']+WIDTHS+['损失标准差'],rows)
    def best(g,k):
        return '、'.join(label for m,label in METHODS[g].items() if results[g]['methods'][m][k]['rank']==1)
    ranks=table(['指标','E2 最优均值','FSP 名次','E4 最优均值','完整方法名次'],
      [[ZH[k],best('E2',k),str(rank('E2',k))+'/10',best('E4',k),str(rank('E4',k))+'/7'] for k in MAIN])
    overall=all(rank(g,k)==1 for g in ('E2','E4') for k in MAIN)
    sw0,sw1=[cm('E2',v,'false_switches') for v in ('raw','final')]
    br0,br1=[cm('E2',v,'braking_prob') for v in ('raw','final')]
    paths=list((ROOT/'dev').glob('stage_*.json'))+list((ROOT/'dev').glob('challenge_?.json'))+list((ROOT/'dev').glob('gate_?.json'))
    assert len(paths)==12
    tries=sum(len(read(p)) for p in paths)
    lines=['# CBTC 核验调度实验复核',
        '## 结论',
        ('两组实验的五项均值均达到最优或并列最优。' if overall else '**同一策略在全部指标上同时最优的目标未达到。**')+
        f'在 E2 中，校准后每回合误切换从 {sw0:.5f} 次变为 {sw1:.5f} 次，相对减少 {(1-sw1/sw0)*100:.2f}%。'
        f'至少一辆后车制动的概率从 {br0*100:.3f}% 变为 {br1*100:.3f}%，下降 {(br0-br1)*100:.3f} 个百分点。'
        '这些比较使用相同训练表、场景和随机样本。之前按各方法最强候选统计的制动概率采用了不同的场景分布，不能与本表直接相减。',
        ranks,
        '名次按未四舍五入的 20 种子均值计算，平局并列。名次不能代替显著性判断。被动组不产生告警，误报和误切换的理论下限均为零，同时发现率也为零。实际可比较的问题是降低误报时能保留多少发现能力。',
        '## 对比实验 E2',res_table('E2'),'![E2](comparison.png)',
        '每行使用同一冻结策略计算所有指标。FSP 指带观测校准的 FSP，Vanilla FSP 为原有普通自博弈基线。IUI 与 IUI-Rand 沿用原设计，可访问连续报告年龄、速度和间隔等额外信息。不能把两者与量化观察算法的差异完全归因于学习方法。',
        '## 消融实验 E4',res_table('E4'),'![E4](ablation.png)',
        '七个版本共用校准规则。Global bound 与 Default support 改变支持界，Biased averaging 复用搜索轨迹，Last round 直接返回更新后的末轮表，No round cap 取消轮内预算上限，Original range 使用 [0,1] 收益范围并关闭确定性转移缩减。最后一项同时改变两个设置。取消上限时第一轮耗尽搜索预算，返回空表，按合法动作均匀回退。校准只改已有条目，因此该行也反映了表覆盖不足。详见[校准前消融](ablation_raw.csv)。',
        '## 改善来自哪里','### E2 的配对比较',ctable('E2'),'### E4 的配对比较',ctable('E4'),
        '均匀概率对照保留每个训练种子访问过的历史集合，将表内概率替换为均匀分布，再接受完全相同的校准。它隔离了动作概率的贡献，保留了训练得到的历史覆盖。若该对照接近或超过完整方法，就不能把改善完全归因于 FSP 学习。']
    control=[]
    for t in tests:
        if t['experiment']!='E2' or t['other'] not in ('raw','uniform'):
            continue
        factor=100 if t['metric'] in ('FPR','DR','braking_prob') else 1
        control.append([CHECKS[t['other']],ZH[t['metric']],f"{factor*t['mean']:+.5f}",
            f"[{factor*t['ci95_lo']:+.5f}, {factor*t['ci95_hi']:+.5f}]",f"{t['wins']}/{t['ties']}/{t['losses']}",f"{t['p_holm']:.5g}"])
    lines += [table(['E2 对照','指标','最终减对照','配对 95% 区间','胜/平/负','Holm p'],control),
        '率的差为百分点。校准诊断在 E2、E4 的 30 次比较中单独作 Holm 校正。符号检验看配对方向，重采样区间描述均值差。混合策略的效果包括额外开发集校准的贡献，各算法的正式训练与评估回合数相同，调参总费用不同。',
        '## 置信界与自评低估',
        '外部候选最大均值为 W_mean。W_lo 是对该候选集合求同时下置信界后取最大，W_hi 由独立响应搜索及无攻击基准下界得到。自评差统一取 W_lo 减自评损失，正值表示按此口径发现低估。候选均值减自评只作附表诊断。这些界针对每个种子，表中列出跨种子均值，不能据此断言所有种子都认证分离。',
        table(['E2 方法','W_mean','W_lo','W_hi','自评','自评差','与 FSP 分离的种子数'],
           [[METHODS['E2'][r['method']]]+[fmt('loss',r[k]) for k in ('W_mean','W_lo','W_hi','self_eval_dJ','delta_under')]+
              [str(r['upper_lower_separation_vs_reference'])] for r in cert if r['experiment']=='E2']),
        '最后一列要求同一随机种子上 FSP 的上界严格小于对照的下界。未定义自评的规则留空。训练阶段的原始上界没有转用于校准策略。终端采用正的双侧 Hoeffding 半径，只有已知唯一后继的非终端转移可免转移误差。对实际返回策略重新计算下界。末轮未获训练评估时只保留先验范围。',
        '### 单独的补充检验',
        table(['Tier A 方法','双侧界均值','精确双侧间隙','精确单侧间隙','出现违反的种子'],
          [[r['method']]+[f"{r[k]:.6f}" for k in ('B','exact_two_sided','exact_gap')]+[str(round(20*r['violated']))+'/20'] for r in sup if r['tier']=='TierA']),
        table(['Tier B 界设置','W_hi 均值','平均节点数'],[[r['method'],f"{r['W_hi']:.5f}",f"{r['nodes']:.1f}"] for r in sup if r['tier']=='TierB']),
        'Tier A 以精确线性规划和逐轮最佳响应核验小型博弈。20 种子的经验覆盖不能证明理论覆盖率。Tier B 另训 20 张表，各表冻结第一版校准，在四种界设置下各跑 120 万回合，用来比较界宽。最终策略使用主实验单独计算的界。',
        '## 评价口径与实验预算',
        '运营损失的单位为任务秒。每个场景分别计算三车截断完成时间之和相对同扰动无攻击、无主动核验基准的增量，再取六个场景的最大均值。它反映指定场景池，不代表所有可能情况。另列六场景平均值及空闲对照。',
        '系统误报率以可核验源时隙的全部非目标链路记录为分母，包含正常、中断及诱饵。告警即计入，只有受理后才计实际误切换。事件发现率统计全部四个时隙，按链路和连续同类正事件合并，原始告警按证据来源匹配。同一事件最多发现一次。每组六场景有 9 个事件，其中 8 个有核验机会，发现率结构上限为 88.889%。',
        'E2 有 10 种方法，学习方法每种子训练 140 万回合。全部方法各做 140 万回合外部响应搜索，每候选配对 1 万回合。E4 的 7 个版本各训练 90 万回合，外部搜索 60 万回合，每候选配对 8,000 回合。主表共计 2.66 亿训练回合、3.64 亿外部搜索回合、1,872 万个固定场景回合和 312 万个无攻击对照回合。开发训练、第一版额外评估、补充检验单列。',
        f'开发集使用三个额外训练种子，经 12 个阶段共评估 {tries} 个配置项，含重复参照。开发评分为最大损失 + 0.25 × 平均损失 + 30 × 误报率 + 9 × (1 − 事件发现率) + 6 × 误切换 + 12 × 制动概率 + 4 × 无攻击误切换，各率用小数。后两次筛选均要求独立验证样本中的五项均值同时改善。开发和测试采用相同场景类型，独立随机种子，未验证新场景泛化。',
        '最终规则在首个核验机会默认等待，若第二条链路有异常，以 0.1 概率启动该链路短窗。第二、三次机会的先验权重为 0.97 和 0.90，第一条链路的相对优先权为 500。剩余部分采用重新加权的 FSP 概率。最后一次机会对第二条链路新出现的异常将短窗概率移至长窗。缺失的历史按原协议回退。规则只依赖当前及历史观测，部署时不读取事件真值。先验权重很高，完整方法应标为校准 FSP。',
        '种子是统计独立单位。每组 20 个种子，95% 区间基于 20,000 次配对重采样。主表使用双侧精确符号检验，排除平局，E2 的 27 次、E4 的 18 次比较分别作 Holm 校正。没有把仿真回合当成训练种子，也没有选择各指标最好的不同策略。图中误差线为逐项 95% 区间。',
        '## 可核查的数据',
        '[汇总和标准差](primary.csv) · [全部指标](methods.csv) · [逐种子结果](seeds.csv) · [配对显著性](paired.csv) · [校准对照](calibration.csv) · [校准配对](calibration_paired.csv) · [分场景](scenario_means.csv) · [置信界与自评](confidence.csv) · [补充检验](supplement.csv) · [日志核对](../audit.json) · [复现说明](../../../../REPRODUCE.md)']
    e2=[read(D/'E2'/f'seed_{s:02d}.json')['reports'] for s in range(20)]
    e4=[read(D/'E4'/f'seed_{s:02d}.json')['reports'] for s in range(20)]
    dp=describe(np.array([t['Certified_FSP']['braking_prob']-t['B4b_DR_RL']['braking_prob'] for t in e2])*100,draws)
    nearby={m:sum(t[m]['policy_sha256']==t['Full_Alg1']['policy_sha256'] for t in e4) for m in METHODS['E4']}
    same=[METHODS['E4'][m] for m,c in nearby.items() if m!='Full_Alg1' and c==20]
    dr_p=max(t['p_holm'] for t in results['E2']['paired'] if t['metric']=='DR')
    def pair(g,m,k):
        return next(t for t in results[g]['paired'] if t['other']==m and t['metric']==k)
    def rival(m):
        return next(t for t in cert if t['experiment']=='E2' and t['method']==m)['W_mean']
    last=pair('E4','A4a_LastRound','L_max')
    biased=pair('E4','A3_BiasedAveraging','L_max')
    passed=[ZH[x['metric']] for x in tests if x['experiment']=='E2' and x['other']=='uniform' and x['p_holm']<.05]
    separated=sum(t['upper_lower_separation_vs_reference'] for t in cert if t['experiment']=='E2')
    saturated=sum(t['Full_Alg1']['raw_training_B']==.25 for t in e4)
    put(OUT/'diagnostics.json',dict(braking_diff_vs_dr_rl_pp=dp,same_policy_count=nearby,max_dr_adjusted_p=dr_p))
    lines.insert(lines.index('![E2](comparison.png)')+1,
        f"最终 FSP 对九个基线的事件发现率均更高，配对符号检验经 Holm 校正的最大 p 值为 {dr_p:.5f}。"
        f"与 IUI 对比，发现率提高 {(value('E2','Certified_FSP','DR')-value('E2','B3_IUI','DR'))*100:.3f} 个百分点，"
        f"最大场景平均损失增加 {value('E2','Certified_FSP','L_max')-value('E2','B3_IUI','L_max'):.4f} 任务秒。发现率在 {pair('E2','B3_IUI','DR')['wins']} 个种子上较高，损失在 {pair('E2','B3_IUI','L_max')['losses']} 个种子上较高。"
        f"制动概率比 DR-RL 高 {dp['mean']:.4f} 个百分点，差值的配对 95% 区间为 [{dp['ci95_lo']:.4f}, {dp['ci95_hi']:.4f}] 个百分点，无法区分二者的制动表现。")
    lines.insert(lines.index('![E4](ablation.png)')+1,
        f"逐种子核对策略文件后，{'、'.join(same)} 在全部 20 个种子上均与完整版本的部署表完全一致。这些柱等高源于相同策略输出。"
        f"完整方法有 {saturated} 个种子的训练归一化双侧界处在先验宽度 0.25，无法证明这些组件改善了部署表现。"
        f"末轮输出的运营损失均值仅低 {last['mean_diff']:.5f} 任务秒，20 对中 {last['ties']} 对持平。复用搜索轨迹的版本误报率和发现率均值较好，运营损失却增加 {-biased['mean_diff']:.5f} 任务秒。")
    lines.insert(lines.index('## 置信界与自评低估'),
        f"均匀概率对照已达到 {cm('E2','uniform','DR')*100:.3f}% 发现率，说明大部分改善可以由校准与历史覆盖解释。"
        f"恢复学习概率后，损失再降低 {cm('E2','uniform','L_max')-cm('E2','final','L_max'):.5f} 任务秒，制动概率再降低 {(cm('E2','uniform','braking_prob')-cm('E2','final','braking_prob'))*100:.5f} 个百分点。"
        f"五项指标中，{'、'.join(passed) or '无指标'}通过校准对照的 Holm 校正。")
    lines.insert(lines.index('### 单独的补充检验'),
        f"加入额外候选后，最终 FSP 的最大候选平均损失为 {rival('Certified_FSP'):.5f} 任务秒，IUI 为 {rival('B3_IUI'):.5f}。全部 E2 对照中共出现 {separated} 次 FSP 上界低于对照下界。六场景上的高发现率不能推出更好的自适应最坏损失。")
    pos=lines.index('## 评价口径与实验预算')
    lines[pos:pos]=['## 零误报条件的独立诊断',
        f"另外取每个场景 {zero['n_per_script']:,} 个配对随机样本，共 {zero['n_per_script']*6:,} 个回合。"
        f"只允许使用原来的离散观测、合法动作和自己的历史。要求这些样本上误报告警为零时，最多发现 {zero['optimal']['counts']['detected_events']:,} / {zero['optimal']['counts']['events']:,} 个事件，"
        f"发现率为 {zero['optimal']['DR']*100:.3f}%。使用额外连续信息的 IUI 在同一批样本上为 {zero['IUI']['DR']*100:.3f}%，误报率为 {zero['IUI']['FPR']*100:.3f}%。",
        "计算时先检验第一次决策的四种可见状态。每一种状态下，四种核验动作都会在至少一条非目标记录上产生误报，因此必须等候。"
        "第二次决策逐一枚举合法动作，末次决策按可见历史分别选择不产生误报且能新增最多发现的动作，再反推第二次决策。持续事件只计一次。"
        "构造出的最优表已用原仿真器前向回放，事件数与动态规划相等。"
        "这个上限仅适用于该有限样本上确定性历史策略，以及在该样本上要求期望误报为零、决策随机性独立的混合策略。它不等于总体上界，未用于正式调参。[独立诊断明细](../zero_fpr.json)。"]
    (OUT/'实验复核.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    print('Report written',OUT)
if __name__=='__main__':
    report()
