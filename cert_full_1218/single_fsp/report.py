"""Generate a Chinese research note directly from checked results."""
from analysis import *
def report():
    d=pd.read_csv('summary/overview.csv').set_index('method')
    counts=pd.read_csv('summary/counts.csv').set_index('method')
    tests=pd.read_csv('summary/paired.csv').set_index(['against','metric'])
    dc=pd.read_csv('summary/dominance.csv').set_index('method')
    names_cn=dict(loss='运营损失',fpr='误报率',recall='发现率')
    peers=['Cert_FSP','FSP_Balance','FSP_Efficient','B5_MixBR','B7_OS_MCCFR','Abl_NoFSP']
    labels=['原 Cert-FSP','上一轮均衡版','上一轮低延误版','B5 混合响应','B7 OS-MCCFR','移除 FSP 先验']
    lp=json.loads(Path('evidence/verified.json').read_text())
    joint=pd.read_csv('evidence/joint.csv').set_index('target')
    v=d.loc[primary];r=d.loc['Cert_FSP'];u=d.loc['Abl_NoFSP']
    chk=json.loads(Path('summary/checks.json').read_text())
    q=counts.loc[primary]
    def delta(s,t,metric):
        return f'{s[metric]-t[metric]:+.6f}' if metric=='loss' else f'{100*(s[metric]-t[metric]):+.5f}'
    def title(s):
        return f'{s.loss:.5f} 任务·秒、误报率 {100*s.fpr:.4f}%、发现率 {100*s.recall:.4f}%'
    def comparison(b):
        return f"平均运营损失变化 {delta(v,b,'loss')} 任务·秒，误报率变化 {delta(v,b,'fpr')} 个百分点，发现率变化 {delta(v,b,'recall')} 个百分点"
    def p_str(p):
        return f'{p:.6f}' if p>=.000001 else '<0.000001'
    def sig(peer):
        passed=[j for j in metrics if tests.loc[(peer,j),'holm']<.05]
        return '、'.join(names_cn[j] for j in passed)+'的配对方向通过多重校正' if passed else '三项指标的配对方向均未通过多重校正'
    signed=[]
    for label,peer in zip(labels,peers):
        for m in metrics:
            z=tests.loc[peer,m];scale=1 if m=='loss' else 100
            signed.append(f"|{label}|{names_cn[m]}|{z['diff']*scale:+.6f}|[{z.lo*scale:+.6f}, {z.hi*scale:+.6f}]|{int(z.wins)}/{int(z.ties)}/{int(z.losses)}|{p_str(z.holm)}|")
    def cell(row,m):
        text=f'{row[m]:.5f}' if m=='loss' else f'{100*row[m]:.4f}%'
        return ('**'+text+'**') if row[m+'_rank']==1 else text
    order=[primary,'Cert_FSP','FSP_Balance','Abl_NoFSP']+[i for i in names if i not in (primary,'Cert_FSP','FSP_Balance','Abl_NoFSP')]
    table=[]
    for b in order:
        a=d.loc[b]
        table.append(f"|{b}|{cell(a,'loss')}|{cell(a,'fpr')}|{cell(a,'recall')}|{a.W_est:.5f}|{a.W_lo:.5f} 至 {a.W_hi:.5f}|")
    allbest=('三项同时第一的策略为'+'、'.join(chk['first_on_all'])) if chk['first_on_all'] else '没有一个策略在三项指标上同时排名第一'
    winner=[d.index[d[m+'_rank']==1].str.cat(sep='、') for m in metrics]
    def target_line(a):
        row=joint.loc[a]
        if pd.isna(row.min_fpr_matching_loss_recall):return '即使不限制误报率，最低损失和最高发现率也无法同时达到。'
        return f"同时追平最低损失和最高发现率需要至少 {100*row.min_fpr_matching_loss_recall:.4f}% 的误报率。这一组对照的最低误报率为 {100*row.fpr:.4f}%。"
    first=joint.loc['all']
    o=lp['exact_zero_min_loss'];h=lp['exact_zero_max_recall']
    primary_other=dc.loc[primary]
    crosses=primary_other.strictly_better_on_all
    crosses='、'.join(str(crosses).split('|')) if pd.notna(crosses) else '无'
    ranked=[int(v[k+'_rank']) for k in metrics]
    loss_bound=d.loss.min()
    table_lines='\n'.join(table)
    test_lines='\n'.join(signed)
    limits=pd.read_csv('limits.csv').iloc[-1]
    audit=pd.read_csv('evidence/conditional.csv')
    doc=f"""# FSP 单一策略的运营损失、误报率与发现率

[三项主指标及辅助指标](summary/overview.csv) · [真实回合计数](summary/counts.csv) · [配对统计](summary/paired.csv) · [可行性检查](evidence/joint.csv) · [复现方法](REPRODUCE.md)

## 同一策略的复验结果

**FSP_One** 的平均运营损失为 {title(v)}。与原 Cert-FSP 相比，{comparison(r)}。{sig('Cert_FSP')}。与上一轮均衡版相比，{comparison(d.loc['FSP_Balance'])}。

19 种方法中，FSP_One 的三项排名依次为 **第 {ranked[0]}、第 {ranked[1]}、第 {ranked[2]}**。平均运营损失最低的是 {winner[0]}，误报率最低的是 {winner[1]}，发现率最高的是 {winner[2]}。{allbest}。每种方法的三项指标均来自同一策略、同一组种子。

FSP_One 在三项均值上同时严格领先的对照共有 {int(primary_other.strict_win_count)} 个，包括 {crosses}。该比较按数值排序，显著性另列。所有原有对照和移除 FSP 先验的消融都保留在排名中。

![三项指标在全部 19 种方法间的比较](figures/comparison.png)

## 指标与原始分母

- **运营损失**　六个共同场景等权，每回合使用同一外生随机场下任务总时间与基准任务总时间之差 ΔJ。单位为任务·秒，沿用 60 秒截尾和原有动力学。每种方法共 {int(q.attacked):,} 个有扰动回合。原论文目标的最坏损失估计及其评估区间仍单列。
- **误报率**　无攻击环境下，至少一个核验返回告警的回合占全部无攻击回合的比例。良性信道波动保留。FSP_One 为 {int(q.normal_alarm):,} / {int(q.normal_N):,}。B0 从不核验，按定义误报率为零，发现率也为零。
- **发现率**　有攻击尝试的回合中，至少一次正确命中的比例。正确命中要求核验所用的同链路启动窗口内存在实际生效的攻击记录，且该次作业在时域结束前或恰好结束时返回告警。FSP_One 为 {int(q.hit):,} / {int(q.attacked):,}。每个回合最多计一次。四类攻击记录均纳入；良性中断、备用遮蔽或切换覆盖的记录不算攻击证据。告警和证据在窗口内共存不构成因果归因。
- **边界**　无核验、无效和超时均无阳性。冷却期未受理的告警仍计入告警统计。末次调度回调之后、时域结束之前实际返回的结果同样统计。检测和受理时的误切换不同，故误报率不能用误切换次数换算。附表的机会级指标改按前一整期是否有针对该链路的尝试计算，仅用于敏感性检查。

## 全部比较

粗体为该列最优样本均值。末两列按每个种子分别计算最坏损失估计和上下界，再跨种子取均值。其统计对象与前三列不同。

|策略|平均运营损失 ↓|误报率 ↓|发现率 ↑|最坏估计 ↓|最坏损失区间端点均值|
|---|---:|---:|---:|---:|---:|
{table_lines}

FSP_One 的最坏损失估计相对原版为 {v.W_est-r.W_est:+.5f} 任务·秒。共同场景下，误切换由 {r.false_sw:.5f} 变为 {v.false_sw:.5f} 次/回合，制动概率由 {r.brake:.4%} 变为 {v.brake:.4%}，停车概率由 {r.stop:.4%} 变为 {v.stop:.4%}。按各自最坏损失条件统计，FSP_One 制动概率为 {v.worst_brake:.4%}。[原始评估](data/raw.csv) · [分场景结果](summary/scenarios.csv)

## 三项同时领先的可行性

开发集包含 2 批独立样本。同样可见历史必须选用同样的动作分布。枚举 17 条合法防御路径后，在两批合并样本上得到的单项损失下限为 {limits.min_loss:.5f}，发现率上限为 {limits.max_recall:.4%}。施加零误报约束后，两个单项界限分别为 {limits.zero_fp_min_loss:.5f} 和 {limits.zero_fp_max_recall:.4%}。

冻结策略后，又在 20 组复验随机场上做了独立的可行性诊断。允许每个训练种子使用不同策略表，每个种子内七种场景共用一张表，按策略私有随机数取期望。**与 19 个实测方法的最好均值逐项比较，{target_line('all')}** 若要求零误报，最低平均损失为 {o:.5f}，最高发现率为 {h:.4%}。当前实测的单项最好值为 {loss_bound:.5f} 和 {d.recall.max():.4%}。

即使排除从不核验的 B0，其余方法中最低误报率也只有 {joint.loc['without_B0','fpr']:.4%}，仍低于同时满足另外两项要求的下限。只与原始九种方法比较，{target_line('original_nine')}

若保持 FSP_One 当前实测误报率和发现率，样本内可达到的最低平均运营损失为 {joint.loc['FSP_One','min_loss_matching_fpr_recall']:.6f}，相对实测值可下降约 {v.loss-joint.loc['FSP_One','min_loss_matching_fpr_recall']:.6f} 任务·秒。由于实测策略作了动作抽样，这个微小差距也包含抽样波动。[独立回推的误报率下界](evidence/dual.csv) 与线性规划解一致，最大绝对差为 {pd.read_csv('evidence/dual.csv').gap.max():.2e}。

复验诊断只输出数值界限，没有把测试求解结果用于改策略。结论只针对当前合成模型、原三档观测及这些样本，不代表总体不可达或实际设备性能。

![条件可行界限与实测点](figures/envelope.png)

## 哪些改进来自自博弈

沿用 Cert-FSP 训练，在可见历史上将训练动作频率与开发集估计的三项代价结合。运行时不读场景编号、模拟真值、私有检测特征或未来观测。开发集额外运行 714 万条防御路径，供 FSP_One 和 Abl_NoFSP 共享。旧基线没有使用这项校准，训练与评估预算按原设计执行。变更部署后重新计算评估区间，不承接原版训练证书。

消融 Abl_NoFSP 将学习先验替换成均匀分布，保留校准步骤。FSP_One 相比该对照的{comparison(u)}。{sig('Abl_NoFSP')}。FSP 学习影响校准时的动作先验以及开发集中未见历史的回退，无法将相对旧方法的总收益都归于 FSP。两个方法平均每个种子有 {chk['changed_history_rows_mean']:.2f} 个历史的动作分布存在差异，统计阈值为总变差距离超过 1e-8。[分布检查](summary/policy_checks.csv)

## 配对检验

以下差值为 FSP_One 减对照。运营损失单位为任务·秒，两个比率的差值单位为百分点。按独立训练种子及配套随机场配对，20,000 次 bootstrap 得到单项 95% 均值差区间。双侧符号检验删除并列，按 18 个对照 × 3 个指标统一做 Holm 校正。检验针对同向改善的频率，和单项均值区间可以给出不同判断。

|对照|指标|均值差|单项区间|胜/平/负|校正后 p|
|---|---|---:|---:|---:|---:|
{test_lines}

## 验收与复现

主方案及权重在新种子复验前锁定。每种子 5 项独立训练 × 800 万回合，共 20 个新种子、8 亿训练回合。派生部署共享同一 Cert-FSP 表。380 份正式评估各含上侧 60 万回合、10 个候选各 3 万回合及空闲 3 万回合。每种子另用 15 万独立基准。主表的六场景数据来自原评估内的共同场景，不重复增加评估回合。另有 7,140 万条诊断路径用于核对可行性。

加入记录前后的 71,400 个回放结果摘要一致。每个作业的窗口核对还使用独立时间索引实现。本轮仅重跑四期 E3，E4 至 E6 及其他时域未扩展。以上结果只用于合成仿真研究。

[复验前设定](data/protocol.json) · [训练评估日志](data/progress.log) · [回放验收](checks.json) · [正式验收](summary/checks.json) · [独立可行性诊断](evidence/verified.json)
"""
    Path('README.md').write_text(doc,encoding='utf8')
if __name__=='__main__':report()
