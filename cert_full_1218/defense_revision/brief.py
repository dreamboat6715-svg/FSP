"""Write experiment notes using only the independent replication outputs."""
from pathlib import Path
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd
os.chdir(Path(__file__).resolve().parent)
data=pd.read_csv('final/overview.csv').set_index('method')
model=pd.read_csv('final/main.csv').set_index('method')
cmp=pd.read_csv('final/paired.csv')
chk=json.loads(Path('final/verified.json').read_text())
assert chk['complete']
def check(target,other,measure,panel):
    x=cmp[(cmp.target==target)&(cmp.baseline==other)&(cmp.metric==measure)&(cmp.panel==panel)]
    assert len(x)==1
    return x.iloc[0]
def row(key):
    n=data.loc[key]
    return f"|{key}|{n.W_est:.5f}|{n.W_hi:.4f}|{n.loss:.4f}|{n.false_sw:.5f}|{n.brake*100:.3f}%|{n.stop*100:.3f}%|{n.cool_hit:.4f}|{n.unfinished:.4f}|"
names=['Cert_FSP','FSP_Balance','FSP_Care','FSP_Efficient','FSP_Mixed','FSP_Screen','FSP_Project','Rule_Fixed','Rule_Prior']+list(data.index[:8])
table='\n'.join(row(k) for k in names)
compared=[]
for category,col,label,scale in [
 ('E3','W_est','最坏损失',1),('E3','W_hi','最坏上界',1),('common6','loss','六场景平均损失',1),
 ('common6','false_sw','误切换',1),('common6','brake','制动（百分点）',100),('common6','stop','停车（百分点）',100),
 ('common6','cool_hit','冷却重叠',1),('common6','unfinished','未完成数',1)]:
    x=check('FSP_Balance','Cert_FSP',col,category)
    compared.append(f'|{label}|{scale*x.delta:+.5f}|[{scale*x.ci_lo:+.5f}, {scale*x.ci_hi:+.5f}]|{x.wins}/{x.ties}/{x.losses}|{x.holm:.5f}|')
contrasts='\n'.join(compared)
m=check('FSP_Balance','B7_OS_MCCFR','W_est','E3')
f=check('FSP_Balance','Rule_Fixed','W_est','E3')
dist=pd.read_csv('final/separation.csv')
count=int(dist.loc[(dist.target=='FSP_Balance')&(dist.other=='B7_OS_MCCFR'),'separated'].iloc[0])
s=data.loc['FSP_Balance'];o=data.loc['Cert_FSP'];care=data.loc['FSP_Care']
body=f"""# 四期 CBTC 仿真 · FSP 防御策略优化与独立复验

[最终结果表](final/overview.csv) · [逐项排名](final/ranks.csv) · [八项指标的权衡](final/pareto.csv) · [复现说明](REPRODUCE.md) · [验收记录](final/verified.json)

本次使用 12 月 18 日晚重构的四期模型。主实验只改动防御部署方式，沿用原训练、动力学、可见观测、资源约束和评估器。原版、第一批复验与最终复验均保存。下列主表数字均来自最终复验的 5600 至 5619 号种子。

## 结果与选择

**均衡版 FSP_Balance** 是最终复验前确定的主方案。相对同批原版，最坏损失由 {o.W_est:.3f} 降至 {s.W_est:.3f} 任务·秒。六个共同场景中，平均损失由 {o.loss:.3f} 降至 {s.loss:.3f}，误切换减少 {(1-s.false_sw/o.false_sw)*100:.2f}%，制动概率变化 {(s.brake-o.brake)*100:+.3f} 个百分点，冷却重叠变化 {s.cool_hit-o.cool_hit:+.3f} 次/回合。

**低误切换版 FSP_Care** 用于优先控制误切换和制动的场景。六场景的 {chk['common_episodes_per_method']:,} 个样本回合内共记录 {round(care.false_sw*chk['common_episodes_per_method']):,} 次误切换。制动概率为 {100*care.brake:.3f}%，平均损失为 {care.loss:.3f} 任务·秒。即使观察到零次误切换，也只能对当前样本作此表述，空闲条件与最坏损失条件另列。

**低延误版 FSP_Efficient** 在六场景平均损失、停车概率和未完成数上取得最低样本均值。与 B5 相比，平均损失低 0.00383 任务·秒，停车概率低约 0.00033 个百分点。停车概率的校正后差异不显著。制动概率为 95.825%，高于均衡版和低误切换版。

**范围与代价**　固定概率规则的最坏损失点估计最低，纯规则对照的上界最低。各自最坏损失条件下的制动概率均为 100%。在共同六场景中，均衡版的制动概率降低只有 13/20 个种子同向，校正后不显著。停车概率上升 0.112 个百分点，冷却重叠次数也增加。定量比较见下表。

![四期复验](figures/replication.png)

## 同一批实验的完整均值

|版本|最坏估计|上界|平均损失|误切换|制动|停车|冷却重叠|未完成数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

前两列由原评估器对每个种子单独计算后取均值。其余六列在相同的六个内置场景中等权比较。损失单位为任务·秒，误切换、冷却重叠和未完成数均为每回合均值。未完成数受 60 秒截尾影响。[原口径完整表](final/main.csv) 保留各策略自身损失最大条件下的制动、停车、延误等指标，[分场景表](final/scenario.csv) 另列空闲条件 6。两种统计对象不能混用。

## 同一策略的收益与代价

差值为均衡版减原版，负值表示该成本下降。区间为按种子配对的单项 95% bootstrap 区间，胜、平、负为种子数。p 值按 {chk['compared_tests']:,} 项比较统一做 Holm 校正。

|指标|均值差|单项区间|胜/平/负|校正后 p|
|---|---:|---:|---:|---:|
{contrasts}

相对 B7，均衡版的最坏损失差为 {m.delta:+.5f}，配对区间为 [{m.ci_lo:+.5f}, {m.ci_hi:+.5f}]，校正后 p 为 {m.holm:.5f}。均衡版上界严格低于 B7 下界的种子有 {count}/20 个。均值排序、种子间配对差和单种子的上下界分离回答不同的问题。[配对差](final/paired.csv) · [区间分离](final/separation.csv)

**学习贡献**　纯规则对照不读取训练表。投影版与纯规则的首次可选动作在 {chk['equal_first_actions']}/20 个种子的所有观测下相同。均衡版额外使用 FSP 学到的短窗频率，平均频率为 {chk['mean_vote']:.4f}，收缩后为 {chk['mean_gate']:.4f}。均衡版与固定概率规则的最坏损失差为 {f.delta:+.6f}，校正后 p 为 {f.holm:.5f}。不能把部署规则本身的贡献都归给自博弈学习。[每种子核验概率](final/weights.csv)

**适用边界**　原 Cert_FSP 的训练证书平均值为 {chk['original_train_cert']:.4f}。改变部署策略后重新评估其损失区间，未继承旧训练证书。[统一外部上界](final/external_summary.csv) 是在原 ORLC 假设下额外推得的量。没有一个版本在所列八项指标上同时取最低值。这里的结论只针对合成模型，不能用于实车安全判断。

## 为什么不能同时达到全部最低值

在两批独立开发样本中，完整枚举 17 条可行防御路径，并约束相同观测历史必须使用相同策略。六场景等权平均损失最低约 18.38 任务·秒。要求误切换为零后，最低平均损失约为 23.93。对应的制动概率也不同。这是指定信息集和经验样本内的可行性检查，不是动态博弈的总体最优证明。[枚举原始统计](frontier_raw.csv) · [线性规划样本内及交叉结果](frontier.csv) · [均衡版参数附近的结果](tables/calibration.csv)

![误切换限制与平均损失的取舍](figures/frontier.png)

## 实验记录

- **第一批**　在 4100 至 4119 号种子中完成 100 个训练实例、280 份部署评估与 80 份补充评估。补充实验候选数量不同，单独保存在 [补充表](tables/care.csv)。[第一批主表](tables/main.csv) · [共同场景表](tables/common_six.csv) · [原版回放误差](tables/replay_error.csv)
- **最终复验**　新 20 个种子全部重训。原 5 个学习方法每个种子各用 800 万回合，共 8 亿。原 9 项和 8 项新增部署或规则对照共 340 份，每份上侧 60 万回合，10 个候选各 3 万回合，另有空闲 3 万。各派生版共享原 Cert-FSP 防御表，不把共享训练重复计入。相同外生随机场配对，全部原始均值和源文件哈希在 [复验目录](results/replication) 中。
- **Tier A**　复核原 400 个终点及 8,000 个检查点，另做 4 亿次匿名数值表抽样。已知冻结模型具有纯防御最优解。分位分层加同组均值填补把平均防御遗憾降至 0.00007373，去掉历史平均后的重加权结果并列。该分层接口有额外信息，不能与原黑箱训练直接排名。[数值模型与归因](numeric/README.md)
- **E4 至 E6**　本次只核对原始预算和证书适用性，没有对新增策略重跑这些组。A4 部署末轮和主选轮不同，配套核对表不显示错配的训练证书。原文件均未改动。[原始预算核对](tables/archived_budgets.csv) · [A4 核对](tables/old_E5_checked.csv)
"""
Path('README.md').write_text(body,encoding='utf8')
