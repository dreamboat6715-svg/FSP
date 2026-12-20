# 复现与口径

## 目录和数据

这是用户在 12 月 18 日晚更新的四期合成调度模型的独立扩展。原目录的 src、results 和论文图表不改动。把本目录放在该版本的 cert_full_1218 下，与 src 和 results 同级。原脚本 run_all.py 仍按原定义执行。本目录的 run.py 只抽取 E3 原始训练与评估段，评估器增加七份已有分组统计的副本，训练、物理模型、原基线和损失计算保持不变。临时编译目录在结束后自动清理。报告无需调用网络或读取实际设备。

- [project.hpp](project.hpp) 是新增的防御策略部署接口。输入为 Cert-FSP 选出的防御历史表，运行时仅使用该表、合法动作和离散观测。
- [care.cpp](care.cpp) 读取已保存的首个可决策时刻的动作用票数，复用同一组模型。首次决策的动作表与第二次决策规则足以重放投影版。额外版本不引入新的训练回合。
- [compare.py](compare.py) 读回原始数据、交叉校验并生成统计表。[charts.py](charts.py) 输出 PNG 和矢量 PDF。
- [numeric](numeric/README.md) 是单独的冻结收益表分析。分层抽样相对原方法需要额外信息，不能替代原有训练。

## 复核现有输出

在本目录运行。建议 Windows、Python 3.12、NumPy、SciPy、pandas、Matplotlib 与 Microsoft YaHei。不要使用 Python 的 -O 参数。脚本依赖断言做完整性检查。

```powershell
python -X utf8 check.py --tests
```

这条命令编译两个防御策略单元测试、复算统计、重绘图表并复核冻结数值模型。只有复核统计的需要时可省略 --tests，直接使用 Python。检查覆盖初次实验的 14 × 20 行、补充实验的 4 × 20 行、最终复验的 17 × 20 行、每行的七项共同场景记录、相同种子的基线回放、分组样本数及源文件 SHA-256。再次生成结果前，应保存要比较的旧文件。在别的计算环境，浮点舍入与随机生成库的版本可能改变末位数值。

## 从头执行

在保留上级 src 和原始 results 的独立副本中开始。新副本只复制本层代码和 numeric 的脚本，不复制本层 results、tables、final、figures 等输出。已有 ok.json 的运行会拒绝覆盖。原始用户文件必须与 results/confirm/plan.json 的散列一致。已测试 MinGW-w64 g++ 14 系列，使用 -pipe 两步编译，不需要 GPU。可直接运行 `python -X utf8 check.py --rerun` 一次重建缺失的整组实验，或分步执行下面的命令。

```powershell
python -X utf8 run.py --threads 13
python -X utf8 run.py --threads 2 --name replay --start 1000 --seeds 1 --family 400
python -X utf8 care.py
python -X utf8 final_run.py
g++ -std=c++17 -O3 -march=native -ffp-contract=off -fopenmp -pipe -c frontier.cpp -o frontier.o
g++ -fopenmp -pipe frontier.o -o frontier.exe
.\frontier.exe
python -X utf8 frontier.py
python -X utf8 compare.py
python -X utf8 calibration.py
python -X utf8 compare.py
python -X utf8 validation.py
python -X utf8 charts.py
python -X utf8 final_charts.py
Push-Location numeric
python -B -X utf8 numeric_fsp.py
python -B -X utf8 rational.py
python -B -X utf8 sampled.py
python -B -X utf8 run_latin.py
python -B -X utf8 verify.py
Pop-Location
python -X utf8 brief.py
```

前期选择用 explore.cpp、study.cpp 和种子 3190、3191，编译方式同 frontier.cpp，分别输出 prior.csv、probe.csv 和 root.csv。先导的评估预算较少，仅用于发现候选，不进入正式均值与检验。枚举开发集用 3275、3276。先导种子、枚举种子、1000 号回放、4100 至 4119 的第一批种子及 5600 至 5619 的独立复验种子互不重叠。首轮的投影版与最终复验的均衡版均在对应测试前确定。补充组根据枚举结果设计，属于探索性比较。首轮结果用于设计均衡版，不能再当作它的独立测试。

## 最终复验

[final_run.py](final_run.py) 按与首轮相同的程序和预算重新训练五种学习方法，新增八种部署或规则对照。各方法都使用原评估器中的十个候选，每种子共享外部随机场，使用单独的训练和评估随机流。每个种子完整重复 800 万训练回合的单位是原学习方法，防御部署变体共享其 Cert-FSP 历史表。原始记录在 [results/replication](results/replication)，最终汇总在 [final](final)。[validation.py](validation.py) 按 6 个 FSP 部署变体、16 个其他对照、11 个原口径和 6 个共同场景指标，共 1,632 项作一次 Holm 校正。[final/balance_vs_original.csv](final/balance_vs_original.csv) 是其中事先指定的均衡版与原 Cert-FSP 的配对比较。固定概率规则与纯规则是归因对照。所有新增版本均另算评估区间。

[balance.hpp](balance.hpp) 只面向四期、两条链路、三档编码的用户配置。在首个有可行动作的时刻，将同一主链路观测类别下的防御短窗计数按历史访问频数合并，保留超出均匀概率的支持度，按下游列车数加权选取短窗。均衡版在主链路只有摘要异常且另一链路正常时，使用 0.8 × 0.59 + 0.2 × p 的受理前核验概率，p 是该类历史中学习得到的对应短窗频率。0.59 来自独立枚举开发集上的折中，0.8 是人为设定的收缩权重。固定概率对照改用 0.595，不读取投票。混合版在所有主链路摘要异常时直接采用 p。低误切换版仅允许超龄状态触发首次核验。低延误版还会在主链路正常且次链路有异常时优先检查次链路。去重版保留学习选择。以上五个变体均在末个可决策时刻排除重复超龄和冷却中的无效核验。投影版及纯规则对照沿用首轮的末次动作定义，保留它们以区分投影与去重的作用。所有设定在新种子运行前冻结。

## 预算与指标

|组别|实际设计|证据|
|---|---|---|
|主训练|原 5 种学习算法 × 20 种子 × 800 万回合，共 8 亿。部署变体共享原 FSP 防御表|results/confirm/plan.json、progress.log、raw.csv|
|主评估|14 × 20 份部署，每份上侧 60 万，10 个候选各 3 万，另有空闲 3 万。每种子共享 15 万基准|results/confirm/raw.csv、reference.csv、common.csv|
|补充评估|4 × 20 份部署，上侧 60 万，7 个候选各 3 万及空闲 3 万。沿用相同随机键|results/care/raw.csv、common.csv|
|最终独立训练|5 个原学习方法 × 20 新种子 × 800 万回合，共 8 亿|results/replication/plan.json、progress.log|
|最终独立评估|17 × 20 份部署，每份上侧 60 万、10 个候选各 3 万、空闲 3 万。每种子另计基准 15 万|results/replication/raw.csv、common.csv、reference.csv|
|原版回放|种子 1000，原版相同 800 万回合预算和 400 项校正设置。单列，不进入主表|tables/replay_error.csv|
|取舍分析|2 批 × 7 项 × 3 万 × 17 条可行动作路径，共 714 万次模拟，另有 42 万条空闲基准|frontier_raw.csv、frontier.csv|
|冻结数值模型|两个独立抽样组各 100 种子 × 200 万次，沿用相同抽样的方案不重复记账|numeric/output/verified.json|

主表的 W_est 是同一防御策略在评估器内多个样本均值中的最大值，W_lo 与 W_hi 分别为原评估器计算的下界与上界。每种子先求最大、再跨种子平均。点估计受有限样本取最大操作影响，不能把第一名直接解释成显著优于其他方法。只有某种子下本方法上界严格低于对照下界时才记该种子区间分离。主评估沿用原有三个附加候选，补充组只用内置七个候选。补充组的 W_est 仅在该组内比较。投影版在两组的上界和共同场景结果必须吻合。

原评估器中的制动、停车、误切换、冷却重叠和未完成数取自各自损失最大的候选。共同场景表只取编号 0 到 5 的六个固定测试程序，按场景等权、按训练种子配对。它们使用相同外生噪声，策略变化仍可能改变环境反馈。编号 6 是空闲环境，单独列示。false_sw 为每回合受理时判定的误切换次数，brake 和 stop 为回合概率。概率均以 0 至 1 存储。第 2、3 列车的时间差之和必须等于总损失，一次制动不能代表已经停车。

对照的差量按目标值减基线值定义。以种子为配对单位进行 20,000 次 bootstrap，95% 百分位区间为单项区间。双侧符号检验删除并列，主投影版与补充组分别对各自全部预列检验做 Holm 校正。主表与补充组共享投影策略及场景，不能把它们当作两个独立的 20 种子重复。

## 证书与取舍曲线

仅原 Cert_FSP 报告训练证书。新策略的独立适用区间由相同评估器重新计算。external_bounds.csv 另列按原 ORLC 假设推导的外部差距上界。在训练防御侧全部上界有效的事件上，原训练保存的最小归一化防御最优响应上界 h 给出博弈总成本下界 159 − 42h。在独立评估上界有效的事件上，候选防御的总成本上界是 W_hi 加同一基准下界。二者作差，基准项抵消。该外部上界对所有方法使用同一逐种子参照，依赖原训练和评估中的支撑、置信分配及随机性假设。它不是算法原生 B_out，也不承诺 20 个训练种子上的联合覆盖。

四期主设置中只有两个可决策时刻。前一次空闲或短窗后可选 5 项，前一次长窗后仅可空闲，共 3 × 5 + 2 × 1 = 17 条路径。对每个可见历史，线性规划要求各动作的实现概率之和等于前序动作的实现概率，第一层和为 1。不同场景共享相同历史的变量。线性目标用每条路径的观测总成本加权，约束为平均误切换不超过指定上限。分别在两批样本上求解，再交叉复算。未见末层历史回退空闲。该界限只适用于这两批经验数据、指定信息集及六个内置共同场景，不能外推到自适应总体或实际系统。

## 与原说明的差异

原 REPRODUCE.md 的若干命令行参数与程序解析不一致。本次按 run_all.py 和 run_tierB.cpp 的实际默认值运行，主评估上侧为 60 万。原 E4 每配置 6 种子、E6 每配置 4 种子，均为 400 万训练回合，原主表为 10 种子、800 万。原 A4 的末轮与对应主选轮在全部 10 个种子上不同。原文件未改，核对表已清空没有匹配策略的 A4 证书字段。E4–E6 此次只审计存档，不把原结论移植到新增四期策略。
