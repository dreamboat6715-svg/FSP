# CBTC 核验调度 · FSP 公平对照与消融

本目录为独立的合成仿真实验。原实验保留在相邻目录。参考结果、审计输入、复现实验需要的代码和版本清单都在本目录内。运行环境为 64 位 Windows、Python 3.12.6，数值计算库的版本列在 [requirements20.txt](requirements20.txt)。

## 读取结果

- [实验复核](results/fair/summary/实验复核.md) 说明总体结论、证据边界和失败项。
- [原始对照](results/fair/summary/comparison.png)、[等预算调优对照](results/fair/summary/tuned_primary.png)、[原始消融](results/fair/summary/ablation.png)、[部署消融](results/fair/summary/ablation_deployment.png) 各含运营损失、误报率和事件发现率三幅柱状图。误差线为种子均值的 95% 重采样区间。
- [汇总及排名](results/fair/summary/primary.csv)、[逐种子结果](results/fair/summary/seeds.csv)、[配对检验](results/fair/summary/paired.csv)、[逐场景统计](results/fair/summary/scenarios.csv) 均使用小数表示比例，图中换算为百分比。
- [实验协议](docs/协议.md) 说明训练、校准、统计和计算预算。[对照方法设计](docs/FSP对照方法设计与文献依据.md) 是此前的论证记录，其中指向上轮存档的历史链接只供溯源，复现不依赖旧项目。
- 正式实验只使用下述统一入口。目录中保留的早期脚本供旧单元测试和函数复用。无需启动旧版训练或下载其他模型。

## 运行

在本目录打开 PowerShell。首次安装依赖需要能访问 Python 包源。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements20.txt
.\.venv\Scripts\python.exe reproduce_fair.py --tests
.\.venv\Scripts\python.exe reproduce_fair.py --verify
```

`--verify` 校验全部训练表、开发选择、评估预算及文件哈希，逐条从事件日志重新计算主指标，然后生成表格和图。已有完整审计时可用 `--tables` 单独重建图表。两条命令均不训练。

完整重跑使用新的相邻目录，目标必须尚不存在。所有方法按完整预算执行，进程数只影响并行度。建议预留数小时和数 GB 磁盘空间。

```powershell
.\.venv\Scripts\python.exe reproduce_fair.py --fresh ..\FSP-new-run --workers 8
```

中断后，用相同环境运行新目录的入口。已有工作将通过校验后续跑。

```powershell
.\.venv\Scripts\python.exe ..\FSP-new-run\reproduce_fair.py --resume --workers 8
```

所有路径均相对于脚本所在目录。保持源码和封存的 JSON、NPZ 字节不变。不同硬件或数值库有可能产生细小浮点差别，核对时优先检查逐种子指标、预算、统计口径及策略概率。文件中的运行耗时会随机器变化。

## 目录

- `cbtc_fsp` 存放仿真器、各算法、部署变换和指标实现。
- `scripts` 存放训练、开发、评估、复核和绘图脚本。核心入口使用 `*_fair.py`、`calibrate20.py` 和 `supplement20.py`。
- `results/run20/calibration.json` 存放原工程规则标定及公共参考损失。
- `results/fair/fits` 存放每个种子的原始模型及训练记录。带有双边策略的方法在同一个 NPZ 中保存双方的表。
- `results/fair/dev` 与 `refined` 保存两轮开发数据和选择清单。测试阶段只读取已锁定的选项。
- `results/fair/frozen` 存放实际用于计分的表，固定规则保留原始实现。每组内三项指标均从同一个 NPZ 事件日志计算。
- `results/fair/records` 按 E2、E4 和种子保存逐回合日志及汇总。 `responses` 保留每项独立评估的响应表。
- `results/fair/supplement` 存放 Tier A、Tier B 补充消融。 `audit.json` 记录总预算及复核清单。
