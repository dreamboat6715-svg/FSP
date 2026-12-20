# 原始实验与固定预算复验

请从仓库根目录启动。所有输入和原始结果都已随仓库提供，无需解压旧版 ZIP。根目录的 reproduce.py 会在 runs 下生成独立工作目录。

## 最新固定预算复验

在 Windows 64 位 Python 3.12 上运行。第一条命令会自动创建 .venv 并安装 requirements.txt 中的依赖。后两条需在 PATH 中提供支持 C++17 和 OpenMP 的 g++。

```powershell
py -3.12 reproduce.py --setup archive
py -3.12 reproduce.py --setup check
py -3.12 reproduce.py --setup full
```

archive 从现有记录重新生成数表和图。check 增加编译、物理单元测试、观测器回放和指定种子的真实训练与评估。full 重新运行四组 Tier B。训练和验收均在新目录进行，已有 ok.json 不会让 full 跳过实验。原始设置和统计口径见 [robust_revision/REPRODUCE.md](robust_revision/REPRODUCE.md)。

## 原始 Tier A 和 Tier B

```powershell
py -3.12 reproduce.py --setup original
```

original 在空结果目录运行 [run_all.py](run_all.py) 的默认预算，编译 [src](src/) 下的三个入口，运行仿真单测、Tier A 数值校准与线性规划、Tier B 原版 E3 至 E6、统计和绘图。原版和最新复验的种子数、指标、样本量不同，结果应分别解读。执行使用 14 线程，可在启动前设置环境变量 OMP_THREAD_LIMIT 限制并行度。此命令不重建两个历史扩展的开发集。

## 历史扩展

```powershell
py -3.12 reproduce.py --setup legacy
```

legacy 在独立副本中运行 defense_revision/check.py --tests 和 single_fsp/rebuild.py --tests，使用归档数据复核历史算法与图表。历史图形建议使用安装有微软雅黑的 Windows。若需重新训练历史版本，分别参阅[防御部署扩展](defense_revision/REPRODUCE.md)和[单策略扩展](single_fsp/REPRODUCE.md)中空目录重跑的说明。不要直接在原始结果目录覆盖输入。
