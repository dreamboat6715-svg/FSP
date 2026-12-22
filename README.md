# CBTC 核验调度实验 · FSP 公平对比与消融

最新的 20 种子实验已完整收录在 [FSP-fair20](FSP-fair20/) 中，含代码、依赖清单、模型、校准配置、逐回合日志、统计检验和图表。使用 **Code → Download ZIP** 下载整个仓库后解压，或直接克隆仓库。普通 Git 即可获取全部实验数据，运行无需 Git LFS 或旧工程。

**Windows 快速开始**　安装 64 位 Python 3.12 并包含 Python Launcher。在解压后的仓库根目录双击 `Reproduce-Fair20.cmd`，即可核对全部存档并重建统计表和图片。第一次运行需要联网安装依赖。双击 `Full-Fair20.cmd` 会从零运行全部 20 个种子，耗时较长。两种模式都使用独立虚拟环境。

| 在仓库根目录运行 | 用途 |
|---|---|
| `py -3.12 run_fair20.py verify` | 复算 1,440 份评测记录，校验训练预算和归档哈希，生成结果表和图 |
| `py -3.12 run_fair20.py sample` | 在空目录训练 E2 和 E4 首个种子的原始 FSP，复用封存的开发参数及公共对手，独立评估原始和调优策略，对照正式记录 |
| `py -3.12 run_fair20.py full --workers 8` | 新建 `fair20_runs/日期-时间/`，重训所有对比方法和消融变体，运行两轮开发、补充实验、终测、复核与绘图 |
| `py -3.12 run_fair20.py tests` | 运行 62 项测试 |
| `py -3.12 run_fair20.py tables` | 从已审核记录直接重建统计结果和图 |

Linux 和 macOS 可将 `py -3.12` 换成 `python3.12`。发布验收平台为 Windows。全量重跑建议预留数小时和数 GB 空间。机器内存较小时可降低 `--workers`，不会改变实验预算。如需恢复中断的全量运行，在根目录执行以下命令，将 `RUN_NAME` 换成已创建的运行目录名。

```powershell
.\FSP-fair20\.venv\Scripts\python.exe .\fair20_runs\RUN_NAME\reproduce_fair.py --resume --workers 8
```

**结果入口**　[实验复核](FSP-fair20/results/fair/summary/实验复核.md) · [完整数据与检验](FSP-fair20/results/fair/summary/数据表.md) · [对比图](FSP-fair20/results/fair/summary/tuned.png) · [消融图](FSP-fair20/results/fair/summary/ablation_deployment.png) · [实验协议](FSP-fair20/docs/协议.md) · [手动复现说明](FSP-fair20/README.md)

原有 E1–E5 平台和对应复现方式保留在下方。两套实验的脚本、输入、结果各自独立。

---

# CBTC 云端核验调度策略证书虚拟自博弈（Certified FSP）对比仿真平台

本仓库提供 **CBTC 移动闭塞三车级联核验调度** 场景下 **策略证书虚拟自博弈（Certified FSP，算法 1）** 的完整开源代码、**E1–E5 全套仿真实验原始结果与高清论文图表**，以及端到端可复现指南。

- **完整实验报告**：[docs/fsp_simulation_experiment_report.md](docs/fsp_simulation_experiment_report.md)
- **对比实验设计方案**：[docs/fsp_comparison_experiment_design.md](docs/fsp_comparison_experiment_design.md)
- **分步复现说明**：[REPRODUCE.md](REPRODUCE.md)
- **原始结果与数表**：[results/paper/paper_tables.md](results/paper/paper_tables.md) | [results/paper/](results/paper/)

---

## 一、核心模块与特性

1. **事件驱动 CBTC 三车级联仿真器（Tier B）**
   - 纯 Python 完整观测版（[cbtc_fsp/simulator.py](cbtc_fsp/simulator.py)）与 Numba `@njit` 加速版（[cbtc_fsp/fast_sim.py](cbtc_fsp/fast_sim.py)），经 `pytest` 验证随机轨迹逐比特一致；
   - 严格实现论文式 (1)–(11) 与表 III 七步同刻顺序：首期日志准入裁剪 $\mathcal F_0^D=\{\boldsymbol 0\}$、短/长窗计算与回传时延（$f_S < \Delta < f_L$）、令牌递推、攻击方预算与免费空闲解锁切换约束 $\lambda_n$、可达集移动授权（MA）更新、重放去重、备用链路旁路比 $\beta_n$ 及键控共同随机数（SplitMix64 CRN）。
2. **精确可解抽象随机博弈与序列形式 LP（Tier A）**
   - [cbtc_fsp/tier_a.py](cbtc_fsp/tier_a.py) 将 Tier B 动力学标定并冻结为精确有限随机博弈，采用 HiGHS 精确求解序列形式线性规划（强对偶间隙 $1.11\times 10^{-16}$），并提供毫秒级精确反向归纳最佳响应，用于严格验证定理 1 覆盖率与定理 2 收敛性。
3. **局部支撑界 ORLC 与策略证书 FSP（算法 1）**
   - [cbtc_fsp/orlc.py](cbtc_fsp/orlc.py)（Tier A/通用接口）与 [cbtc_fsp/fast_orlc.py](cbtc_fsp/fast_orlc.py) / [cbtc_fsp/fast_solvers.py](cbtc_fsp/fast_solvers.py)（Tier B 纯 Numba 加速）；
   - 实现局部历史树任意时刻置信半径 $\alpha_{z,N}=\frac{36\delta_{k,r}}{\pi^4 z^2 N^2}$、事先可证紧致结构化支撑界 $d_{sw}$（含运行时断言校验）、固定参考对手 $\xi_{-k}$ 无偏监督平均、轮内回合上限 $n_r=n_0 r$ 及跨轮 $\overline v_A^{\min}$ 安全选表。
4. **全谱对比基线（B0–B6 + B3-Rand）与统一评估协议**
   - **B0 Passive**（不核验）、**B1 AFS**（报告超龄+短窗）、**B2 PLG**（离线贝叶斯攻击后验贪心）、**B3 IUI / B3-Rand**（读取未量化连续报告年龄与制动裕量的影响–紧迫度加权规则及 Softmax 随机化版）、**B4a Nominal-RL**（固定 S1 专训 RL）、**B4b DR-RL**（6 类脚本混合域随机化 RL）、**B5 Vanilla FSP [5]**（无证书表格 FSP）、**B6 OS-MCCFR**（结果采样蒙特卡洛反事实遗憾最小化）；
   - 统一 $[W_{\rm lo}, W_{\rm hi}]$ 认证区间评估（独立攻击侧 ORLC 上界 + Bonferroni $\bar J^0_{\rm low}$ + 多源对抗攻击池 CRN 下界）、自评低估偏差 $\Delta_{\rm under}$、配对 Bootstrap 95% CI 与 Holm-Bonferroni 校正。

---

## 二、目录结构

```text
cbtc_fsp_exp/
├── README.md                                  # 项目总览与核心实验结论
├── REPRODUCE.md                               # 详细分步复现说明（快速重建图表 / 全量重训 E1–E5）
├── requirements.txt                           # Python 依赖清单
├── pyproject.toml                             # 项目与 pytest 配置
├── cbtc_fsp/
│   ├── config.py                              # 场景参数、检测器表、N1–N5 标定与机制/压力开关
│   ├── rng.py                                 # SplitMix64 键控共同随机数场 (CRN)
│   ├── simulator.py                           # 纯 Python 事件驱动 CBTC 仿真器
│   ├── fast_sim.py                            # Numba @njit 逐比特一致高速仿真内核
│   ├── observations.py                        # 粗编码 q_D/q_A、SupportTracker、TabularPolicy
│   ├── tier_a.py                              # Tier A 冻结随机博弈、精确 BR 与 HiGHS 序列形式 LP
│   ├── orlc.py                                # Python 接口局部置信界 ORLC
│   ├── certified_fsp.py                       # Tier A/通用证书化 FSP 与消融开关
│   ├── fast_orlc.py                           # 纯 Numba 前缀树 ORLC、启发式 B0–B3 与 CRN 批评估
│   ├── fast_solvers.py                        # 纯 Numba 算法 1（含 A1–A4）、B4a/B4b、B5、B6
│   ├── baselines.py                           # Tier A/Python 基线实现与 6 类脚本攻击
│   ├── evaluation.py                          # 统一评估协议、配对 Bootstrap 与 Holm 校正
│   ├── heatmap.py                             # 防御混合策略热力图统计与绘图
│   ├── paper_experiments.py                   # 多核并行 E1–E5 完整实验调度器（支持断点缓存）
│   └── experiments.py                         # 基础标定与回归测试辅助入口
├── scripts/
│   ├── run_paper_suite.py                     # E1–E5 主实验统一 CLI（支持 --only 与分批种子）
│   ├── generate_paper_figures.py              # 从 JSON 生成图 1–4 与表 1–2
│   └── verify_invariants.py                   # 物理不变量与支撑界快速校验脚本
├── tests/
│   └── test_suite.py                          # 8 项单元与集成测试（逐比特一致性、LP 强对偶、E1 等）
├── docs/
│   ├── fsp_comparison_experiment_design.md    # 对比实验设计方案（C1–C4、N1–N5、E1–E5）
│   └── fsp_simulation_experiment_report.md    # 完整仿真实验报告
└── results/
    └── paper/                                 # 论文归档原始 JSON、Markdown 表与 200 DPI 图表
        ├── pre_calibration.json               # N1–N5、RPS 收益矩阵与 d_sw 断言结果
        ├── e1_tier_a.json                     # E1: Tier A 100 种子覆盖率 + 4 种子收敛与低估
        ├── e2_tier_b_main.json                # E2: Tier B 6 种子主对比（140万训练 + 140万认证）
        ├── e2_cache/seed_0.json..seed_5.json  # E2 逐种子原始评估快照
        ├── e3_mechanisms.json                 # E3: 7 组机制消融 + 固定 S1 负对照（鲁棒代价）
        ├── e4_ablations.json                  # E4: 算法组件 A1–A4 消融 + 同策略证书宽度对比
        ├── e5_scalability_stress.json         # E5: 时域/粒度边界扫描 + 模型外压力测试
        ├── paper_tables.md                    # 自动生成的表 1 与表 2
        └── figures/
            ├── fig1_e1_convergence_coverage.png
            ├── fig2_e2_certified_intervals.png
            ├── fig3_e2_policy_heatmap.png
            └── fig4_e5_scalability_boundary.png
```

---

## 三、主要实验结果一览

### 1. Tier A 精确博弈（E1）：覆盖率、收敛性与自评低估
- HiGHS 精确纳什均衡值 $V_q^* = 0.90034$（对偶间隙 $1.11\times 10^{-16}$）；
- **定理 1 联合覆盖率**：$\delta_{\rm tr}=0.05$ 与 $0.20$ 下均为 **0/100（0.00%）** 零违反，非平凡证书 $B_{\rm out}/J_{\max}$ 收紧至 `0.1652`；
- **自评低估实证**：B5（Vanilla FSP）与 B6（OS-MCCFR）自评曲线持续低于真实最坏损失 $W_q$，而本文证书上界全程安全包络真值。

![Figure 1](results/paper/figures/fig1_e1_convergence_coverage.png)

### 2. Tier B 主对比（E2，$T=5, M=2, N_{\max}=1.4\times 10^6$，6 独立种子）
- 本文算法 1（$[W_{\rm lo}, W_{\rm hi}]=[24.70\pm 1.18,\ 29.96]$ 任务·秒）对 **B0（31.63）、B2（31.61）、B4b DR-RL（30.99）、B5 Vanilla FSP（30.66）** 实现 **100% 认证分离**（Holm $p<10^{-4}$），对 **B4a（30.20）** 实现 **67% 认证分离**（$p<10^{-4}$），并显著优于 **B1（27.05）** 与 **B6 OS-MCCFR（28.90）**；
- 无证书学习基线存在高达 **$+9.3 \sim +19.8$ 任务·秒** 的自评低估偏差；本文无攻击附加损失仅 **$-0.01$ 任务·秒**，未建表回退率仅 **`2.0%`**，并将最坏攻击下的级联延误传播比由连续状态强规则 B3 的 `2.02` 降至 `0.76`。

![Figure 2](results/paper/figures/fig2_e2_certified_intervals.png)
![Figure 3](results/paper/figures/fig3_e2_policy_heatmap.png)

### 3. 适用边界与模型外压力（E5，第 V-F / III-F 节）
- 清晰标定三段认证区：$T=3,4$ 为**双侧非平凡认证区**（$B_{\rm out}/J_{\max}=0.055\text{–}0.188$，回退率 $0.0\text{–}0.4\%$）；$T=5,6$ 为**攻击侧单边可认证区**；$T=8$ 进入**平凡化失效区**（回退率 $28.3\%$）；
- 在三项模型外压力（精确连续 $\beta_n$、翻倍外生丢包、双链路并发压制）下均保持平稳，持续优于 B1、B4b 与 B5。

![Figure 4](results/paper/figures/fig4_e5_scalability_boundary.png)

---

## 四、快速开始

```bash
# 1. 安装依赖（推荐 Python 3.10–3.12）
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 运行全部 8 项单元测试（验证仿真器逐比特一致、N1–N5、LP 强对偶与 E1 覆盖）
PYTHONPATH=. pytest -v tests/test_suite.py

# 3. 直接从归档原始 JSON 重建全部 4 张论文图与表 1–2（约 5 秒）
PYTHONPATH=. python3 scripts/generate_paper_figures.py \
    --data-dir results/paper --fig-dir results/paper/figures
```

完整从零重跑 **Pre-cal + E1–E5** 的命令、分批并行参数、预期耗时与校验清单请见 **[REPRODUCE.md](REPRODUCE.md)**。
