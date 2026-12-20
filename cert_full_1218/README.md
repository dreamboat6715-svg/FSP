# CBTC Cert-FSP 二人自适应博弈仿真验证套件

本目录为论文《基于带性能证明虚拟自博弈的 CBTC 车地通信异常检测与资源调度》（Section III–V）重构后的**真二人自适应博弈（Two-Player Partially Observable Stochastic Game）**仿真验证代码、实验结果与图表。

相比旧版（使用 8 个静态预设攻击画像与不对称 50×8 规则库），本次重构完全回到了论文 Section III 的真二人自适应博弈模型，并重新设计了**同一历史策略空间、公平对比**的 9 算法基准套件（`B0–B7` + `Cert-FSP`）。

---

## 一、目录结构

```text
cert_full_1218/
├── src/
│   ├── rng.hpp              # SplitMix64 确定性随机场、FastRNG 与精确分类采样
│   ├── sim.hpp              # 论文 Section III 真二人随机博弈仿真器（Table II/III, Eqs. 1–12）
│   ├── encoding.hpp         # Eq. (11) 有限历史编码、结构化支持度上界 d_sw 与 Prefix-Trie 策略表示
│   ├── heuristics.hpp       # B0–B3 启发式基线（含完整观测 VoI 规则）及 6 类可行自适应脚本攻击
│   ├── orlc.hpp             # 稀疏历史树局部半径 ORLC 求解器（防御方/攻击方共用）与消融开关
│   ├── fsp_cert.hpp         # 论文 Algorithm 1（Cert-FSP）及 A3–A6 消融变体
│   ├── baselines_game.hpp   # 同策略空间博弈基线：B4 Nominal-BR, B5 Mix-BR, B6 FSP-Q, B7 OS-MCCFR
│   ├── evaluator.hpp        # 统一自适应最坏情况评估器 [W_lo, W_est, W_hi]（ORLC 上界 + 独立 CRN 下界）
│   ├── test_invariants.cpp  # 物理不变量与单测（干净基线、I1/I2/I4、Eq. 6–7 约束、d_sw 边界）
│   ├── tierA_sim.cpp        # Tier A 真二人扩展式博弈分层校准 + 400 次并行训练验证
│   └── run_tierB.cpp        # Tier B OpenMP 并行主控（E3 主对比 / E4 机制归因 / E5 消融 / E6 可扩展性）
├── tierA/
│   └── solve_and_verify.py  # HiGHS 原-对偶序列型线性规划精确求解（对偶间隙 1.11e-16）与 Tier A 验证调度
├── run_all.py               # 一键编译（g++ -pipe -c）、单测、Tier A、Tier B、统计分析与出图
├── analyze.py               # 成对 Bootstrap（20,000 次）+ 精确符号检验 + Holm 多重校正与指标汇总
├── plot_figures.py          # 生成 Fig. 1 – Fig. 5 论文级图表
├── results/                 # 原始 CSV、聚合统计表与判定摘要 JSON
├── figures/                 # 5 张最终输出图表（PNG, 180 DPI）
├── README.md                # 本说明文档
└── REPRODUCE.md             # 完整复现命令与参数说明
```

---

## 二、核心重构与对比算法设计

### 1. 真二人自适应攻击模型修复
- **替换 8 个静态画像**：攻击方在每周期 $n$ 观测上周期备份通道旁路比 $\beta_n$、剩余预算 $B_n^A$ 与前序状态，动态选择 `Idle` 或 `(Link j, {Suppress, Delay, Replay, Decoy})`，完整建模预算/切换费、链路冷却（M2）、长窗占槽锁死（M3）与 Gilbert-Elliott 良性衰落（Link 2）。
- **紧范围归一化与支持度界**：利用真实回报跨度 $[J_{\text{lo}}, J_{\text{hi}}] = [117, 159]$（跨度 $42$ task-s，而非松弛的 $[0, 180]$），并按动作结构赋予严格可证明的局部支持度上界 $d_{sw}^D \in \{1, L^M, 3L^M\}$、$d_{sw}^A \in \{1, \text{beta\_bins}\}$（同时对 $d_{sw}=1$ 确定性非终态步令半径为 0），配合攻防对称的攻击后结算段裁剪，将 `Cert-FSP` 的证明界收紧 3.8 倍以上。

### 2. 重新选择的公平对比基线（9 方法）
所有学习类算法（`B4–B7` 及 `Cert-FSP`）运行于**完全相同的 Eq. (11) 有限历史策略空间**、相同预算与统一自适应评估器下：

| 类别 | 方法 | 说明 |
|---|---|---|
| 工程下界 | `B0_NoInspect` | 永不检测，始终 `Idle`（给出纯攻击损失上限与干净基线基准） |
| 随机对照 | `B1_Random` | 在可行动作集上均匀随机采样 |
| 经典启发式 | `B2_AgeGreedy` | 冷却感知的报文年龄/异常贪心短窗（`S`）规则，优先响应最高下游影响链路 |
| 领域规则 | `B3_VoIRule` | 使用完整连续观测的 VoI 规则：陈旧报文选 `S`，新鲜摘要异常选 `L`（抗误报但易被诱饵触发占槽锁死） |
| 单威胁优化 | `B4_NominalBR` | 针对标称持续抑制攻击（Script 0）的 ORLC 最优响应（验证固定威胁防御在自适应威胁下的过拟合失效） |
| 固定混合对抗 | `B5_MixBR` | 针对 6 类脚本攻击均匀混合的 ORLC 最优响应（强非自适应对手池基线） |
| 无证 FSP 基线 | `B6_FSP_Q` | 修复后的经典表格型 FSP-Q（多项式步长 $n^{-0.6}$、中性 $Q_0=0.5$ 初始化、纯净贪心 SL 采样） |
| 强博弈求解器 | `B7_OS_MCCFR` | 交替结果采样 MCCFR（精确无偏惰性平均策略更新），作为强无证明近似纳什参考 |
| **本文方法** | **`Cert_FSP`** | 论文 Algorithm 1：稀疏局部半径 ORLC + 等批参考对手 SL 混合 + 跨轮 min-$\overline v_A$ 部署选择 + 有限样本证明 $B_{\mathrm{out}}$ |

---

## 三、已验证核心实验结果

### 1. Tier A 精确验证（$T=3, B_0^A=4.5$，100 种子 × 200 万回合）
- 精确原-对偶序列型 LP（2,857 防御序列 × 881 攻击序列，75,803 终态单元）：$V_q^* = 38.953592$ task-s，对偶间隙 `1.11e-16`。
- 汇总见 [`results/summary_tierA.csv`](results/summary_tierA.csv)：

| 方法 | $\delta$ | 精确间隙 Mean ± Std | 防御遗憾 $W_q - V_q^*$ | 证明上界 $B_{\mathrm{out}}$ | $B_{\mathrm{out}}/\text{Gap}$ | 违约数（100 种子） | 95% Clopper-Pearson 上界 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cert_FSP` | 0.05 | `3.547 ± 0.410` | `1.069` | `13.234` | `3.77×` | **0 / 100** | `2.95% < 5%` |
| `Cert_FSP` | 0.20 | `3.217 ± 0.322` | `1.022` | `12.654` | `3.96×` | **0 / 100** | `2.95% < 20%` |
| `B6_FSP_Q` (修复) | — | `0.775 ± 0.046` | `0.100` | 无 | — | — | — |
| `B7_OS_MCCFR` | — | `0.016 ± 0.010` | `0.007` | 无 | — | — | — |

### 2. Tier B E3 主对比（$T=4, \Delta=15\text{s}, t_{\text{end}}=45\text{s}, B_0^A=4.0$，10 种子 × 800 万回合）
- 汇总见 [`results/summary_E3_main.csv`](results/summary_E3_main.csv) 与 [`results/summary_E3_separation.csv`](results/summary_E3_separation.csv)：

| 方法 | 自适应最坏损失区间 $[W_{\mathrm{lo}}, W_{\mathrm{est}}, W_{\mathrm{hi}}]$ | 证明 $B_{\mathrm{out}}$ ($B_{\mathrm{out}}/J_{\max}$) | 标称攻击 | 诱饵→占槽锁死 | 误切换率 `false_sw` | 干净空闲开销 | 对 `Cert_FSP` 认证分离 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_NoInspect` | `[40.414, 41.601, 41.850]` | 无 | 41.601 | 41.601 | `0.000` | `0.000` | **10/10** (+3.49) |
| `B1_Random` | `[39.446, 40.633, 41.850]` | 无 | 40.176 | 35.215 | `0.218` | `-0.002` | **10/10** (+2.52) |
| `B2_AgeGreedy` | `[33.190, 34.377, 35.516]` | 无 | 30.434 | 12.417 | `0.016` | `-0.009` | 0/10 |
| `B3_VoIRule` | `[40.133, 41.320, 41.850]` | 无 | 30.683 | **40.745** | `0.664` | `-0.007` | **10/10** (+3.21) |
| `B4_NominalBR` | `[38.490, 39.677, 40.528]` | 无 | **30.145** | 35.196 | `0.365` | `-0.000` | **10/10** (+1.57) |
| `B5_MixBR` | `[33.122, 34.309, 35.329]` | 无 | 30.193 | 11.223 | `0.281` | `-0.009` | 0/10 |
| `B6_FSP_Q` | `[33.457, 34.644, 35.800]` | 无 | 31.041 | 14.814 | `0.067` | `-0.006` | 0/10 |
| `B7_OS_MCCFR` | `[32.666, 33.853, 35.144]` | 无 | 30.184 | 14.929 | `0.002` | `-0.000` | 0/10 |
| **`Cert_FSP` (Ours)** | **`[34.588, 35.775, 36.921]`** | **`11.002` (`6.11%`)** | `33.002` | `23.034` | **`0.014`** | **`-0.005`** | **唯一带有限样本证明** |

> **关键发现（诚实权衡）**：`Cert_FSP` 是唯一同时满足以下三点的策略：(1) 给出紧致有限样本策略证明 $B_{\mathrm{out}} = 11.00$（仅占 $J_{\max}$ 的 `6.11%`，远低于 `20%` 门限）；(2) 在所有 10 个种子上对 `B0`、`B1`、`B3_VoIRule` 与 `B4_NominalBR` 均实现严格认证区间分离（$W_{\mathrm{hi}}(\text{Cert-FSP}) < W_{\mathrm{lo}}(\text{Baseline})$）；(3) 保持极低误切换率（`0.014`，较 `B3` 低 48 倍、较 `B4` 低 26 倍、较 `B5` 低 20 倍、较 `B6` 低 5 倍）。作为提供高概率理论保证的代价，其最坏损失点估计比无证明的 `B6_FSP_Q` / `B7_OS_MCCFR` 高约 `1.1–1.9` task-s（在 $0.05 J_{\max}$ 容差内），与论文 Section V-F 的理论分析一致。

### 3. 机制归因（E4）、算法消融（E5）与可扩展性边界（E6）
- **E4 机制归因**（[`results/summary_E4_mechanisms.csv`](results/summary_E4_mechanisms.csv)）：`Cert_FSP` 相对 `B3_VoIRule` 的优势在完整模型为 `+5.545` task-s，关闭宽裕度紧耦合（`WideHeadway`）后反转为 `-2.349`，移除槽锁（`NoLock`）后降至 `+3.932`，移除冷却（`NoCool`）后降至 `+4.674`，直接验证了 M2/M3 耦合是博弈优势的核心来源。
- **E5 算法消融**（[`results/summary_E5_ablations.csv`](results/summary_E5_ablations.csv)）：使用松弛范围 `A0_Jmax180` 使 $B_{\mathrm{out}}$ 膨胀 3.8 倍（`41.89`）且误切换激增 13 倍（`0.186`）；`A1_GlobalORLC` 与 `A2_DefaultSup` 均使证明饱和至 `42.0` 且 $W_{\mathrm{est}}$ 退化至 `40.4–41.0`；`A3_ReuseSL` 误切换激增 12 倍（`0.167`）；`A5_NoCap` 卡死在 `5.9` 轮；`A6_FixedEta` 使 $B_{\mathrm{out}}$ 劣化至 `14.01` 且误切换增加 11 倍。
- **E6 可扩展性**（[`results/summary_E6_scalability.csv`](results/summary_E6_scalability.csv)）：防御方活跃历史树规模从 `T4_L2_Coarse`（`133`）→ `T3_L3`（`304`）→ `T4_L3_Main`（`492`）→ `T4_L5_Fine`（`1308`）→ `T5_L3`（`1853`）→ `T6_L3`（`5578`），$B_{\mathrm{out}}/J_{\max}$ 对应从 `0.044` 平滑增长至 `0.227`，完整验证论文 Section V-F 的历史空间指数增长边界。

---

## 四、生成图表索引

1. [`figures/fig1_tierA_convergence.png`](figures/fig1_tierA_convergence.png) — Tier A 精确间隙、证明上界 $B_{\mathrm{out}}$ 与防御方遗憾收敛曲线
2. [`figures/fig2_tierB_main_comparison.png`](figures/fig2_tierB_main_comparison.png) — Tier B E3 9 算法自适应最坏损失区间与多威胁脆弱性剖面
3. [`figures/fig3_diagnostics_ablation_mechanisms.png`](figures/fig3_diagnostics_ablation_mechanisms.png) — Tier B 证明轨迹、E5 算法消融与 E4 机制归因三联图
4. [`figures/fig4_policy_heatmap.png`](figures/fig4_policy_heatmap.png) — `Cert_FSP` 学到的混合检测策略热图（正常服务阶段对 M2/M3 的概率对冲）
5. [`figures/fig5_scalability_frontier.png`](figures/fig5_scalability_frontier.png) — E6 历史树规模增长与证明紧致性前沿
