# 20 种子公平对比和消融

在仓库根目录运行 `py -3.12 run_fair20.py verify` 复核存档，运行 `py -3.12 run_fair20.py full` 从零重训。详见[启动方式](README.md)与[独立实验说明](FSP-fair20/README.md)。以下为原有 E1–E5 实验的复现指南。

---

# 复现说明（REPRODUCE.md）

本文档说明如何从零复现本仓库中的所有仿真数据、统计表（表 1–2）与论文图表（图 1–4）。

---

## 一、运行环境

原实验在以下环境下完成并验证通过：

- **操作系统**：Ubuntu 24.04 LTS（Linux x86_64，4 核 CPU，15 GiB RAM）
- **Python**：3.12.16（兼容 Python >= 3.10）
- **核心依赖版本**：
  - `numpy==2.5.5`（兼容 `>=1.26`）
  - `scipy==1.18.1`（内置 HiGHS 精确 LP 求解器，兼容 `>=1.12`）
  - `numba==0.68.1`（JIT 编译加速仿真与 ORLC/FSP，兼容 `>=0.59`）
  - `matplotlib==3.11.2`（图表生成，兼容 `>=3.8`）
  - `pytest==9.2.0`（自动化单元测试，兼容 `>=8.0`）

安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **提示**：首次运行包含 Numba `@njit(cache=True)` 的脚本时会触发约 5–10 秒的本地机器码编译，编译缓存落盘后后续运行可全速执行（4 核约 110,000–230,000 回合/秒）。

---

## 二、快速校验（约 1 分钟）

### 2.1 运行自动化测试套件（8 项测试）

```bash
PYTHONPATH=. pytest -v tests/test_suite.py
```

验证内容包括：
1. 物理不变量与 N1–N5 非退化标定断言（基准 $J^0=177.0$、右截尾率 $<10\%$、级联比 $\ge 1.8$、支撑界 $d_{sw}$ 运行时无违反）；
2. 纯 Python 仿真器（`simulator.py`）与 Numba 内核（`fast_sim.py`）40 回合随机动作**逐比特一致**（误差 $<10^{-12}$）；
3. Weissman 局部 $L_1$ 半径数值精度；
4. Tier A 精确序列形式 LP（HiGHS 强对偶间隙 $<10^{-9}$）；
5. Tier A 覆盖率与 $B_{\rm out}$ 单调性/包络性；
6. 全部基线接口与统一评估流程；
7. 配对 Bootstrap 95% CI 与 Holm-Bonferroni 多重比较校正。

### 2.2 从归档 JSON 复现全部图表与 Markdown 数表（约 5 秒）

```bash
PYTHONPATH=. python3 scripts/generate_paper_figures.py \
    --data-dir results/paper \
    --fig-dir results/paper/figures
```

输出文件：
- `results/paper/paper_tables.md`（表 1 与表 2）
- `results/paper/figures/fig1_e1_convergence_coverage.png`
- `results/paper/figures/fig2_e2_certified_intervals.png`
- `results/paper/figures/fig3_e2_policy_heatmap.png`
- `results/paper/figures/fig4_e5_scalability_boundary.png`

---

## 三、从零全量重跑 E1–E5 仿真实验

主入口为 `scripts/run_paper_suite.py`，支持通过 `--only` 选择子集、通过 `--workers` 指定并行 CPU 核数，并通过 `--out-dir` 指定输出目录（建议重跑时输出至独立目录如 `results/repro` 以保留归档数据作对照）。

### 步骤 1：预标定核验（N1–N5、RPS 矩阵与 $d_{sw}$ 断言，约 5 秒）

```bash
PYTHONPATH=. python3 -u scripts/run_paper_suite.py \
    --out-dir results/repro --only cal
```

产出：`results/repro/pre_calibration.json`。

### 步骤 2：E1（Tier A 精确博弈：100 种子双 $\delta$ 覆盖率 + 4 种子收敛与低估，4 核约 5–6 分钟）

```bash
PYTHONPATH=. python3 -u scripts/run_paper_suite.py \
    --out-dir results/repro --only E1 --workers 4 \
    --e1-seeds 100 --e1-cov-budget 25000 \
    --e1-conv-budget 120000 --e1-conv-seeds 4
```

产出：`results/repro/e1_tier_a.json`。

### 步骤 3：E2（Tier B 主对比实验：6 独立种子 × 140 万训练/认证预算，支持逐种子断点续跑）

E2 会将 5 个确定性/启发式基线的高预算 ORLC 认证缓存在 `<out-dir>/e2_cache/heuristics_cert.pkl`，并将每个种子结果实时写入 `<out-dir>/e2_cache/seed_{s}.json`，最后自动汇总生成 `e2_tier_b_main.json`（含配对 Bootstrap、Holm 校正、认证分离率与图 3 热力图数据）。

可一次性运行全部 6 种子（4 核约 24 分钟），或按每批 2 种子分批运行（每批约 7–9 分钟）：

```bash
# 分批运行（推荐，支持断点续跑）
PYTHONPATH=. python3 -u scripts/run_paper_suite.py \
    --out-dir results/repro --only E2 --workers 4 \
    --e2-seed-list 0,1 --e2-train-budget 1400000 --e2-eval-orlc 1400000 --e2-eval-crn 10000

PYTHONPATH=. python3 -u scripts/run_paper_suite.py \
    --out-dir results/repro --only E2 --workers 4 \
    --e2-seed-list 2,3 --e2-train-budget 1400000 --e2-eval-orlc 1400000 --e2-eval-crn 10000

PYTHONPATH=. python3 -u scripts/run_paper_suite.py \
    --out-dir results/repro --only E2 --workers 4 \
    --e2-seed-list 4,5 --e2-train-budget 1400000 --e2-eval-orlc 1400000 --e2-eval-crn 10000
```

产出：`results/repro/e2_tier_b_main.json`。

### 步骤 4：E3（单因素机制归因消融与公开固定 S1 负对照，4 核约 8 分钟）

```bash
PYTHONPATH=. python3 -u scripts/run_paper_suite.py \
    --out-dir results/repro --only E3 --workers 4 \
    --e3-seeds 3 --e3-train-budget 500000 --e3-eval-orlc 300000
```

产出：`results/repro/e3_mechanisms.json`。

### 步骤 5：E4（算法 1 核心组件消融 A1–A4 与区间尺度对照，4 核约 6 分钟）

```bash
PYTHONPATH=. python3 -u scripts/run_paper_suite.py \
    --out-dir results/repro --only E4 --workers 4 \
    --e4-seeds 3 --e4-train-budget 900000 --e4-eval-orlc 600000
```

产出：`results/repro/e4_ablations.json`。

如需同步复现表 2B 中的**同策略单边证书宽度对比（Tier B 120 万 ORLC）**与 **Tier A 双侧消融（10 万回合）**，可执行：

```bash
PYTHONPATH=. python3 -u scripts/run_e4_cert_supplement.py --out-dir results/repro
```

### 步骤 6：E5（第 V-F 节规模与编码粒度边界扫描 + 第 III-F 节模型外压力测试，4 核约 7 分钟）

```bash
PYTHONPATH=. python3 -u scripts/run_paper_suite.py \
    --out-dir results/repro --only E5 --workers 4 \
    --e5-train-budget 500000 --e5-eval-orlc 400000
```

产出：`results/repro/e5_scalability_stress.json`。

### 步骤 7：重建全部图表与数表

```bash
PYTHONPATH=. python3 scripts/generate_paper_figures.py \
    --data-dir results/repro \
    --fig-dir results/repro/figures
```

---

## 四、随机种子与可重复性说明

- **环境外生随机场**：通过 `cbtc_fsp/rng.py` 中的 `SplitMix64` 键控随机流严格绑定 `(episode_seed, mechanism, object_id, sequence_id)`，保证所有对比方法在统一评估协议中面对完全相同的无线信道丢包与检测器随机实现（配对 CRN 降方差）。
- **固定训练与评估种子**：E1–E5 的全部训练、验证调参、基准 $J^0$ 与对抗评估种子均在 `cbtc_fsp/paper_experiments.py` 中确定性硬编码，同一硬件与依赖版本下可精确复现全部 JSON 数值；跨不同 CPU 架构或 NumPy/Numba 大版本时，由于浮点舍入顺序差异，数值可能存在微小统计波动，但各项统计结论与认证分离关系保持稳定。
