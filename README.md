# CBTC Cert-FSP 仿真实验与复现

[下载完整工程](https://github.com/dreamboat6715-svg/FSP/archive/refs/heads/main.zip) · [最新实验报告](cert_full_1218/robust_revision/README.md) · [四组结果](cert_full_1218/robust_revision/tables/scales.csv) · [复现与指标定义](cert_full_1218/robust_revision/REPRODUCE.md)

完整工程位于 `cert_full_1218/`，包括 C++ 仿真器、训练与评估代码、Python 分析程序、实验配置、逐种子结果、历史输入和图表。仓库根目录的两个旧 ZIP 仅供历史归档。直接解压 **整个仓库** 或克隆 main 分支，无需另找上级工程、下载数据集或逐个解压旧包。

## Windows 快速开始

准备 64 位 Python 3.12。首次运行需要联网安装 Python 依赖。Windows 用户在解压后的根目录双击 **Reproduce.cmd**，即可从随附原始数据重建 33 张数表和 6 张图并与归档核对。这一步不需要编译器、GPU 或预训练模型。

要重新训练，请安装支持 C++17 和 OpenMP 的 64 位 GCC，保证在同一个终端能执行 `g++ --version`。原实验使用 MinGW-w64 GCC 14.2.0 和 Windows 11。使用 MSYS2 时可以在 UCRT64 终端执行 `pacman -S --needed mingw-w64-ucrt-x86_64-gcc`，再将安装目录的 `ucrt64\bin` 加入 PATH。

需要从零训练四组最新实验时，双击 **RunFull.cmd**。也可以在含有 `reproduce.py` 的目录打开 PowerShell，根据任务选择一条命令。

| 任务 | 命令 | 实际执行 |
| --- | --- | --- |
| 从归档重建报告数据和图表 | `.\Reproduce.cmd archive` | 复算 4 个规模、32 项配对比较及两个附录，校验数表和图片 |
| 测试从源码到结果的全过程 | `.\Reproduce.cmd check` | 编译单测、回放 112,000 回合，按正式预算重跑 T4_L3 的种子 9200，逐行对照 5 张原始表，然后做归档复算 |
| **重新训练最新四组实验** | **`.\Reproduce.cmd full`** | 从空结果目录执行全部 480 次训练、880 次评估，对照四组共 20 张原始表并重建统计和图片 |
| 原始 Tier A 和 Tier B 基准 | `.\Reproduce.cmd original` | 在独立目录执行原版 run_all.py 的默认预算，包括校准、精确 LP、E3 至 E6 |
| 历史扩展复核 | `.\Reproduce.cmd legacy` | 编译两个旧版扩展的测试程序，使用其归档数据重建旧分析和图表 |

`full` 保持四组各 20 个种子、每个训练作业 800 万回合，上界评估每次 120 万回合，每候选 6 万回合。它会重新运行最新 Tier B，历史附录和 Tier A 读取冻结归档。原版整套基准另用 `original`。两个历史扩展如需重训，见[历史运行指南](cert_full_1218/REPRODUCE.md)。不同版本的指标和预算各自独立。

## Python 入口与输出

启动器调用的 Python 命令如下。在安装 Python 3.12 的环境中，`python` 也可替换为 `py -3.12`。

```powershell
python reproduce.py --setup archive
python reproduce.py --setup check
python reproduce.py --setup full
```

`--setup` 在仓库根目录创建或复用 `.venv`，按 [requirements.txt](requirements.txt) 安装固定版本，安装时禁用 pip 缓存。已安装依赖时可离线直接运行 `.\.venv\Scripts\python.exe reproduce.py full`。需要手动配置时可先执行 `python -m venv .venv` 和 `.\.venv\Scripts\python.exe -m pip install --no-cache-dir --timeout 60 --only-binary=:all: -r requirements.txt`。Python 校验使用断言，请勿启用 `-O`。

每次运行都会创建新的 `runs/<模式>-<标识>/` 目录，保留仓库中的参考数据。最新复验的主要输出如下。

- `run.json` 记录本次运行模式、核对行数和验收状态。终端出现 `PASS` 表示相应模式完成。
- `cert_full_1218/robust_revision/tables/` 存放统计表，优先查看 `scales.csv`、`primary.csv` 和 `paired.csv`。
- `cert_full_1218/robust_revision/figures/` 和 `tier_a/` 存放 PNG 和 PDF。
- `cert_full_1218/robust_revision/results/<规模>/progress.log` 记录训练和评估进度。完整运行耗时较长，默认使用 14 个线程。可在 PowerShell 设置 `$env:OMP_THREAD_LIMIT="6"` 控制并发，不改变回合预算。
- `check` 重新生成的单种子原始数据在 `cert_full_1218/robust_revision/one_seed/`，报告仍从四组归档复算。

源码和参考记录按字节校验。请保留 [.gitattributes](.gitattributes) 的换行设置。原始表、汇总表的字段名、行数及顺序须一致。数值比较使用绝对容差 1e−8、相对容差 1e−12。CPU、编译器、数值库和字体差异可能改变训练轨迹或文件编码。程序遇到超限差异会报告表名、行和字段，并保留运行目录。图像按数据与渲染检查验收，跨环境不要求 PNG 压缩字节相同。

## 目录与证据

| 目录 | 内容 |
| --- | --- |
| [src](cert_full_1218/src/) | 仿真环境、Cert-FSP、对照方法、评估器、单元测试和原始实验入口 |
| [tierA](cert_full_1218/tierA/) 和 [results](cert_full_1218/results/) | 精确求解、校准、训练轨迹、原版结果 |
| [robust_revision](cert_full_1218/robust_revision/) | 最新固定预算复验、[冻结协议](cert_full_1218/robust_revision/results/protocol.json)、[主对照](cert_full_1218/robust_revision/figures/bounds.png)与[消融](cert_full_1218/robust_revision/figures/ablation.png) |
| [defense_revision](cert_full_1218/defense_revision/) 和 [single_fsp](cert_full_1218/single_fsp/) | 旧版代码、复核所需的开发和评估数据、历史图表 |

本项目使用合成模型。最新实验按最坏运营损失估计比较原九种方法，Cert-FSP 在四组中分别排第 5、5、6、4。精确间隙和覆盖率仅在对应的小模型归档上核验。详细口径和局限见[报告](cert_full_1218/robust_revision/README.md)。
