# 卷簧持握与转笔的暂停点

2026-12-28 16:39 UTC 已按要求暂停。没有排队任务、自动恢复或后台渲染。停止发生在独立试验之间或试验内部，断点以已完整写出的单场结果为准。进程日志末尾的中断来自手动停止进程池。

| 试验 | 已保存 / 原计划 | 纳入当前配对统计 | 未配齐，已保存 | 待跑 |
|---|---:|---:|---:|---:|
| 另加五种外形的持握试验 | 448 / 972 | 432 | 16 | 524 |
| 固定腕转笔 | 1,556 / 1,656 | 1,554 | 2 | 100 |
| T800 双手从桌上取笔 | 92 / 288 | 88 | 4 | 196 |

[完整与待跑记录索引](../reports/paused/index.csv) · [分组计数](../reports/paused/progress.json) · [外形与称重条件](elastic/SILHOUETTES.md) · [转笔协议](SPIRAL_SPIN.md) · [已完成的固定腕对照视频](../reports/spiral/pen.mp4)

- 持握按整只虚拟手纳入，已配齐 8 只。另有已完成的 [865 mm 首轮和五档预紧](elastic/PROFILE191.md)。增加指腹摩擦是下次可检验的假设，本次保留原有设置。
- 转笔按整对反配重且同一对的全部预定条件齐全纳入。固定腕常规组已经跑齐。原手、直接加装、标定补偿三种条件分别有 344、79、352 场在三次内至少一次完成五圈并停稳，各 360 场。外观相同、质量 14 g、重心为 ±14 mm 的子组分别为 177、14、180 场，各 180 场。动作族仍是以无名指和小指为主的在手起转。压力组只配齐 19 对，不能推及未跑条件。
- 桌面组只配齐 11 对反配重场景，在独立物理评分通过且传感器确认停机的口径下，三种条件分别为 17、0、18 场，各 22 场。混合参数组尚未运行。长视频在第 244 帧后停止，保留了已渲染片段与原始状态。
- 上表来自原有逐场记录。已逐项核对冻结的源文件指纹、记录和 1,702 个归档轨迹文件的 SHA-256。完整协议的全量二次复核和最终统计尚未运行，暂停时的计数只能作阶段记录。

## 离线检查

在 `Astra-hand` 主目录执行以下命令只读已有文件，不运行模型或物理仿真。

```bash
.venv/bin/python -B research/checkpoint.py
```

三个断点现已统一到项目根目录下的 `outputs/research/spiral/{bench,desk}` 和 `outputs/glove/prop191/reference`。迁移后离线重建的索引、进度文件与上述两份记录逐字节一致。每项都有原始 `protocol.json` 和 `trials`，已完成记录与计划逐项对照。归档 `outputs/backups/paused-20261228T1639Z.tar.zst` 还包含两组旧持握试验、空手复位、回放记录和中断前日志。已把解压结果逐文件与原目录比较。归档校验值见[清单](../reports/paused/archive.sha256)。轨迹归档独立于 Git 备份。

### 从历史归档恢复数据

在全新项目副本中准备 Python 3.11 或更高版本，将原始归档复制到 `outputs/backups/`。本地旧归档有两个顶层目录，去掉第一层后，持握和转笔数据会分别落在 `outputs/glove/` 与 `outputs/research/`。下列命令只用于缺失原始数据时，保留已有文件。离线检查需要与协议匹配的代码，可用提交 `bf47eeb` 的 `scripts/`。

```bash
set -e
(cd outputs/backups && sha256sum --check ../../reports/paused/archive.sha256)
tar --zstd -xkf outputs/backups/paused-20261228T1639Z.tar.zst --strip-components=1
python3 -B research/checkpoint.py
```

## 未来恢复时的约定

只有明确恢复后才继续。从同一项目根目录按原协议使用上述输出目录，三项运行器都会跳过已保存记录。中途尚未写出完整文件的单场从该场种子重做。不得以日志行号作为下一场编号，并行任务的完成顺序可能不同。完整的再现需要已安装的项目环境、机器人资产与相同版本。缺失的模拟台架标定可由 `scripts/glove_prepare.py` 重建并核对指纹。

| 试验 | 入口及原参数 |
|---|---|
| 持握 | `.venv/bin/python -B scripts/glove_reference.py --jobs 3` |
| 固定腕转笔 | `.venv/bin/python -B scripts/spiral_spin.py --split --jobs 6` |
| 双手取笔 | `.venv/bin/python -B scripts/spiral_desk.py --jobs 3` |

原固定腕与桌面评测采用 Mesa EGL。运行环境的 `MUJOCO_GL` 为 `egl`，`__EGL_VENDOR_LIBRARY_FILENAMES` 为 `/usr/share/glvnd/egl_vendor.d/50_mesa.json`，`LP_NUM_THREADS` 和 `LIBGL_ALWAYS_SOFTWARE` 为 1。OpenBLAS、MKL 和 OpenMP 都采用单线程。输出目录的协议指纹不一致时运行器会拒绝混用结果。
