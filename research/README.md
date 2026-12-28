# 灵巧手并行研究

**[持握和转笔已暂停，查看断点及核验情况](PAUSED.md)** · [固定腕三路回放](../reports/spiral/pen.mp4) · [同尺度实心配重件](../reports/elastic/silhouettes.png)

**[四项研究的主要结果与当前限制](RESULTS.md)** · [关节力矩](../reports/elastic/curves.html) · [转笔逐场记录](../reports/pen/index.html) · [视觉逐拍记录](../reports/vision/trace.html) · [双手交接](../reports/skills/follow.mp4)

项目共用一份 Git 历史。主目录 `Astra-hand` 的 `main` 用于交叉核验和整合，实验各有分支、代码目录和独立的输出目录。可以在四个终端同时改代码、跑实验、提交和回滚。不同工作树不会互相切换分支。训练和评测都在本机完成。

| 研究 | 要验证的问题 | 本机同级工作目录和分支 | 复现入口 |
|---|---|---|---|
| [关节弹性与控制](elastic/README.md) | 预紧卷簧能否省力，开合时会不会振荡，是否牵动邻指 | `Astra-hand-elastic` · `research/elastic` | `bash research/elastic/run.sh smoke` |
| [转笔与取笔](pen/README.md) | 从桌上自主取笔，配重相反时三次内能否完成五圈 | `Astra-hand-pen` · `research/pen` | `bash research/pen/run.sh test` |
| [单目视觉与预判](vision/README.md) | 缺测、遮挡和误认对短时预测及停机的影响 | `Astra-hand-vision` · `research/vision` | `bash research/vision/run.sh check` |
| [近景操作与起手](skills/README.md) | 只用相机和关节角，能否把平放的牌和硬币拿到指尖 | `Astra-hand-skills` · `research/skills` | `bash scripts/skill_run.sh card` 或 `coin` |

## 单次并行复核

在已准备好模型和 Python 环境的主目录执行。检查器只读取分支状态，不会切换分支、推送代码或启动后台服务。可用 `--jobs 2` 降低资源占用。

```bash
python3 research/parallel.py --trees --list     # 查四个开发目录和提交号
python3 research/parallel.py --trees            # 各自用所在工作树的代码
python3 research/parallel.py --strict           # 用整合源码复核，要求开始和结束时同一提交且工作区干净
python3 research/parallel.py --trees --tracks elastic vision  # 只查弹性与视觉
```

也可以组合 `--trees --strict` 核对四个目录的提交。在有其他人在运行实验或编辑时，省略 `--strict` 仍会记录改动。整合版还复算[图像迟帧和控制时序](TIMING.md)、[制动时的编码器估速和物体稳定性](ENCODER.md)。

检查时使用 CPU 与 Mesa EGL，避免多条研究线同时占用显存。每次调用在 `outputs/research/` 下新建带时间戳的目录，四份日志、命令、退出码、开始和结束时的提交号以及新生成的取牌取币记录都在其中。任何分支检查失败都会让本次命令以非零状态返回。整合和分支检查均包含 `research/vision/run.sh desk-check`，它核对合成用例、桌面证据表和偏心方向补报。这个快速检查不重复训练、重渲染或重跑全部批次。

## 实验边界

- 卷簧线使用固定腕 Wave 01、被动关节模型和编码器闭环。对照试验、掉电、长握和各关节的干扰分开计分。卷簧模型只在这条线启用，不能直接把原手转笔成功率归给卷簧手。
- 转笔线管理策略、取笔、接力和转动记录。视觉线读取带版本的观测和命令记录，单独训练与校准。改变观察器后先做回放核验，实际发出的命令改变时再做闭环试验。不得把旁路预测改善当成转笔成功数改善。
- 近景线使用 T800 的两只灵巧手，单手试验使用右臂，双手试验进一步验证连续交接。仿真保留纸牌弹性、硬币的自由运动及桌沿。一次仿真同时核对策略输入和电机重放。近景动作不共享转笔的奖惩或成功判据。
- 已锁定的上游机器人资源和依赖可共用，只读使用。各自的 `outputs/`、试验日志和临时检查点应分开。跨线比较时固定输入、权重、种子和评分规则。合入主目录前逐项检查差异，保留失败样本和原始分母。
- 详细原始记录与大视频留在实验机。代码、选定权重、小型端侧回放包和报告随分支提交。参见[备份与恢复](../BACKUP.md)。

## 在另一台机器上恢复

只需要看结果或运行整合版时，克隆 `main`、按[项目说明](../README.md)安装环境即可。需要四个独立目录时，在已获取这四条分支的主目录里执行以下命令。若先从本地 Git 包还原，请先按备份文档恢复对应分支。

```bash
git worktree list
for study in elastic pen vision skills; do
    git worktree add "../Astra-hand-$study" "research/$study"
done
```

新工作目录不会自动得到忽略的依赖和模型。可在各自目录运行 `./run.sh setup` 和按需运行 `./run.sh setup-t800`。Moying5090 上四个工作目录已经链接了同一份 `.venv`、`assets/sharpa` 和 `assets/engineai`，需要不同依赖版本时另建环境。
