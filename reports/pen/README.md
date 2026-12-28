# 从桌面到连续五圈

下载仓库后直接打开 [离线报告](index.html)。[随机交接片段](desk_random.mp4)展示同一位置、同一交接目标下的两支反配重笔。上排首次获准结束，下排前两次没有满足投影半径门槛，第 3 次才通过。[时标](desk_random.json)记录模型判断、各次未通过的原因和 1,001 帧的物理时间。原片 1× 仿真时间，先结束的上排 10.299 s 定格，下排运行至 17.019 s，末尾定格 3 秒。

[连续视频](desk_mixed.mp4)按 1× 仿真时间并列播放 mixed 的第一对，画面来自相同时间戳的整机和近景机位，结尾定格 3 秒。[影片记录](desk_mixed.json)保留源文件 SHA-256、取帧时刻与逐次结果。

[完整实验条件](../../HAND_STACK.md) · [独立运行入口](../../research/pen/README.md) · [手部端侧包](../../deploy/hand_edge/README.md)

| 文件 | 内容 |
|---|---|
| [episodes.csv](episodes.csv) | 3,992 场完整任务。主试验与四项对照 2,048 场、执行器响应 760 场、随机交接 192 场、缺帧补估 192 场、斜放桌角 96 场、全桌面 384 场。独立减夹复核 320 场，使用新种子。同一场景跨策略重复，不能合并为独立样本 |
| [pickup.csv](pickup.csv) | 3,258 场独立取笔。普通样本 800 场、覆盖难例 346 场、五个桌面跟踪策略各 384 场，斜放桌角 192 场 |
| [summary.json](summary.json) | 分组计数、配对差异与区间、数据来源与内容摘要。合计核验 188 条电机流，含独立取笔与完整任务 |
| [wrist.json](wrist.json) | [固定腕空间复核](../../research/pen/WRIST.md)覆盖 142 份完整任务归档，含 340 次转笔。重算随掌坐标系下的局部判定 |

[逐对重心判断](paired_load.csv)与[交接后起姿、判断和完成率交集](paired_load.json)均由整机表中 `sweep/sensor` 192 行重算，仅含这些原始场景。同一位置、同一目标下的两支反配重笔，其实际交接姿态可以不同。固定物性组 24 对另有[逐次分段评分](opposite_attempts.csv)和[未能确认的场次](opposite_funnel.json)。

[在指定桌面位置自选的一对笔](custom_pair.csv)附[完整条件及复算摘要](custom_pair.json)。该对使用 Mesa，同上表任何一组均不合并。建议先读[全桌面随机交接试验](../../research/pen/SWEEP.md)，了解尝试、结束、掉落和重新提稳的定义。

[同一握姿配重反转](load_probe.json)和[从松手时反转](load_release.json)仅用于离线物理归因。它们直接复用已归档的起转状态，不能加入从桌面开始的成功场数。[端侧减夹复算](response_edge.json)和[前一次计时](response_edge_trial1.json)给出 10 个首轮窗口的误差与耗时。[实际时钟调度](response_clock.json)另有[逐时刻记录](response_clock.npz)，计时窗口、主机负载和限制见[说明](../../research/pen/CLOCK.md)。

[独立减夹复核](../../research/pen/RELIEF.md)附[首次转动逐场观测](relief_first.csv)和[同位判断及去重结果](relief_first.json)。[端侧减夹命令](relief_edge.json)从这一批独立归档的首次转笔复算，和上面的 10 个窗口分开统计。

[初握图像迟到](../../research/pen/LATE.md)另存[逐场对照](late_probe.csv)、[原场 81 的逐毫秒手指差异](late_probe_trace.csv)和[分组及重放摘要](late_probe.json)。原场为单独复现。新起姿 16 对在三种时序下各跑一遍，连同原场共 99 个完整记录，均未并入上表 3,992 场。

[迟帧后保持 40 ms](../../research/pen/HOLD.md)的[诊断组](hold_diagnostic.csv)和[核验](hold_diagnostic.json)复用上次 16 对的准时和迟帧记录，增加 32 场保持试验。[独立组](hold_independent.csv)和[核验](hold_independent.json)含 12 对新起点的三种时序共 72 场。两个批次分开检验，不能把复用的 64 场再加一次。

另见[配重反转逐像素检查](pixels.json)和[缺帧补估器训练核验](probe_training.json)。前者固定相机和完整握姿，后者以原始场景为单位划分训练折和保留折。

## 读表

- 用 `run, group, pair` 定位一对笔，`sign` 为 −1 和 +1，`id` 是各实验内的全局编号。表中质量、重心偏移、摩擦和初始位姿由评分器给出。控制器不读取这些标签。同一对只改变重心方向，混合参数会在不同对之间变化。
- `turn_pass`、`prefix_safe`、`sensor_votes` 按尝试顺序记录局部五圈与制动、截至完成时始终合规、获得传感结束许可。请按文本读入并保留开头的 0。例如 `011` 表示第一轮未通过，随后两轮通过。无尝试留空。
- `full_safe` 检查从桌面开始到实际结束的全部步骤。`success` 表示全程合规且三次内完成过至少一次。`sensor_stop` 是实际依传感判断结束，`confirmed` 还要求结束时满足独立物理评分。计划重复组即使获得许可仍会继续，两个结束字段为 0。
- `start_*` 是首次起转时笔在归一化接收手坐标系的中心和单位轴向。`com_80ms_mm` 和 `com_800ms_mm` 为首次探测到对应时刻的重心估计。转笔失败原因和违规类别可以同时存在。缺测留空。
- `confirmed_budgets` 在汇总中按试验和分组列出传感确认且末次有效的累计场数和成对确认数。原试验的取笔、转笔预算各为三次。`spin_plus_extra_pickups` 另按转笔次数加上第一次以外的取笔次数重新统计，统计分母不变。
- `target_*` 是随机交接目标的三轴偏移量与两轴偏角。它和实际 `start_*` 有区别。`probe_frames` 为首次探测时具备完整端点观测的图像数，最多三帧。
- `placements` 是自主放回重取次数。`nudges` 是调整桌面位置次数，`adjustment_actions` 按顺序记录采用的拨回或夹拉动作。`forced_release_ms` 是强制松指命令的时刻。
- `drops_ms` 是经物理核验的失手时刻，`verified_holds_ms` 是每次确实通过 300 ms 提稳检查的时刻。`recovered_drop` 和 `last_drop_unrecovered` 可以同时成立。全桌面、独立减夹、迟帧与初握保持试验启用了这项审计。活动列表用竖线分隔。
- `decision_prefix_ms` 和两项 `*_prefix_sha256` 保存截至首次结束许可的时间和真实电机流、广义位置摘要。未获许可时核对至结束。独立减夹试验还记录首次允许修正时的 `first_action_ms` 和两项 `pre_action_*_sha256`。
- `response_ms`、`excess_ms` 记录空载张手的响应估计和按 2 ms 量化的超额延迟。`max_advance_ms` 是实际启用的最大指令提前量，`relief_ms` 累计减夹修正超过 1 mrad 的时长。未启用相应记录的场景留空。
- `pickup.csv` 的 `declared` 表示传感器宣布提稳，`held` 为真实持稳判定。`reaction_ms`、`wrist_ms` 仅在检测到相应动作后有值。单项统计的有效分母见汇总。
- 成功率差以百分点计，按场景类别分层抽取配重对，重复 6,000 次。汇总中 `desk_minus_*` 以计划重复减对照，网页和实验文档按对照减计划重复展示。

在仓库根目录运行 `python3 research/pen/validate.py` 即可用标准库校验两份 CSV 的散列、配对、编号、分母及累计成绩。逐步复演物理过程还需要运行机上的原始电机流或独立入口重新生成的记录。
