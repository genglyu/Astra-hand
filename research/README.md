# Astra Hand 灵巧手研究

**[用织翎组织灵巧手研究](weftlark/README.md)** · [离线研究图谱](../reports/weftlark/index.html)　从任务需要保持的接触关系出发，查看起手、交接、惯性操作、恢复和验收。支持逐场核对桌面转笔与硬币交接。

**[基本动作、肌肉记忆和高等控制](weftlark/BOUNDARIES.md)** · [四项任务的离线对照](../reports/weftlark/control.html)　比较[松夹后的观察与恢复](pen/THUMB_RELOOK.md)、[拇指和食指如何配合](pen/THUMB_PAIR.md)及[筷子、苹果与球](weftlark/RELOOK.md)。

**[退回时给食指留出余量](pen/THUMB_ROOM.md)** · [逐场换拨法](../reports/pen/thumb_room/index.html) · [同步慢放](../reports/pen/thumb_room/handoff.mp4)　把可用拨法、实选能力、预警与可挽回时间分开比较。

**[阶段小结与暂停状态 · 2026-12-30](HANDOFF.md)**　快速查阅实验结果、失败条件、可复用模块与断点。

[项目首页](../README.md) · [实验结果与局限](RESULTS.md) · [暂停进度与恢复](PAUSED.md) · [备份](../BACKUP.md)

**换一支笔、换一个起姿、换一套关节机构，手还能靠自己的观测完成动作吗？** 我们在同一个 Wave 01 平台上研究这个问题。先用固定腕隔离手内操作，再用 T800 双臂检验从桌面起手、交接和失误恢复。所有专题在 `main` 中维护，共用机器人资源、控制代码和实验记录。

## 研究主线 · 从接触建立到下一段接手

[通用机器人架构草案](control/README.md) · [无触觉 S0 原型与训练设计](s0/README.md)

[如何划分 S0–S3](../HAND_STACK.md#分层的含义) · [S0 与 S1 怎样交接控制](../HAND_STACK.md#重点研究-s0-与-s1-如何交接控制) · [主机时序实测](TIMING.md)

用不同操作检验同一套底层控制能否复用。转笔考察快速纠偏，取币考察接触判断，双手交接考察何时允许松手。重点记录上层来不及更新时，底层能根据哪些信号继续、减速或中止，以及这些局部决策对整场结果的影响。

## 从问题找实验

| 问题 | 方法与复现实验 | 可检查的证据 |
|---|---|---|
| 关节本身有屈曲力时，手怎样精确张开、减少维持出力？ | [独立弹性元件与低层控制](elastic/README.md) · [标定和滞回](elastic/MODELS.md) | [往返力矩](../reports/elastic/curves.html) · [端侧补偿](../deploy/spiral_edge/README.md) |
| 只能看到半支笔时，哪些观测仍然可信？ | [单目短时预测](vision/README.md) · [交接后初握偏心](vision/DESK.md) | [逐拍观测](../reports/vision/trace.html) · [遮挡与误停](../reports/vision/README.md) |
| 怎样从桌上取回陌生笔，试探配重并连续转五圈？ | [分层控制](../HAND_STACK.md) · [取笔、交接与固定腕转笔](pen/README.md) | [逐场记录](../reports/pen/index.html) · [端侧回放](../deploy/hand_edge/README.md) |
| 怎样从平放的牌或硬币进入指尖夹持，再完成换手？ | [桌面起手与连续操作](skills/README.md) · [弹性牌与摩擦](../FRICTION.md) | [取牌与取币](../reports/skills/entry.mp4) · [双手连续交接](../reports/skills/follow.mp4) |

## 怎样把结果连起来

- **机构与控制**　[卷簧转笔对照](SPIRAL_SPIN.md)在同一初握和配重下比较原手、直接加装、标定补偿。把[持握出力](elastic/LIMITS.md)和[连续转笔](../reports/spiral/pen.mp4)放在一起看，才能评估省力的代价。该批次[已暂停](PAUSED.md)。
- **感知与动作**　从[相机和关节反馈](../SENSORS.md)进入短时预测，结合[图像到达时间](TIMING.md)和[编码器制动](ENCODER.md)决定继续、等待或停止。离线重放能检查误认和迟帧，改变电机指令后的成功率要由闭环试验重新测量。
- **单手与整机**　[双手安装与坐标](../DUAL.md)和[腕部视野](../WRIST.md)连接取笔、交接和近景操作。比较任务时分别记录从桌面开始、预先夹持和中途失手三种起点。保留失败样本、配对种子和各自分母。

早期演示按能力查阅 [在手转动物体](../IN_HAND.md)、[动作代价与选指](../EFFORT.md)、[筷子](../CHOPSTICKS.md)、[纸牌、硬币和杯球](../MAGIC.md)。演示记录与随机初态评估分开报告。

## 一个版本，按专题并行

从项目根目录操作。共享的 `scripts/`、`controls/`、`models/` 和 `deploy/` 随代码一起提交。专题的协议、入口与分析放在 `research/<专题>/`，跨专题协议放在 `research/`，可随 Git 恢复的证据放在 `reports/`。新增试验使用独立输出目录，旧协议保持原来的相对路径，避免覆盖训练权重或其他批次的记录。

暂停期间可以只读查看计划和断点。第二条命令需要本地原始数据。

```bash
python3 research/parallel.py --list
.venv/bin/python -B research/checkpoint.py
```

以下复核会执行测试和短仿真，按需手动运行。它们不会续跑暂停批次。

```bash
python3 research/parallel.py --strict
python3 research/parallel.py --tracks vision pen --jobs 2
```

复核器从同一个项目根目录调用各模块，使用 CPU 和 Mesa EGL。每次在 `outputs/research/` 下新建目录，按专题分开保存日志、命令、退出码与新生成的取牌取币记录。任一检查失败都会返回非零状态。`--strict` 还核对提交和工作区状态。完整训练及大批次评测见各专题协议。
