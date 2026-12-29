# 桌面取笔、双手交接与固定腕转笔

[研究总览](../README.md) · [实验结果](../RESULTS.md) · [项目首页](../../README.md)

[松夹后自己调整、重夹或复看](THUMB_RELOOK.md)用织翎逐拍复核，分别比较等待、图像和选动作的作用。[反例慢放](../../reports/pen/thumb_relook/evidence.mp4)

[手把笔摆好以后](THUMB_HANDOVER.md)改变交接时的余速，检验同一姿势是否有共用拨法。[只给开始信号](THUMB_CUE.md)撤去原建议，比较图像用于重夹和选拨法的效果。

[两根手指的修正能否直接组合](THUMB_PAIR.md)在重夹后让拇指调整起姿、食指调整侧摆，检验单独有用的动作合在一起能否转成。

[先夹稳、等回复再拨笔](THUMB_PAUSE.md)学习何时先夹稳，检查支撑、恢复和最终接回。[双视角慢放](../../reports/pen/thumb_pause/pause.mp4)

[拨笔前容错与等待](THUMB_MARGIN.md)检查轻量模型能否判断自身容错能力，复核咨询前的支撑条件。[两个反例的交互扫描图](../../reports/pen/thumb_margin/scan.html)

[拨笔前重新摆笔](THUMB_RESEAT.md)测试拇指调整、关节与触觉反馈、按需观察和人形头部预对准，发现固定腕收益随物理步长反转。

[人形转笔与抬手观察](THUMB_INSPECT.md)比较接稳后转头、抬手与等待的效果，并拆解固定腕混合扰动，测试试探和拍摄选择。[双视角慢放](../../reports/pen/thumb_inspect/inspect.mp4)

[独立复验 · Dex5-S 接落笔与转笔](DEX5S.md)使用另一只手和 60 秒防掉落判据，单独统计。

[拇指尖惯性转笔与接回](THUMB_SPIN.md)记录单圈动作、角速度干预和空气扰动复验。

[转笔中只看一次](THUMB_ONCE.md)对比原开环、重新优化的固定接法与单帧视觉接笔。

[按需看一帧](THUMB_ATTENTION.md)将拇指尖转笔接入织翎 Rust 执行端，比较按需视觉、纯关节和每场拍照。

[关节反馈可靠性学习](THUMB_RELIABLE.md)训练局部网络，比较零偏、线性漂移和快速随机游走下的视觉需求。

[位置伺服误差与自主择时](THUMB_TIMING.md)让编码器误差同时影响手指运动和拍摄决策，评估八个可选时刻。

[拨笔前试探和触觉异常复核](THUMB_PROBE.md)比较静止校准、主动试探、拨笔调整、视觉择时和上层复核。

在 T800 Pro 机身和两只 Wave 01 手的 MuJoCo 模型上，从桌面拿起外观相同、内部配重相反的笔。模型看到六个色环和关节反馈，重量、摩擦、重心与接触标签由评测程序保留。每场最多三次转笔，成功要求一次连续五圈并停稳，且从开场到实际结束全程满足物理限制。

[实验与限制](../../HAND_STACK.md) · [离线报告](../../reports/pen/index.html) · [随机交接视频](../../reports/pen/desk_random.mp4) · [同外观反配重视频](../../reports/pen/desk_mixed.mp4) · [端侧 NumPy 包](../../deploy/hand_edge/README.md)

## 从仓库开始

以下命令均从仓库根目录运行。独立入口不依赖其他研究的运行脚本。只查看数据需要 Python 3.10 或更新版本。端侧回放仅需 Python 与 NumPy。

```bash
research/pen/run.sh validate
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 deploy/hand_edge/hand_runtime.py --repeat 3
```

要运行完整仿真，使用具备 EGL 的 Linux 环境。Moying5090 上的验证版本为 Python 3.14.4、NumPy 2.5.5、MuJoCo 3.10.0。首次安装需要网络下载锁定版本的机体、手部资产及 [Python 依赖](../../requirements.txt)。复算已有权重无需 PyTorch。视频另外使用 FFmpeg、ffprobe、DejaVu Sans Mono 和 Noto Sans CJK 字体。

```bash
research/pen/run.sh setup
research/pen/run.sh test
research/pen/run.sh edge
PEN_GL=nvidia research/pen/run.sh smoke
```

`smoke` 在随机命名的新文件夹运行 opposite 和 roll 各一对，保存电机流、相机样本和物理评分，再执行动力学重放、预测重算和端侧包导出。通过该命令表示校验链条走通，四支笔的任务成功数由评分结果给出。无 NVIDIA GPU 时用默认的 `PEN_GL=mesa` 单线程软件渲染。

## 指定桌面位置，直接测试反配重笔

```bash
research/pen/run.sh pair --x-mm 500 --y-mm -125 --yaw-deg 45 --mass-g 14 --com-mm 14 --mu 0.7
```

位置用机器人坐标系的毫米数，x 向前，y 向左，朝向从 +x 转向 +y 为正。桌面范围 x 为 157 至 817，y 为 −585 至 +585。给定正的重心偏移量后自动生成一对符号相反的样本。省略后面三项时，从 mixed 范围生成同质量、同摩擦、同配重幅值的一对。轴向滚角、落桌高度与噪声也沿用 mixed。默认种子 39103149，可用 `--seed` 指定，随机交接用该值加 1。两场各从桌面开始，握姿通过双臂自主交接产生。试验保留原策略，显式添加 `--edge-guard` 可启用近端夹拉。

脚本检查配重可以装进笔内，排除明显在桌外的摆放。允许笔的一部分伸出桌沿，不根据逆运动学、可见性或成功与否筛选或重试。每次在 `$OUT/pair.*/` 保留两个样本、逐场 CSV、物理电机流与重放核验，独立于下面各批次的统计。指定位置的结果只能说明这一对的表现。

上述单对命令在本机 Mesa 上的[两行原始评分](../../reports/pen/custom_pair.csv)和[复算摘要](../../reports/pen/custom_pair.json)单独保存。负向笔第 3 次局部达标并获传感许可，但在第 1 次的 8.108 s 已触发碰撞越界，整场未通过。正向笔第 1、2 次均局部达标，始终没有传感许可，第 3 次未达标。按三次内实际完成且整场合规计算为 1 / 2，额外要求自主确认则为 0 / 2。两场均未拨回或放回，电机流重放最大差均为 0。

## 复现研究

`OUT` 默认指向 `outputs/v5`。为保留原始批次，重新执行时选用新目录。主试验的 640 场按两个工作进程分片。长期任务可以设 `JOBS=1` 降低负载。数值细节可能随分片、渲染器及数值库改变。

```bash
export OUT=outputs/v5/new_run PEN_GL=nvidia JOBS=1
JOBS=2 research/pen/run.sh desk
for stage in forget slow pulse stop score forecast export; do
    research/pen/run.sh "$stage"
done
research/pen/run.sh film
```

后续各项分别使用独立种子。使用同一个 `OUT` 生成完整汇总。

```bash
for stage in pickup guidance reflex; do
    research/pen/run.sh "$stage"
done
PEN_GL=mesa research/pen/run.sh coverage
research/pen/run.sh core
research/pen/run.sh response
research/pen/run.sh relief-edge response
research/pen/run.sh grips
research/pen/run.sh grip-film
research/pen/run.sh probe
research/pen/run.sh load-check
PEN_GL=mesa research/pen/run.sh corners
research/pen/run.sh corner-spin
research/pen/run.sh sweep
research/pen/run.sh relief
research/pen/run.sh relief-edge relief
research/pen/run.sh evidence
research/pen/run.sh site
```

也可以在空目录用 `OUT=outputs/v5/another_run PEN_GL=nvidia research/pen/run.sh full` 顺序运行各物理试验和报告阶段。此快捷命令统一使用所选渲染器和默认单进程，双后端的像素核验需单独运行，适合整套重跑。复核本批次时，优先使用上面按阶段选择的后端和分片。主任务及四个对照、响应、缺帧回退、交接姿态、桌角完整任务、全桌面随机交接及减夹复核均使用 NVIDIA EGL，桌角独立取稳使用 Mesa。早期独立取笔、几何难例和跟踪对照未逐个保存 EGL 元数据。按归档首帧的[双后端逐像素对照](../../reports/pen/pixels.json)，独立取笔、跟踪与 NVIDIA 一致，覆盖难例与 Mesa 一致。上面的复现步骤据此选择后端。切换后端会改变 RGB 像素，在接触敏感的场景中可能影响结果。

若机器同时支持两种后端，可在 `core` 之后额外执行以下检查。固定归档姿态，仅交换隐藏配重，逐帧确认相机没有直接暴露配重方向。

```bash
PEN_GL=mesa research/pen/run.sh pixels
PEN_GL=nvidia research/pen/run.sh pixels
research/pen/run.sh pixels-check
# 完成 grips、corner-spin、probe 后核对这三项的首次桌面和近景曝光
PEN_GL=mesa research/pen/run.sh pixels-turn
PEN_GL=nvidia research/pen/run.sh pixels-turn
research/pen/run.sh pixels-turn-check
```

| 阶段 | 固定种子 | 参数与产物 |
|---|---:|---|
| desk | 26122873 | 320 对，计划执行最多三次转笔。原始场景、动作事件和评分在 `desk/` |
| forget、slow、pulse、stop | 26122873 | 每组取相同的 176 对，分别移除描述量记忆、关闭快速修正、增加 20 ms 关节修正、允许根据传感信息结束 |
| score、forecast、export | 沿用桌面记录 | 物理重放与成对比较、20 ms 预判误差、离线端侧包和 ZIP |
| pickup | 29678922 | 400 对独立取笔场景，允许自主调整位置 |
| coverage | 38150699 | 2,400 个初始位置和朝向的几何检查，再对需要调整或无路径的姿态逐对实际取笔 |
| guidance | 80731137 | 提前 38 ms、仅最新观测、提前 190 ms、每 160 ms 纠正、固定落点，各 192 对 |
| reflex | 946985 | 3,072 个手指台架样本，比较五种策略。[平均动作校准](../../models/training/pinch_reference.npz)来自原训练集前 86% |
| [response](RESPONSE.md) | 39102683 | 经由空载张手估计执行器响应，比较原始、联合修正及两项单独修正 |
| [corners](CORNERS.md) | 39102737 | 48 对桌角笔，两种必要时拨回的策略，全部保留 |
| [corner-spin](CORNER_SPIN.md) | 39103019、39103020 | 24 对新桌角场景，从桌面取笔、同位随机交接到三次转笔，比较两种调整策略 |
| [sweep](SWEEP.md) | 39103381、39103382、39103383 | 96 对独立位置与物性，桌面与边缘、执行器扰动、强制松指，核对计划重复和传感结束的有效前缀与掉落恢复 |
| [relief](RELIEF.md) | 39103561 | 80 对受扰笔，单独验证减夹，比较实际通过与传感确认，核对修正前的指令和位姿 |
| [relief-first](RELIEF.md) | 独立减夹复核的 160 个场景 | 仅比较两种策略的首次判断，按实际开始、当时通过、许可同时发生的次数交叉核验 |
| [relief-edge](RESPONSE.md#用带噪角度与近景图像复算首轮) | 已归档的 response 或 relief | NumPy 验证首轮减夹指令和视觉结束预判。仅导出六类输入，生成逐场误差及实测耗时 |
| [late](LATE.md) | 39103913 | 初握第三帧迟到 31 ms，独立 16 对比较原时序、原缺测处理及受门槛限制的 40 ms 外推。旧场 81 单列 |
| [hold](HOLD.md) | 39103913、39104041 | 初握第三帧迟到时继续伺服 40 ms，用最近三张真实图像起转。原 16 对诊断与独立 12 对分开核验 |
| [relief-clock](CLOCK.md) | 复用 response 输入 | 以 1 kHz 实时时钟复算，逐次记录图像完成和命令迟发。需要两个 Linux CPU 核 |
| [grips](GRIPS.md) | 39102853、39102854 | 48 对自然交接和随机交接目标对照。通过双手实际运动产生起转姿态 |
| [fit、probe](PROBE.md) | 39102913、39102914 | 48 对新桌面任务，多处关节角补估重心。总分母保留全部场景 |
| load-check | desk 和 probe/default 的归档样本 | 对照原始起转状态及传递手放开前的相同起姿，仅改变内部配重，离线重算角度反馈 |
| pixels、pixels-check | 已存档的首个桌面和近景曝光 | 依次用 `PEN_GL=mesa` 和 `PEN_GL=nvidia` 各运行一次 pixels，再执行 pixels-check 比较，不参与控制 |
| film、grip-film、media | 主试验首个 mixed 和 drop 对，随机交接首个 opposite 对 | 以 1× 仿真原速渲染。两场并排播放，先结束的一侧标出时刻并定格。可用 `media` 逐帧验证 |
| core | 沿用主试验 | 校验五组整机试验及独立取笔、跟踪和台架对照，生成不含七个扩展试验的汇总 |
| [paired-load](SWEEP.md#同一对笔的两个配重方向) | sweep/sensor 的全部 96 对 | 标准库从已发布的逐场表重算两个方向都正确的对数、实际握姿差异和确认交集 |
| [funnel](SWEEP.md#固定物性组的逐阶段复核) | sweep/sensor 的 24 对固定物性笔 | 从原始事件核对 99 次转动的首失分阶段、保持、制动和结束许可 |
| [wrist](WRIST.md) | 已归档的完整任务 | 复核连续起转时腕部与掌座的世界位移、转角及随掌坐标系下的五圈判据。core、survey、evidence 均会自动执行 |
| survey | 沿用全桌面等试验 | 复核至全桌面试验，不包含最后一组独立减夹复核 |
| evidence、site | 沿用全部记录 | 重算 `evidence/` 下的两份逐场 CSV 和汇总，再生成可离线打开的 `index.html` |

## 中断与复核

遇到外部中止，先确认原进程已退出。恢复入口逐项检查协议、模型摘要、初始样本、全局编号与已完成结果，拒绝重复行。只执行缺少的场景，保留成功和失败记录、旧的分片文件以及 `recovery_*/history.json`。若最后一个场景在结果行写完前中止，整场重新开始，已完成的场景均不会重试。这个过程用于进程中断恢复，场内掉笔由控制器继续处理。

```bash
PEN_GL=nvidia research/pen/run.sh resume stop --preview
PEN_GL=nvidia research/pen/run.sh resume stop
research/pen/run.sh score
```

可将 `stop` 换成 `desk`、`forget`、`slow`、`pulse`、`response/calibrate`、`corners/base`、`grips/random` 等。新子试验恢复后运行 `.venv/bin/python scripts/hand_audit.py "$OUT/grips/random"`，最后一个参数对应恢复的目录。四场检查的恢复方式是把 `OUT` 指向该次 `smoke.*` 文件夹，再执行 `research/pen/run.sh resume smoke`。

- `desk_random.json` 记录随机交接目标、终止时刻、最小笔轴投影半径和每次传感许可。原速并列回放时，各行使用公共时间和该行结束时间的较小值。先结束的画面有定格提示。原始影片和网页在 `$OUT`，可用 `python3 research/pen/site.py --root "$OUT" --publish "$OUT/share"` 生成轻量副本。压缩时保留原片 SHA-256、1920 × 1080 大小、帧数、时间戳和全部物理来源。两段影片足够浏览随机交接和混合笔对照，松指重取片保留在本地完整版。
- 影片元数据 `desk_mixed.json` 和 `desk_drop.json` 的 `sensor_stop` 数组按次记录是否满足传感结束条件。这两场来自计划重复组，许可没有让原试验提前终止。逐场 CSV 中同名的单值字段表示当场实际依据传感许可结束。
- 评分端 [desk_evidence.py](../../scripts/desk_evidence.py)复核完整状态机、每圈物理门槛、首个违规时刻、交接许可与配对。它同时验证已归档电机流的哈希与重放误差。原始全量轨迹仅保存在运行机 `outputs/`，仓库保留可复算的逐场指标、摘要和代表性影片。
- [validate.py](validate.py)仅用标准库检查发布表的内容摘要、配对、分母、动作预算和累计成绩。它可以在无图形硬件、无仿真环境的机器上运行，不能替代从电机指令重新积分。
- [hand_edge](../../deploy/hand_edge/README.md)回放手部网络、桌面跟踪、交接许可与结束判据。速度保护及制动使用仿真的无噪关节速度。身体伺服还使用理想关节状态和机器人动力学。尚未验证只有带噪角度、无速度通道的设备，也不包含真机驱动。

### 后端像素复核

除主批次的像素记录外，随机交接、桌角完整任务和缺帧补估共 6 种控制条件的 24 份归档也用双后端重绘。保留归档的完整姿态、镜头与曝光时刻，取桌面和近景首次曝光各 24 张。NVIDIA EGL 逐像素匹配 48 / 48 张，Mesa 匹配 0 / 48 张。固定姿态仅交换隐藏配重后，两个后端各自重绘的 48 对图像均无改变。核验只覆盖这些曝光时刻。GPU 后端的差异与物体运动造成的画面变化需要分开解释。

[汇总](../../reports/pen/pixels_turn/summary.json) · [NVIDIA EGL 指纹](../../reports/pen/pixels_turn/nvidia.json) · [Mesa 指纹](../../reports/pen/pixels_turn/mesa.json)
