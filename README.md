# Astra Hand · 灵巧手研究

**[松夹后，还剩几种拨法？](research/pen/THUMB_ROOM.md)** · [逐场检查](reports/pen/thumb_room/index.html) · [两组同步慢放](reports/pen/thumb_room/handoff.mp4)　让手练习把笔交到下一步容易接续的位置与速度，再用新起点检查能否选对。

**[基本动作、肌肉记忆和高等控制](research/weftlark/BOUNDARIES.md)** · [四项任务的离线对照](reports/weftlark/control.html) · [两指配合慢放](reports/pen/thumb_relook/pair.mp4)　用转笔、换握筷子、转苹果和转球检验手可以独立处理什么，什么时候需要新证据或新的授权。

**[织翎视角下的接触技能](research/weftlark/README.md)** · [离线研究图谱](reports/weftlark/index.html)　按能力查实验，逐场对照在线判断和仿真物理结果。另见[接入织翎的转笔按需视觉实验](research/pen/THUMB_ATTENTION.md)。

**[阶段小结与暂停状态 · 2026-12-30](research/HANDOFF.md)**　快速查阅实验结果、失败条件、可复用模块与断点。

研究一只灵巧手如何在物体属性未知、视线受阻、关节特性变化时，依靠相机和关节反馈自主操作。固定腕 Wave 01 用来检验手内控制，T800 Pro 双手平台用来检验从桌面取物到连续交接的完整过程。

[通用机器人架构草案](research/control/README.md) · [无触觉 S0 原型与训练设计](research/s0/README.md)

**[分层控制 S0–S3](HAND_STACK.md#分层的含义)** · [研究总览](research/README.md) · [实验结果与局限](research/RESULTS.md) · [持握与转笔暂停记录](research/PAUSED.md) · [环境与资产](#引擎和资产) · [备份和恢复](BACKUP.md)

| 从这里开始 | 相关研究 |
|---|---|
| 手如何发力 | [独立卷簧](research/elastic/README.md) · [低层控制与任务规划](HAND_STACK.md) · [卷簧手和原手的转笔对照](research/SPIRAL_SPIN.md) |
| 手如何感知和纠偏 | [传感器设计](SENSORS.md) · [视觉预测与遮挡](research/vision/README.md) · [迟帧与制动](research/ENCODER.md) |
| 手如何完成任务 | [取笔与连续转笔](research/pen/README.md) · [取牌、取币与双手交接](research/skills/README.md) · [筷子](CHOPSTICKS.md) · [近景魔术](MAGIC.md) |

所有专题共用一份 `main`。在项目根目录运行 `python3 research/parallel.py --list` 可查看复核计划，不会启动仿真。下面是历次演示，部分大视频和原始数据只保存在实验机的 `outputs/` 中。

## T800 Pro 已装上两只 Sharpa Wave 01

[**整机与手部同步，含双腕慢放**](outputs/v3/magic/dual_hands.mp4) · [9 秒原速近景](outputs/v3/magic/roundtrip.mp4) · [安装、动作与验证](DUAL.md) · [关节和相机对应表](outputs/v3/magic/dual_rig.json)

左右手都使用各自的原生模型，各 22 路驱动。右手起初捏住硬币，左手用拇指和食指接过，移开约 92 mm 再交回右手。两次换手期间硬币都在头部双眼画面以外。腕部相机和关节回读决定何时放手，受力用于事后核验。以下画面为骨盆固定、正常重力下的接触仿真。

[![左手独立持币，右手已放开](outputs/v3/magic/dual_hands.png)](outputs/v3/magic/dual_hands.mp4)

```bash
./run.sh setup                         # 新环境安装两款 Wave 模型和 Python 依赖
./run.sh setup-t800
./run.sh t800-model --wrists           # 生成带两枚腕部相机的 73 路 MJCF
./run.sh t800-urdf                     # 导出并验证两份整机 URDF
./run.sh t800-view                     # 交互回放，默认双手往返
./run.sh t800-view roundtrip --view wrist-left --once
./run.sh magic-check --dual --photos --media
./run.sh paired-tasks --check          # 双手整机上的七段右手任务
```

`t800-model` 默认生成双灵巧手。原 58 路记录保留以复查旧试验，见[不同模型的任务和入口](T800.md)。

## 头看向别处，手还能确认物体吗

**[转头接币与腕部机位对照](outputs/v3/magic/catch_views.mp4)** · [收指藏币与掌面光束](outputs/v3/magic/blind_views.mp4) · [腕部单目测桌高并取币](outputs/v3/magic/scan_views.mp4) · [传感器、误差和对照试验](WRIST.md)

早期右手试验在 T800 Pro 右腕转接件上安装一枚带质量和碰撞的 RGB 模组。头部转向旁边，右手指尖放币，手臂迎接，手掌转平。原机位需要松两指才能看清币缘。把镜头向掌面移近 17 mm，保持握姿也能复核。在 32 组混合扰动中，低位相机与原机位加两指微调各有 26 次稳定亮币，22 次满足全部动作要求。均为正常重力下的 MuJoCo 仿真。

[![同一收指姿势下，移动光心后的腕部视野](outputs/v3/magic/catch.png)](outputs/v3/magic/catch_views.mp4)

在没有仿真环境的电脑上也可解压[腕部复核工具](outputs/v3/magic/wrist_review.zip)，用三项 Python 依赖核对样例或自己的照片。详见[采集格式](REVIEW.md)。

[近景魔术实验与复现](MAGIC.md) · [开孔盒升牌](outputs/v3/magic/wristrise.mp4) · [两杯两球](outputs/v3/magic/cups.mp4) · [指尖捻动两张弹性牌](outputs/v3/magic/pinch_forces.mp4) · [纸牌摩擦实测方案](FRICTION.md)

## 从桌上取筷到夹放

**[全程 20.59 秒](outputs/v3/standard/forward.mp4)** · [整机、侧面与头部画面](outputs/v3/standard/forward_pose.png) · [桌布形变](outputs/v3/standard/tablecloth.mp4) · [小抛换握](outputs/v3/standard/flick.mp4)

从两根完全放在桌面的筷子开始，先分开、捏起、移到桌沿换握，再短抛调整。夹取方块时，两根筷子向前下方伸出，俯角约 45°。下方的四趟往返是另一次从预握开始的试验。

**[一分钟看懂握筷设计](outputs/v3/standard/story.mp4)** · [连续四次夹放与落桌慢放](outputs/v3/standard/placed.mp4) · [左眼定位与夹力](outputs/v3/standard/roundtrip.mp4) · [低摩擦下的补力对照](outputs/v3/standard/preload.mp4) · [偏转方块的受力对照](outputs/v3/standard/turn.mp4) · [真人示范、力学分析与复现](CHOPSTICKS.md)

众擎 T800 Pro 的右臂搭载 Sharpa Wave 01。下筷由虎口附近、拇指近节和无名指支撑，拇指末节配合食指和中指开合上筷。每次下探前，头部左眼拍一张照片定位方块。在 16.76 秒内，机器人把同一个方块在两个位置之间往返搬运两次，四次抬起的净离桌高度均超过 72 mm。仿真使用正常重力，骨盆固定，起始时筷子已在指间。画面中的力用于分析，控制器没有触觉输入。

[![同一方块连续夹放，右侧显示两根筷子和桌面各自承担的竖直力](outputs/v3/standard/placed.png)](outputs/v3/standard/placed.mp4)

```bash
./run.sh setup                         # 新环境才需要
./run.sh setup-t800                    # 安装固定版本整机模型
./run.sh t800-view lowdrop --view wrist --once
./run.sh magic-check --photos --media  # 重算魔术轨迹，复核腕部照片并解码影片
./run.sh t800-view forward --once      # 从桌上取筷
./run.sh t800-view placed --once       # 桌面回放，可拖动换视角
./run.sh chop-demo --case 19 --policy yaw --view close  # 重新仿真一次补力试验
./run.sh chop-check                    # 重算握姿、控制、接触力，核对实验记录
```

## 其他演示

| 任务 | 视频 | 模型与实验 |
|---|---|---|
| 整机与灵巧手协同 | [六个动作](outputs/v3/t800/T800-Wave.mp4) · [头部双目转笔 100 圈](outputs/v3/t800/head.mp4) | [T800 Pro 装配与视觉控制](T800.md) |
| 扑克牌与硬币 | [标准尺寸 Snap Change](outputs/v3/poker/audience.mp4) · [背面藏牌](outputs/v3/poker/poker.mp4) · [硬币与道具](outputs/v3/tricks/show.mp4) | [换牌、抛接和指背滚币](TRICKS.md) |
| 固定手腕的偏重笔 | [单目连续 1,000 圈](outputs/v3/spin/endurance.mp4) · [遮挡时的成功与失败](outputs/v3/spin/memory.mp4) | [选指、单目预测与遮挡](SPIN.md) |

## 相机闭环与自动选指

**[偏重笔同起点纠偏视频](outputs/v3/sight/example/control.mp4)** · [遮挡预测慢放](outputs/v3/sight/prediction.mp4) · [低耗苹果和球](outputs/v3/economy/comparison.mp4)

[视觉估计与闭环控制](VISION.md)给出四机位、色环与纵纹的设计。固定手腕的 512 次配对仿真里，单目 25 fps 加预测通过 497 次，头部与侧面双目通过 502 次，两路近腕加头部 RGB-D 通过 499 次。先看[机位与色标图](outputs/v3/sight/layout.png)，也可下载[等比例色标稿](outputs/v3/sight/pen_12mm.pdf)和[NumPy 推断包](outputs/v3/sight/camera-numpy.zip)。

[低耗动作训练](EFFORT.md)不指定周期手指数。苹果自行选用中指、无名指、小指，球选用拇指、中指、小指。相对同样训练但关闭动作成本的策略，共同成功试验中两者的正机械功分别下降 19.4% 和 43.3%。这项指标不能直接换算为电量。苹果固定朝向的通过数从 493 降为 487，另加俯视色点反馈后达到 508，分母均为 512。

```bash
./run.sh sight-demo
./run.sh view apple --economy --once --speed 1
./run.sh view ball --economy --once --speed 1
./run.sh prop apple --economy --camera
./run.sh check-learning
```

## 早期手动分配手指的对照

**[苹果和球的原版与三指版对比](outputs/v3/simple/comparison.mp4)** · [五指转苹果与逐指停用](outputs/v3/five/apple.mp4) · [抛笔时的中指分工](outputs/v3/simple/flip_comparison.mp4)

[三指版原速回放](outputs/v3/simple/in_hand.mp4)保留了手工精简的对照。原版苹果食指全程未触物，拇指主要负责预握与收尾。三指版将这两指旋转阶段的关节行程减少 98%，同样的 256 个扰动初态下通过 249 组。五指版中，每根手指都在十次拨动中出力，分别固定任意一指的预握目标都无法转准两圈。详见[接触与停用实验](IN_HAND.md#哪些手指真的在出力)。

**[偏重笔、球和苹果的原速合集](outputs/v3/in_hand.mp4)** · [同起点苹果视觉收尾对照](outputs/v3/comparison/apple_feedback.mp4) · [模型、实验与复现说明](IN_HAND.md)

标准演示使用固定手腕、正常重力和无专用触觉的固定动作。偏重笔总重 14 g，质心偏移 14 mm。苹果还可以用俯视标记控制最后几次拨动。现有环境可直接运行。

```bash
./run.sh inhand all --usd
./run.sh inhand all --simple --usd
./run.sh view apple --simple --once --speed 1
./run.sh inhand apple --five --usd
./run.sh view apple --five --once --speed 1
./run.sh demo flip --simple --usd
./run.sh view flip --simple --once --speed 0.25
./run.sh weighted --mode joint
./run.sh prop apple --camera --variant controls/apple_yaw.json --yaw-deg 32.7
./run.sh view apple --trial --once --speed 1
```

## 均质笔与抛接

本项目在 Moying5090 上运行右手与一支自由刚体笔的接触仿真。先看 [4 秒原速视频](outputs/wave01_realtime.mp4) 或 [原速与四分之一速对照](outputs/wave01.mp4)。两段动作分别重置手和笔，均使用地球重力。标准视频来自 1 kHz 固定动作的 MuJoCo 轨迹。另有 [500 Hz 端侧模型与固定动作的同初态对照](outputs/edge/control.mp4) 和 [传感器设计与完整试验结果](SENSORS.md)。

## 从现有环境运行

在本目录执行以下命令。物理仿真和端侧训练都能在 CPU 上完成。

```bash
./run.sh demo all
./run.sh edge trial --mode joint --model models/charge_mixed.npz
./run.sh view charge --trial --once --speed 1
./run.sh check
```

去掉 `--trial` 查看标准动作。可将 `charge` 改成 `flip`，使用 `--speed 0.25` 慢放，去掉 `--once` 循环播放。查看器需要图形会话，仿真和检查可以无头运行。无显示器可用 `xvfb-run -a env LIBGL_ALWAYS_SOFTWARE=1 ./run.sh view charge --once --speed 1` 测试。

## 动作和重力

| 标准动作 | 动力学设定与计数 | 复跑记录 |
| --- | --- | --- |
| [指间绕转 Charge](outputs/charge.json) | 手腕固定、手指朝上，手坐标系重力为 (0, 0, −9.81) m/s²。笔轴围绕斜轴做锥形运动 | 1.994 圈，预夹后手指接触时间占 99.29%，最后 500 ms 笔心跨度 0.040 mm |
| [抛笔接回 Flip](outputs/flip.json) | 手掌朝上，局部 +X 向上，重力为 (−9.81, 0, 0) m/s²。计笔轴在 Y–X 平面内的翻转 | 1.000 圈，最高笔心相对手部原点 127.78 mm，最后 500 ms 笔心跨度 0.013 mm |

仿真步长 1 ms。抛接从仿真时刻 183 ms 至 474 ms 无手笔接触。检查脚本逐步验证 220–420 ms 的质心速度差分，加速度为 (−9.81, 0, 0) m/s²。渲染和 USD 导出把掌心向上的试验绕 Y 轴旋转 −90° 重新放进 Z 向上的世界。视频慢放只改变播放时间。

笔为胶囊体，总长 142 mm，直径 12 mm，质量 14 g，默认滑动摩擦系数 0.70。没有空气阻力或桌面。起始时已将笔置于指间或掌面上方，初速度为零。重置后只有手的关节位置目标随时间变化。笔有独立六自由度，没有焊接、运动学跟随或外部推力。高保真碰撞网格来自厂家。额外设定包括接触求解参数、笔的接触优先级和根据 URDF 设定的关节力矩上限，见 [hand.py](scripts/hand.py)。未做真实笔材质和执行器标定。

绕转用笔轴在正交基 `(sin(0.42), 0, cos(0.42))` 和 `(0, −1, 0)` 上的投影计算方位角，解包后相对预夹结束累计。两圈表示笔端绕行两周，不代表笔在空中端对端翻了两次。两项均检查圈数误差小于 0.06 圈、运动窗口投影长度大于 0.08、笔与手最大穿透小于 2 mm、URDF 关节速度和厂商软限位及侧摆查表约束、末 500 ms 手指接触超过 95% 和笔心跨度小于 4 mm。绕转还要求运动段手指接触超过 90%，抛接要求笔心最高超过 100 mm。判据只用于仿真回归。

## 引擎和资产

- 从 [Sharpa Wave 01 官方仓库](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/8007f8aba499373bf6cae0e5c2d8fd10148cae36/wave_01) 固定版本取用 `assets/sharpa/wave_01`，读取高保真右手 MJCF 和 USD，以右手 URDF 核对 22 个转动关节及限值。脚本不修改厂商文件。笔是本项目的额外刚体。
- MuJoCo 3.10.0 负责接触调试、轨迹搜索和批量训练。现有的 Isaac Sim 6.3.0 容器负责原生 USD、PhysX 与 Omniverse 验证。当前不依赖 ROS 或 Gazebo，未额外安装这两套系统。
- [原生 PhysX 场景](outputs/isaac/scene.usda) 在 1 kHz 下运行 600 步，食指将笔顶起 [10.11 mm](outputs/isaac/probe.json)。[直接迁移测试](outputs/isaac/transfer.json) 把同一套 MuJoCo 绕转指令按关节名映射到原生 PhysX，1.755 s 时笔已滑落，约 0.46 圈。需要独立标定接触、驱动与惯量。当前的完整转笔成功记录仅来自 MuJoCo。
- 在 Omniverse 中可打开 [Charge 回放](outputs/charge_replay.usdc) 和 [Flip 回放](outputs/flip_replay.usdc)。这两份文件记录 200 Hz 刚体变换，移除了动态刚体求解，便于逐帧看运动。请保留它们与 `assets/sharpa` 的相对位置。
- 代码没有真机接口。手腕姿态、笔的放置、力矩上限、摩擦、碰撞顺应性及位置伺服均为仿真假设。不要将输出指令直接发送至实物。

## 复现和扩展

现有本机环境已配置。新工作区需要 Git、Python 3.14 和 venv。Isaac 部分另需本机已有的 NVIDIA 容器运行环境、镜像和 setfacl，视频另需 FFmpeg、Noto Sans CJK、DejaVu Sans Mono 和能运行 Cycles 的 GPU。以下各组可按需执行。

```bash
./run.sh setup                         # 项目内 .venv 与固定版本资产
./run.sh setup --train --studio        # 另配 sklearn 和独立的 Python 3.11 / bpy 4.5.4
./run.sh demo all                      # 重新生成标准数据
./run.sh sensors                       # 复跑被动触区、笔端速度与机位几何测试
./run.sh export                        # 导出 USD 回放和离线渲染姿态
./run.sh movie                         # 从标准轨迹重渲两版无声视频
./run.sh isaac probe                   # 启动本机已有镜像，验证抬笔
./run.sh isaac transfer                # 原生重放控制指令，记录跨引擎偏差
```

Isaac 脚本沿用本机已有容器的使用配置，使用 `nvcr.io/nvidia/isaac-sim:6.3.0`，关闭容器网络，仿真在 CPU 上求解，Kit 会使用显卡。脚本只调整项目中容器读写目录的 ACL。运行脚本不会自动停止其他 GPU 服务。

```bash
./run.sh demo charge --adaptive --offset-mm 0.25
./run.sh sweep
./run.sh optimize                     # 可选，重新搜索 500 Hz 固定动作
./run.sh train                        # 可选，重新采集训练样本并拟合模型
./run.sh edge trial --mode joint      # 使用现成权重，无需先训练
./run.sh edge compare --jobs 8        # 配对测试四组条件，每组 512 个初态
./run.sh report                       # 统计成功率与配对区间
./run.sh noise                        # 独立复测混合噪声模型
./run.sh port                         # 生成并核对无框架依赖的 C99 推理包，需要 cc
./run.sh compare-movie                # 生成 500 Hz 同初态对照视频，需要 --studio 环境
./run.sh check                        # 复跑标准和端侧场景，核对已保存证据
```

`--adaptive` 是使用完整笔状态做前向搜索的慢速参考控制器。横向偏移 −1、−0.5、−0.25、−0.1、0、0.1、0.25、0.5、1 mm 的 [36 次小扫描](outputs/sweep.json) 中，固定动作绕转通过 3/9、抛接通过 4/9，完整状态重规划两项均通过 9/9。这项扫描只改变一个变量，没有检验端侧实时性。

`optimize` 会覆盖 [500 Hz 固定动作](controls/robust.npz)，`train` 会覆盖 [消融模型](models/charge.npz) 和 [混合噪声关节模型](models/charge_mixed.npz)。重训后需重新执行对照、报告、噪声复测与 C 导出。只调网络时可用 `train --reuse` 读取同一动作库产生的本地缓存。仿真接触对求解器版本、浮点舍入和驱动模型敏感。

## 数据格式

- 标准输出位于 `outputs/charge.*` 与 `outputs/flip.*`，临时偏移、重规划和端侧单次实验写入 `outputs/trial/`。每个任务的 JSON 为判据汇总，NPZ 保存全关节与笔状态、命令、重力和接触，CSV 保存每步笔位姿、圈数、各指接触点数与最大穿透。位置单位为米，角度为弧度，四元数为 wxyz。
- `qpos[0]` 为初态，`ctrl[i]` 对应从 `qpos[i]` 到 `qpos[i+1]` 的 1 ms 步进，`qvel[i]` 为该步结束时速度。接触和力属于该步的接触求解。指尖触垫、整根手指与掌部接触分别计数。
- [传感器汇总](outputs/sensors.json) 和 [机位报告](outputs/cameras.json) 对应标准轨迹。四路虚拟指侧测力使用原连杆坐标与米制模型，CSV 中法向力为 N，笔端坐标为 mm。[端侧汇总](outputs/edge/summary.json) 对应独立的 500 Hz 控制实验。
