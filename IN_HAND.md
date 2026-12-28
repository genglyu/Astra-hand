# Wave 01 手内旋转与无触觉控制

要让优化器自行决定手指分工，可直接看[低耗训练与逐指复测](EFFORT.md)。偏重笔的纯相机预测、四个机位和 512 组闭环验证见[视觉实验](VISION.md)。下文保留早期的手工分工、关节策略和触觉对照。

[三指与原动作对比](outputs/v3/simple/comparison.mp4) · [五指版苹果](outputs/v3/five/apple.mp4) · [偏重笔、球和苹果](outputs/v3/in_hand.mp4) · [比较苹果的两种收尾方式](outputs/v3/comparison/apple_feedback.mp4) · [查看曝光对照](outputs/v3/shutter.png)

**第一版可以先不装触觉传感器。** 偏重笔优先用握位工装和关节编码器。球可以先用固定动作。苹果形物体每次摆放的方向如果有变化，建议加一台俯视相机，用两个颜色不同的标记估计转角，按剩余角度决定多拨几次。

这些是 Moying5090 上的 MuJoCo 仿真结果。视频中的三段标准动作都使用固定关节目标序列，手腕固定，底层保留关节位置伺服。模型里没有触觉传感器。画面中的接触记录、曲线和转角取自事后评估。物体由外部预先放好，初速度为零，松手后仅受物理求解器控制。未实现从桌面抓取、掉落后拾回或机器人实机运行。

## 哪些手指真的在出力

先看 [原动作与三指版同步对照](outputs/v3/simple/comparison.mp4) 或 [对照图](outputs/v3/simple/comparison.png)。橙色是原动作，青色是三指版。两侧从相同初态出发。圆点跟踪末节指骨中心，底部的接触指示来自该手指所有指节的物体接触力。横条表示拨动阶段该手指各关节实际转过的绝对角度之和，包含往返行程。数值在停稳阶段冻结。行程不能直接换算成电耗。

**原版苹果的食指全程没有碰到苹果。拇指在抓稳和收尾时参与支撑，旋转时几乎一直离开。** [逐指记录](outputs/v3/roles.json)采用 1 kHz 物理步，同一指各接触点的法向力合计大于 0.01 N 计入接触时间。该阈值只用于离线统计。

| 原版苹果 | 预握 600 ms | 旋转 4,200 ms | 停稳 860 ms | 旋转时绕竖直轴的净角冲量，mN·m·s |
| --- | ---: | ---: | ---: | ---: |
| 拇指 | 374 ms | 44 ms | 829 ms | −0.12 |
| 食指 | 0 | 0 | 0 | 0 |
| 中指 | 0 | 1,608 ms | 0 | +19.43 |
| 无名指 | 207 ms | 651 ms | 770 ms | +12.76 |
| 小指 | 293 ms | 2,023 ms | 858 ms | −12.22 |
| 掌面 | 489 ms | 4,019 ms | 819 ms | −19.89 |

[测量脚本](scripts/roles.py)逐接触点读取三维力和力矩，换算到物体质心，沿竖直方向投影并积分。所有接触合成的六维力和力矩与 MuJoCo 的外力记录交叉核对。[苹果](outputs/v3/apple_torque.csv)和[球](outputs/v3/ball_torque.csv)都提供逐毫秒转矩。中指和无名指给苹果主要的正向角冲量，小指在不同阶段既推也制动。净值为负的手指也能帮助稳定物体。仅凭接触时长或净转矩不能判断一根手指能否移除。

保持其他指令不变，只将单指的伺服目标保持在指定位置，接触仍能带动关节。原版苹果做了以下对照。

- 食指从起始张开位保持，最后 2.001 圈，通过验收。若先预握再保持，食指会挡住中指和拇指，最后 1.714 圈。两指都保持在预握位时虽然有 1.981 圈，手指之间的最大穿透达 1.52 mm，超过 1 mm 上限。
- 拇指从起始位保持，只转了 0.600 圈。预握后才保持时有 2.021 圈，但会发生超限的手指碰撞。这说明应保留抓稳和让开的动作。
- 预握后分别停中指、无名指或小指，最后只有 0.254、0.218 和 −0.191 圈。这些数据只描述当前策略，不代表换一套策略也必须用这三指。

**三指版**去掉了两根手指重复的摆动。食指在预握阶段避让一次，随后保持目标。[苹果控制](controls/apple_simple.json)让拇指在抓稳后松开、收尾时回来，持续拨动的是中指、无名指、小指。[球控制](controls/ball_simple.json)让无名指退让后回位，由拇指、中指、小指持续拨动。原版球的拇指在 3,360 ms 旋转时间里接触了 1,125 ms，贡献 +53.06 mN·m·s 的净角冲量。原版球的食指虽然从未触球，却和中指碰了 403 ms。新版消除了这段干涉。

| 演示 | 调整的两指 | 两指行程，原版 → 三指版 | 全手行程降幅 | 结果 | 记录 |
| --- | --- | ---: | ---: | ---: | --- |
| [苹果](outputs/v3/simple/apple.mp4) | 拇指、食指 | 4,280.5° → 85.7° | 46.4% | 2.018 圈 | [数据](outputs/v3/simple/apple.json) · [转矩](outputs/v3/simple/apple_torque.csv) · [USD](outputs/v3/simple/apple_replay.usdc) |
| [球](outputs/v3/simple/ball.mp4) | 食指、无名指 | 2,684.9° → 97.3° | 31.1% | 1.993 圈 | [数据](outputs/v3/simple/ball.json) · [转矩](outputs/v3/simple/ball_torque.csv) · [USD](outputs/v3/simple/ball_replay.usdc) |

三指版对其余三指的周期系数重新做了优化。以下成功率比较的是完整控制方案。单指作用看上面的保持试验。两套策略共享随机初态和后文的两圈验收条件。

| 测试条件 | 原版 | 三指版 |
| --- | ---: | ---: |
| 固定方向，扰动位置、质量和摩擦，苹果 | 236/256 | [249/256](outputs/v3/simple/apple_bench.json) |
| 同样扰动，球 | 253/256 | [256/256](outputs/v3/simple/ball_bench.json) |
| 苹果另加随机初始朝向，盲操 | 110/256 | [127/256](outputs/v3/simple/apple_orientation.json) |
| 同一批随机朝向，加双标记视觉 | 218/256 | [236/256](outputs/v3/simple/apple_camera_orientation.json) |

另一批 512 个随机朝向在选定三指版系数后复测，盲操通过 [260/512](outputs/v3/simple/holdout/apple_orientation.json)，加 50 fps 视觉收尾通过 [472/512](outputs/v3/simple/holdout/apple_camera_orientation.json)。两种方式都留手 508 次。视觉主要改善转角精度。这批里视觉补救 212 例，没有损失原先通过的案例。上表的 256 组中则有 1 例原本通过、加视觉后失败。用于决策的是带噪声和遮挡的二维双标记仿真，尚未验证无标记水果的识别。

### 五指协作转苹果

[原速与慢放](outputs/v3/five/apple.mp4) · [逐指停用结果图](outputs/v3/five/roles.png) · [关节目标](controls/apple_five.json) · [轨迹摘要](outputs/v3/five/apple.json) · [USD](outputs/v3/five/apple_replay.usdc)

这套动作和原版使用同一只手、同一物体、同一初始姿态与相同的重力、质量、摩擦。改变的是预握时各关节的目标姿势和 44 个周期系数。优化时通过仿真接触力筛选动作，回放和验收时模型内没有触觉传感器。标准场景转了 2.007 圈，积分竖直角速度为 2.010 圈。关节速度、目标限位、物体与手指穿透量均通过原判据。

[按指节记录](outputs/v3/five/apple_links.npz)显示，食指的接触全部来自末节。拇指有 612 ms 靠近节支撑，242 ms 靠根部支撑，末节没有接触。原版也主要靠拇指根部支撑，预握 374 ms 和收尾 829 ms 都在根部。仅观察指尖很容易漏掉这些接触。

每次只把一根手指的目标固定在第 600 ms 开始前的最后一个值，其余 4 指的命令逐步不变。预握轨迹保持一致。这会同时改变直接接触和手指之间的相互作用，不能将少转的圈数解释成该指单独提供的转角。

| 手指 | 旋转 4.2 s 内接触 | 10 次拨动中出力次数 | 正向 / 反向角冲量，mN·m·s | 固定该指目标后的圈数 |
| --- | ---: | ---: | ---: | ---: |
| 拇指 | 854 ms | 10 | +5.99 / −8.96 | 1.586 |
| 食指 | 979 ms | 10 | +24.76 / −6.91 | 0.965 |
| 中指 | 1,642 ms | 10 | +43.87 / −39.24 | 0.435 |
| 无名指 | 455 ms | 10 | +13.58 / −6.06 | 1.167 |
| 小指 | 1,464 ms | 10 | +39.75 / −7.46 | 0.489 |

接触时长采用 0.01 N 门槛。每个 420 ms 周期中，单指法向力超过 0.1 N 的时间累计至少 11 ms，才计为该指在这次拨动中出力。这里是五指轮流接触，最短的一次也有 28 ms。视频的编号跟随末节，实心表示该指正在受力，连线末端是最大法向力接触点的投影，包含被遮挡的接触点。第五次拨动以四分之一速重播。角冲量来自[逐毫秒转矩](outputs/v3/five/apple_torque.csv)，拇指有明显的正反向作用。

**复现动作优先用三指版，研究五指分工时看五指版。** 固定朝向并扰动位置、质量和摩擦，五指版留手 241/256，转准两圈 [163/256](outputs/v3/five/apple_bench.json)，其中 150 组的五指在每次拨动中也均达到出力门槛。相同条件下，三指版转准 249/256。另加随机朝向后，五指版盲操通过 [74/256](outputs/v3/five/apple_orientation.json)，沿用双标记视觉收尾通过 [92/256](outputs/v3/five/apple_camera_orientation.json)，留手从 225 降至 207。视觉收尾能修正部分角度误差，无法单独保证抓稳。上述指标均限于这套刚体仿真。

### 抛接和转笔

[抛接并排慢放](outputs/v3/simple/flip_comparison.mp4) · [精简版抛接数据](outputs/v3/simple/flip.json) · [USD](outputs/v3/simple/flip_replay.usdc)

均质笔和偏重笔的绕转都只改变食指和中指的目标。预夹后单独保持其中一指，两个任务都无法通过。抛接分成三个阶段，前 140 ms 放稳，140 到 295 ms 起抛，随后准备接回。原版抛接的拇指目标固定，食指和中指的起抛动作、无名指和小指的接回动作分别停用都会失败。中指有 17 ms 几何接触记录，其中法向力大于 0.01 N 的 10 ms 全在起抛阶段。

精简版只取消中指在 295 ms 之后的收拢动作。标准初态下，笔的逐步位置差小于 10⁻¹² m，姿态差小于 10⁻⁸°。中指行程由 148.6° 降到 26.2°，全手由 609.9° 降到 487.4°。横向偏移在 ±1 mm 内按 0.025 mm 步长取 81 个位置，两个固定动作通过相同的 37 个位置。若同时取消食指的接回动作，则只有 24 个通过。偏移结果仅是这条网格上的对照，不能当作实物成功率。详见[记录的 pens 分组](outputs/v3/roles.json)。

### 手指对照复现

```bash
./run.sh demo all
./run.sh inhand all --usd
./run.sh inhand all --simple --usd
./run.sh inhand apple --five --usd
./run.sh demo flip --simple --usd
./run.sh view apple --five --once --speed 1
./run.sh view flip --simple --once --speed 0.25
./run.sh view apple --simple --once --speed 1
./run.sh prop apple --freeze index --before-grip
./run.sh roles --jobs 10
./run.sh bench props --five
./run.sh bench orientation --five
./run.sh bench orientation --five --camera
./run.sh bench props --simple
./run.sh bench orientation --simple
./run.sh bench orientation --simple --camera
./run.sh bench orientation --simple --n 512 --seed 93841 --out outputs/v3/simple/holdout
./run.sh bench orientation --simple --n 512 --seed 93841 --out outputs/v3/simple/holdout --camera
```

可以用 `./run.sh prop apple --five --freeze index` 固定五指版食指的预握目标，或用 `./run.sh prop apple --freeze thumb --before-grip` 让原版拇指保持在初始位置。单独的 `prop` 试验保存在 `outputs/trial/`，失败的保持试验返回非零状态。需要重新渲染时，在装好下文所述 Blender 环境后运行 `./run.sh inhand-movie --simple`。若原版和新版帧都在缓存里，用 `./run.sh finger-compare --compose` 合成对比。缺少缓存时直接运行 `./run.sh finger-compare`。抛接对比另用 `./run.sh finger-compare --toss`，五指版在运行 `roles` 之后用 `./run.sh five-movie`。追加优化可用 `./run.sh refine apple --five` 或 `./run.sh refine ball --simple`。结果保存在 `.cache/refine/`，需要根据完整物理复测选取。

## 直接运行

在已配置的项目目录中执行以下命令。新机器先按 [安装说明](README.md) 获取固定版本的 Wave 01 官方资产。

```bash
./run.sh inhand all --usd
./run.sh view apple --once --speed 1
./run.sh weighted --mode joint
./run.sh view weighted --trial --once --speed 1
./run.sh prop apple --yaw-deg 32.7 --camera --variant controls/apple_yaw.json
./run.sh view apple --trial --once --speed 1
./run.sh check
```

`inhand` 也可以只选 `weighted`、`ball` 或 `apple`。标准结果存到 `outputs/v3/`，自定义 `weighted` 和 `prop` 单次试验写入 `outputs/trial/`。单次试验未通过判据时仍会保存轨迹并返回非零退出码。查看器默认循环播放，可用鼠标改变视角。USD 文件以 200 Hz 记录姿态，必须保留与 `assets/sharpa` 的目录关系。它们供 Omniverse 回放，物理结果来自 MuJoCo。

| 标准演示 | 物体设定 | 最终角度 | 最后 500 ms 中心跨度 | 记录 |
| --- | --- | ---: | ---: | --- |
| [偏重笔](outputs/v3/weighted.mp4) | 长 142 mm，直径 12 mm，14 g | 2.001 圈 | 0.251 mm | [数据](outputs/v3/weighted.json) · [慢放](outputs/v3/weighted_slow.mp4) · [USD](outputs/v3/weighted_replay.usdc) |
| [球](outputs/v3/ball.mp4) | 直径 68 mm，84 g | 2.003 圈 | 0.439 mm | [数据](outputs/v3/ball.json) · [USD](outputs/v3/ball_replay.usdc) |
| [苹果](outputs/v3/apple.mp4) | 上宽下窄、五瓣轮廓，116 g | 2.013 圈 | 0.069 mm | [数据](outputs/v3/apple.json) · [USD](outputs/v3/apple_replay.usdc) |

物理步长 1 ms，关节目标每 2 ms 更新一次。标准笔的重力向量为 (0, 0, −9.81) m/s²。球和苹果掌心朝上，手模型的 +X 是竖直方向，重力为 (−9.81, 0, 0) m/s²。输出时整体绕 Y 旋转 −90° 放入 Z 向上的世界。没有微重力、隐藏支撑、焊接、物体驱动器或人工附加转矩。

## 偏重笔的结构与握位

[物理模型](scripts/hand.py) 把总质量分成均匀分布的 10 g 和固定在笔内的 4 g 圆柱。圆柱长 16 mm，半径 3.2 mm，中心位于轴向 +49 mm，参与质量和惯量计算，不单独碰撞。笔的质心偏移为 49 × 4 / 14 = 14 mm。外部胶囊碰撞形状保持不变。视频里金色长段表示配重所在区间，黑边白环表示质心，细白线表示几何中心。

[正反配重对照](outputs/v3/balance.json) 中，同一组关节指令在两种配重方向下按原几何中心夹持都会掉笔。让夹持位置向重端移动 14 mm 后，正向和反向分别达到 2.001 和 1.995 圈。实现方式只是在重置时让笔沿轴反向平移，运行中不调整物体状态。假定已知配重方向和质心，实际装配前需要找平衡点并标记。摄像头从静止外形无法直接看到隐藏配重。

```bash
./run.sh weighted --insert-mm -49
./run.sh weighted --insert-mm 49 --no-compensation
./run.sh weighted --mode vision25 --axial-error-mm 0.5
./run.sh bench placement
```

第二条是故意保留的掉笔对照。`--insert-mm` 可在 −57 到 +57 间变化，零表示把 4 g 放在中央。均质笔仍使用原来的 `./run.sh demo charge`。数值改变后不能保证原动作继续成功。[25 个轴向误差点](outputs/v3/placement.json) 从 −3 到 +3 mm，步长 0.25 mm，固定动作、关节反馈、100 fps 视觉分别通过 6、9、14 个点。扫描中存在不连续的成功点，不能据此给出工装公差保证。

## 无触觉条件下怎样选反馈

[512 组独立配对试验](outputs/v3/weighted_bench.json) 共用同一批初始误差。保持质量比例和质心不变，总质量在 13–15 g 间变化，滑动摩擦系数在 0.65–0.75 间变化。重置位置沿手坐标 XYZ 分别扰动 ±0.4、±1、±0.6 mm，绕 Y 和 Z 的旋转向量分量各扰动 ±0.009 rad。结果只覆盖这一组误差分布。笔的验收沿用 [Charge 判据](README.md)，测量笔轴围绕斜轴绕行的圈数。

| 上层策略 | 命令行模式 | 通过 / 512 | 通过率 |
| --- | --- | ---: | ---: |
| 固定时序 | `blind` | 406 | 79.3% |
| 仅关节编码器 | `joint` | 486 | 94.9% |
| 编码器和四路接触开关 | `binary` | 489 | 95.5% |
| 仅视觉，25 fps | `vision25` | 488 | 95.3% |
| 仅视觉，50 fps | `vision50` | 484 | 94.5% |
| 仅视觉，100 fps | `vision` | 490 | 95.7% |
| 关节和 100 fps 视觉 | `fusion` | 491 | 95.9% |

关节反馈相对固定动作救回 91 例，也丢掉 11 例。再加接触开关相对仅关节反馈多通过 16 例、少通过 13 例，净增 3 例。现有证据支持先使用关节反馈，保留触觉接口。试验不能推算人类转笔依赖触觉的比例。

[偏重笔模型](models/weighted.npz) 在 2,048 个训练初态上生成候选动作的未来代价。[训练器](scripts/weight_train.py) 在离线评分阶段使用笔状态，运行时[策略](scripts/weighted.py)只在 460、740、920、1100 ms 作四次决策，每次选择十段指令中的一段。关节输入为食指和中指六个关节的八帧历史，最近一次读数有 4 ms 延迟。接触开关取两指的侧面各两处，将带噪读数以 0.2 N 为阈值二值化。其余策略在没有指侧传感器的模型上测试。

[仅关节的 C99 包](outputs/v3/charge-weighted-c99.zip) 有 9,064 个网络参数，网络与归一化数据共 37,792 字节，动作表和索引另占 139,144 字节。[一致性检查](outputs/v3/port-weighted.json) 已对照 Python 核验 4,096 次决策和 12,930 组目标。性能计时是本机 CPU 的单次选择，未计入传感、通信和执行器延迟。没有在端侧芯片上测时。

## 帧率、曝光和运动模糊

上表的[合成相机](scripts/marker_camera.py)使用 1280 × 960 针孔投影，焦距 2,200 像素，沿用 [B 机位](outputs/cameras.json)。两端标记距几何中心各 63 mm。手的可视网格用于遮挡检测。像素坐标叠加 1 像素标准差的噪声，单个标记独立漏检概率 3%。各帧率单独训练，决策只看最近 80 ms 中已到达的标记坐标和可见位，采集到可使用至少间隔 10 ms。

[模拟彩色图像复测](outputs/v3/rgb_bench.json) 从 512 组中随机选出相同的 64 组，用 [MuJoCo 离屏渲染和颜色阈值](scripts/rgb_camera.py)代替合成坐标。灰色笔身两侧各有一条蓝色或黄色标记带。提取色块中心时不访问几何体 ID、分割掩码或真实姿态。用独立的标准动作录像预先标定每个相位的色块中心偏差。0.2 ms、8 ms 两档曝光分别积分 2、8 次采样。25 fps 短曝光下，未标定时通过 62/64，定位误差第 95 百分位为 11.0 像素，标定后为 3.1 像素。标定后的 25 和 100 fps、两档曝光都通过 63/64。

[同一瞬间的曝光对比图](outputs/v3/shutter.png) 用 64 次子采样放大显示拖影。蓝环速度约 6,078 像素/秒，0.2 ms 和 8 ms 内分别移动 1.2 和 44.1 像素。若目标是将最快时拖影控制在约 1 像素，本机位可先试约 0.16 ms 曝光，配合充足照明。帧率决定何时收到新图像，曝光时间决定单帧中有多少拖影。

这里使用固定机位、亮度归一化、清洁背景和全局快门，未模拟真实光子噪声、杂色背景、相机抖动或滚动快门。大色块能在模糊中保留可用的中心信息。实拍前不能断言低帧率相机一定足够，尤其是外观没有标记的笔和更快的抛接动作。

## 球与苹果的掌内拨动

[球](controls/ball.json)和[苹果](controls/apple.json)各保存 44 个系数，每个关节一对正弦、余弦系数。先用 600 ms 放稳并收拢手指，每次拨动 420 ms，球重复 8 次，苹果重复 10 次，结束后保持 860 ms。球是实心球模型。苹果形物体由[参数曲面](scripts/shape.py)生成，接触和惯量使用该曲面的凸包，质心沿果轴偏约 2.06 mm。渲染用更细的曲面，凹窝、果梗与叶片只影响外观。模型没有果肉变形、表皮损伤或真实苹果的内部密度分布。

圈数来自物体局部 +Y 方向在掌面上的方位角，相对收拢结束时解包累计。完整三维旋转另按角速度沿竖直方向的分量积分核查。该积分与投影角在物体倾斜时有差异。标准球与苹果分别积分出 2.0004 和 2.0000 圈。指尖可暂时离开，只要其他手指或掌面能接住物体。

[判据](scripts/fruit.py)把留手与转准分开。留手要求从开始拨动起中心最大偏移小于 25 mm，拨动阶段手部有接触的时间超过 96%，末 500 ms 超过 98%。两圈验收还检查累计误差小于 0.06 圈、每次拨动净转角为正、倾斜小于 30°、末 500 ms 中心跨度小于 1 mm 和角度跨度小于 2°、手内与手物穿透分别小于 1 mm、关节速度与厂商指令限位。模拟接触力只能作相对比较，不能用来判定水果不会受损。

固定起始方向时，每个坐标独立扰动 ±1 mm，质量和惯量同倍率扰动 ±5%，滑动摩擦系数从 0.74 到 0.82 采样。苹果额外做了绕竖直轴 −180° 到 +180° 的随机摆放，果梗初始朝上。所有评估场景在开始前检查物体和手的重叠，冲突时只重新采样位置，保留重量、摩擦和朝向。各列用相同试验条件，控制策略看不到这些抽样参数。

| 试验 | 留手 | 通过完整两圈验收 |
| --- | ---: | ---: |
| [球，固定动作](outputs/v3/ball_bench.json) | 256/256 | 253/256 |
| [苹果，固定起始朝向](outputs/v3/apple_bench.json) | 254/256 | 236/256 |
| [苹果，随机朝向，原动作](outputs/v3/apple_orientation.json) | 251/256 | 110/256 |
| [同一批，原动作加视觉](outputs/v3/apple_camera_orientation.json) | 248/256 | 218/256 |
| [同一批，随机朝向训练的动作](outputs/v3/apple_variant_orientation.json) | 253/256 | 114/256 |
| [同一批，新动作加视觉](outputs/v3/apple_variant_camera_orientation.json) | 251/256 | 238/256 |
| [新样本复测，新动作盲操](outputs/v3/holdout/apple_variant_orientation.json) | 502/512 | 222/512 |
| [新样本复测，新动作加视觉](outputs/v3/holdout/apple_variant_camera_orientation.json) | 497/512 | 458/512 |

[视觉收尾](scripts/apple_camera.py)使用顶部两个彩色标记的模拟二维投影。俯视相机为 50 fps，延迟 20 ms，加入 1 像素标准差的定位误差、每个标记 3% 的独立漏检和手部几何遮挡。策略读两点连线的方向，估计累计转角，从第 7 次完整拨动后开始选择继续、调整下一次幅度或停止，最多 15 次。持续丢失标记时回退到按次数停止。苹果分支没有运行图像分割，也没有推断无标记水果的姿态。

[并排视频](outputs/v3/comparison/apple_feedback.mp4)选取 256 组原动作测试中的第 5 组，演示视觉如何救回一次少转。按[同一初始条件](outputs/v3/comparison/setup.json)复算，前 4.8 s 完全相同。左侧停在 1.698 圈，右侧追加两次拨动，最后一次幅度为 71%，最终 2.016 圈。左侧在额外时间继续仿真保持动作。固定动作也画出了标记以方便观察，但没有读取标记。画面是斜视观察视角，控制用俯视投影。完整成功率见上表，仍有因打滑、回转、倾斜过大或掉落而失败的情况。

## 复现实验

以下命令从保存的轨迹和模型重复评估。批量结果默认写入 `outputs/v3/`。另跑少量样本时可给 `bench` 增加 `--n 16 --out outputs/trial/test`，避免覆盖正式结果。彩色图像测试使用 EGL，需要可用的图形驱动。

```bash
./run.sh bench weighted
./run.sh rgb-bench --n 64
./run.sh shutter
./run.sh port --weighted
./run.sh bench props
./run.sh bench orientation
./run.sh bench orientation --camera
./run.sh bench orientation --variant controls/apple_yaw.json
./run.sh bench orientation --variant controls/apple_yaw.json --camera
./run.sh bench orientation --variant controls/apple_yaw.json --n 512 --seed 93841 --out outputs/v3/holdout
./run.sh bench orientation --variant controls/apple_yaw.json --n 512 --seed 93841 --out outputs/v3/holdout --camera
```

- 需要重训偏重笔时用 `./run.sh setup --train` 和 `./run.sh weight-train --jobs 9`，重用标签可加 `--reuse`。权重更新后重新执行对应的基准和 C99 导出，校验脚本会核对文件摘要。
- 从现有周期动作继续优化可用 `./run.sh refine apple --yaw --seed 4213 --rounds 36 --population 26`。输出到 `.cache/refine/`，避免覆盖标准版本。自定义 JSON 可通过 `prop` 或 `bench` 的 `--variant` 参数加载。保存的[随机朝向方案](controls/apple_yaw.json)适合与视觉配合，在[固定朝向盲操](outputs/v3/apple_variant_bench.json)中通过 208/256，故默认保留原动作。
- 视频重制需要 `./run.sh setup --studio`、FFmpeg 和 Noto CJK 字体。先执行 `./run.sh inhand all`，然后 `./run.sh inhand-movie`。完成随机朝向的原动作与视觉试验后，可执行 `./run.sh apple-pair`。默认使用 OptiX，无可用 GPU 时加环境变量 `DEVICE=CPU`。原视频无需安装 Blender 即可观看。
- 记录中的 `qpos[0]` 是初态，随后每行对应一个物理步。前 22 列为手部关节，后三个位置分量和 wxyz 四元数描述物体几何坐标系。`com_m` 是偏重笔实际质心。`normal_n` 在球和苹果中为按掌、拇、食、中、无名、小指求和的物体法向接触力，用于评估。偏重笔的无触觉试验中该数组有零列。专用开关试验另存 `switch_bits`。
