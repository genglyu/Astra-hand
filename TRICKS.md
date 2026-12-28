# 标准牌 Snap Change 与硬币动作

[花式动作合辑](outputs/v3/tricks/show.mp4) · [观众正面原速](outputs/v3/poker/audience.mp4) · [换牌慢放与背面视角](outputs/v3/poker/poker.mp4) · [搭载在 T800 Pro 上](T800.md)

## 按真人教程重做换牌

参考用户给出的 [Snap Change 示范约 35 秒](https://www.bilibili.com/video/BV1ec411J7ds/?t=35)、[侧面约 41 秒](https://www.bilibili.com/video/BV1ec411J7ds/?t=41)与[食指动作约 63 秒](https://www.bilibili.com/video/BV1ec411J7ds/?t=63)。初始两张牌叠在一起，红桃 A 朝向观众。食指在中指上方，拇指从背面支撑。中指往回卷，食指换接黑桃 7，红桃 A 转入后方，最后夹在拇指与中指之间。仿真止于单手藏牌，没有接回牌堆的收尾。

![从旧版比例到标准牌的对照](outputs/v3/poker/comparison.png)

### 为什么旧版看起来手特别大

旧版牌面只有 40 × 54 mm，约为新版面积的 38.3%。Wave 01 按原厂网格等比例使用。对参考姿态的掌部网格测量，掌宽约 85.14 mm，腕部参考点至中指末端约 204.53 mm。这些是模型包络测量，包含机器人结构。

新版采用 [MPC 标准扑克尺寸](https://www.makeplayingcards.com/design/text-image-classic-poker-oval-bridge-traditional-size.html) 63.5 × 88.9 mm。设每张厚 0.32 mm、重 1.83 g。两张牌都是独立刚体，网格不缩放，画面没有删掉后牌。[比例图](outputs/v3/poker/scale.png)和[测量数据](outputs/v3/poker/scale.json)可复查。

### 藏好了吗

- 固定腕版本从 318 ms 最后一次食指接触红牌，到 345 ms 第一次接触黑牌。正面可见图像从 90% 到 10% 的转变历时约 80 ms。两张牌最长分别有 14.25 和 24.25 ms 没有手指直接接触，期间仍可能发生牌与牌接触。
- 在给定观众机位，旧牌从 524 ms 起全部处于新牌投影内且在其后，保持到 1.88 s。终态两牌法向夹角为 92.26°。从 650 ms 开始，最小轮廓余量约 0.753 mm，最小前后余量约 3.58 mm。[侧面](outputs/v3/poker/side.png)和[背面](outputs/v3/poker/rear.png)保留真实边缘。
- [视线验算](scripts/poker_sight.py)从 650 ms 起每 0.25 ms 检查，包含末帧共 4,921 个时刻。给定约 650 mm 观众距离，沿观众平面两轴各移动 ±82 mm 的正方形仍满足几何遮挡，再增加 1 mm 即出现负余量。这个结论只适用于指定平面与时间段。[视域图](outputs/v3/poker/sight.png) · [逐项结果](outputs/v3/poker/sight.json)
- 物理积分 4 kHz，驱动 500 Hz，标准重力沿局部 −Y。接触模型允许软重叠，几何分离轴检查的最大牌间重叠为 0.142 mm，约为单牌厚度的 44%。法向力记录峰值 46.87 N，指牌与牌间摩擦系数分别设为 1.27 和 0.12。薄牌弯曲、磨损、实际表面和瞬时受力都需要另外验证。[主记录](outputs/v3/poker/poker.json) · [状态与命令](outputs/v3/poker/poker.npz)

### 可靠性取舍

固定腕使用离线搜索的手指命令。初态扰动为牌面内各轴 ±0.20 mm。在[第一批 192 个配对初态](outputs/v3/poker/pairs.json)中，原始、过渡和当前演示动作分别通过 11、21、43 次。使用新随机种子做[另一批 192 次对照](outputs/v3/poker/trade.json)，演示版通过 44 次，较低力版本通过 82 次。后者标称峰值降为 40.01 N，完全隐藏时刻延后至 577 ms。视频选用先完成隐藏的演示版本，另附[较低力命令](controls/poker_gentle.npz)。两者都只适合仿真研究。

## 硬币和圆头舞台道具

[指背滚币](outputs/v3/tricks/walk.mp4)以食指为起点，依次越过中指、无名指到小指，再反向回到食指。去程翻转约 2.97 个半圈，回程约 2.96 个半圈，末端误差 2.40 mm。[相同 128 个位置的优化前后对照](outputs/v3/tricks/walk_pairs.json)从 1 次完整通过增至 83 次。

[硬币抛接](outputs/v3/tricks/toss.mp4)使用 12 g 代币，腾空 272 ms，相对起点上升 111.8 mm，空中翻转 1.011 圈后接回。[圆头舞台道具](outputs/v3/tricks/prop.mp4)为 19 g 钝形道具，腾空 295 ms，翻转 1.008 圈。三段都从已布置的握姿开始，动力学自由演进，未用外力拉回手里。

另一组[小扰动测试](outputs/v3/tricks/robustness.json)每种各 96 次，指背滚币通过 71 次，抛接硬币通过 55 次，圆头道具通过 27 次。这份文件还保留早期小牌和整叠翻牌的历史对照。标准尺寸换牌请看上面的专用评估。

## 复现

```bash
./run.sh setup
./run.sh poker-play
./run.sh poker-scale
./run.sh poker-sight
./run.sh poker-bench --jobs 10
./run.sh poker-trade --jobs 10
./run.sh view poker --once --speed 0.25
./run.sh walk-bench --jobs 10
./run.sh stage-bench --n 96 --jobs 10
./run.sh check-stage
```

重制画面时先运行 `./run.sh setup --studio`，再运行以下命令。合辑使用已有各分段视频。

```bash
./run.sh poker-render --spp 28 --force
./run.sh poker-movie
./run.sh stage-show
```
