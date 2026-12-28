# 近景魔术与指尖操作

[**双灵巧手，真交接和假交接**](outputs/v3/magic/dual_hands.mp4) · [同一枚硬币连续传两次](outputs/v3/magic/roundtrip.mp4) · [装配与控制细节](DUAL.md)

[![左手交回硬币之前，双腕同时观察，测量到四指共同接触](outputs/v3/magic/return_wrist.png)](outputs/v3/magic/dual_hands.mp4)

[**转头接币，两种机位对照**](outputs/v3/magic/catch_views.mp4) · [开孔盒升牌](outputs/v3/magic/wristrise.mp4) · [两杯两球](outputs/v3/magic/cups.mp4) · [带指甲和裸指取币](outputs/v3/magic/pickup_views.mp4) · [弹性牌对捻](outputs/v3/magic/pinch_forces.mp4)

[![头偏向另一侧，与收拢右手同时拍到的腕部照片](outputs/v3/magic/catch_body.png)](outputs/v3/magic/catch_views.mp4)

## 先看哪个动作

| 想检验的能力 | 演示 | 能看到的证据 |
|---|---|---|
| 左手接过再送回 | [两次交接](outputs/v3/magic/roundtrip.mp4) | 两只手各 22 个驱动，左右手仅用拇指和食指。四指共同接触 210 和 230.5 ms |
| 头部看不到物体时继续操作 | [转头接币](outputs/v3/magic/catch_views.mp4) | 头部偏转、七轴右臂迎接、实际采样时刻和掌面倾角 |
| 手指也挡住镜头 | [松两指与对射光束](outputs/v3/magic/blind_views.mp4) | 两张残缺轮廓被拒绝，或切换为仅检查三路遮光量 |
| 随机桌面进入指夹起姿 | [单手牌与币](reports/skills/entry.mp4) · [低抓力推币与再定位](reports/skills/recovery.mp4) · [配对试验与失败记录](research/skills/README.md) | 先定位桌沿，再拖动 0.20 mm 弹性单牌或双指推币。完全松手后转腕夹取，试提并持稳 |
| 桌面取币后直接交给左手 | [完整过程](reports/skills/handoff.mp4) · [实测记录](research/skills/README.md#从桌面接入双手交接) | 从右手夹面换成左手夹边，核对腕部照片和关节读数后松手，四指连续共夹 463 ms |
| 桌面取币与三次连续交接 | [实速 28.84 秒](reports/skills/continuation.mp4) · [接续复核](research/skills/README.md#随机首组的三次连续交接) · [标称制动对照](reports/skills/closure.png) | 随机首组同一枚币先交左手，再回传到原演示的右手起姿，接着由左手夹边带走 91.74 mm |
| 核对随机初态的成败 | [转腕与闭合制动](reports/skills/follow.mp4) · [逐组结果](reports/skills/outcomes.png) · [末次松手后的图像与接触](reports/skills/separation.png) · [分段评分](research/skills/README.md#新初态的三次连续交接) | 独立 32 组均取到硬币，17 组回到原右手起姿，8 组连续完成三次交接并通过全程评分 |
| 从桌面开始 | [单目扫描取币](outputs/v3/magic/scan_views.mp4) | 腕部平移形成视差，估计桌面高度后调整取币位置 |
| 捏住两张牌并捻动 | [侧面](outputs/v3/magic/pinch_side.png) · [受力慢放](outputs/v3/magic/pinch_forces.mp4) | 仅拇指、食指指腹接触，区分牌间滑动和指腹打滑 |
| 一手握盒、拇指升牌 | [正反同步](outputs/v3/magic/rise_both.mp4) · [腕部反馈](outputs/v3/magic/wristrise.mp4) | 背面开窗能看到拇指怎样推牌和回收 |
| 杯球中的换握与揭示 | [完整动作](outputs/v3/magic/cups.mp4) · [相机记录](outputs/v3/magic/cups_camera.png) | 套杯、完全放手、向下换握、同时提起两杯 |

往返、左右手单次交接及左右手假交接共五段，均采用 73 路双 Wave 整机。[双手版说明](DUAL.md)列出传感、位姿与执行器顺序。

早期右手实验使用众擎 [T800 Pro 串联模型](https://github.com/engineai-robotics/engineai_robotics_description/tree/c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e/t800pro/t800pro_43dof)，保留原厂左手，右腕通过假设的 72 mm 转接件搭载 [Sharpa Wave 01](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/8007f8aba499373bf6cae0e5c2d8fd10148cae36/wave_01)。骨盆固定，58 个执行器，右手占 22 个。捻牌另用固定掌根的 Wave，便于隔离纸牌摩擦。重力大小均为 9.81 m/s²，固定手实验在掌坐标内旋转重力方向，渲染时整套场景一起变换。

这些是 **MuJoCo 接触仿真**。没有对实物发指令，也没有测得实物成功率。位置伺服和手臂轨迹经过设计，视觉在指定时刻允许、拒绝或调整下一段指令。没有用稠密触觉作为运行输入，接触力和物体真值用于离线评分。关节、相机延迟、皮肤和材料参数仍需台架标定。控制器读 MuJoCo 相机的 RGB 像素，外部观察画面由 Cycles 按同一物理轨迹渲染。低频展示视频不代表相机送入控制器的帧率。

## 硬币如何留在右掌

动作借鉴[法式落币教程](https://howcast.com/videos/499441-how-to-do-the-french-drop-coin-tricks/)及[法式落币的握法与落点](https://www.magicianmasterclass.com/post/how-to-vanish-a-coin)。起始已有一枚直径 28 mm、厚 2.1 mm、质量 7.5 g 的倒角硬币夹在拇指和食指之间。左手靠近掩护，右指放开，硬币自由落入右掌，左手收拢再亮空。模型里只有一枚自由硬币，左手没有碰它。这里没有评价某个观众角度的穿帮程度。

[原机位](outputs/v3/magic/catchdrop.mp4)在收指后调节中指和无名指，恢复腕部视线。[低位机位](outputs/v3/magic/lowdrop.mp4)直接从指缝下方观察。两者标称离手约 121 ms，落差 82.47 mm。1.08 到 3.38 秒间，逐毫秒把币缘 192 个顶点投到两只头部相机，2,301 次都完全出框。转移和复核期间头部均无硬币图像。接币时右臂动作由事先拟定的指令产生，腕部照片负责确认释放前后状态，并不在飞行中连续制导。

在 32 个混合扰动下，两种机位各有 26 次稳定亮币，其中 22 次满足全部预设要求。4 次落差超过 85 mm，仍按未通过计。另有稳定但未被相机确认和未稳住的情况。控制器保持握姿也可能出于缺少证据，不能把所有未张掌都归为掉币。详见[光路、误差、机械功和失败明细](WRIST.md)、[单目离线检查说明](REVIEW.md)和[独立样例包](outputs/v3/magic/wrist_review.zip)。

## 指甲改变取币方法

[取币对照](outputs/v3/magic/pickups.png) · [仿真腕部照片](outputs/v3/magic/pickup_camera.png) · [扫描测高](outputs/v3/magic/scan.png)

- **带甲**。五片[仿指甲](scripts/nails.py)有质量和碰撞，标称外伸 1.6 mm，边厚 0.3 mm，合计 0.861 g。从桌面中央的平放硬币开始，两片指甲沿直径夹币缘。标称[动作](outputs/v3/magic/nailpick.mp4)净抬起 69.83 mm，平移 82.18 mm，落点误差 0.143 mm。取起后只核对“跟手移动”和“留在桌上”两个假设。短时不确定时不宣布成功，等后续两帧支持跟手移动再搬运。
- **裸指**。同一套正面夹边指令去掉甲片，抬升不足 0.02 mm。改为[拇指推至桌沿再捏](outputs/v3/magic/edgepick.mp4)。币心开始距边 20 mm，整币受桌面支撑，滑动 17.02 mm 后外悬约 11.02 mm。拇指抬高 6 mm 让出视野，两帧后重定握点，食指从下、拇指从上夹持，最后抬起 54.89 mm。需要可从侧面接近的桌沿。
- **未知桌高**。让腕部相机横移约 73.54 mm，在 60、370、700 ms 取样。已知硬币外形和水平桌面法向，用关节回读计算三个时刻的相机几何，共同拟合币心与桌高。标称桌面提高 1.8 mm，估计提高 1.775 mm。最后落点误差 0.133 mm。整段 3.82 秒双眼看不到硬币。

| 配对实验 | 原动作 | 改动后 | 解释 |
|---|---:|---:|---|
| [带甲，桌高已知](outputs/v3/magic/nail_trials.json) | 固定点 4/16 | 腕部定位 16/16 | 水平误差 1 至 6 mm |
| [裸指，桌沿取币](outputs/v3/magic/rim_trials.json) | 固定握点严格通过 2/12 | 抬指 6 mm 再拍、加强推力 12/12 | 只抬 2.6 mm 的 12 组都因遮挡拒绝，较小推力严格通过 8/12 |
| [带甲，桌高变化](outputs/v3/magic/scan_trials.json) | 单帧假定桌高 2/24 | 移动单目 24/24 | 桌高变化 ±0.3 至 ±3 mm，同时有平面偏移 |

带甲试验的扰动对照关闭了抬起后的复核，单独衡量定位对动作的影响。错误桌高的固定策略仅作反例，出现了 10 次手碰桌面。移动相机方案没有碰桌，24 组桌高绝对误差的中位数为 0.041 mm，最大值 0.100 mm。这个精度依赖理想标定、静止硬币和已知几何。

## 两张牌、开孔牌盒和弹性

按 63.5 × 88.9 × 0.20 mm 建模，56 张等厚牌合计 11.2 mm。另有按整副 10 mm 反算的 0.1786 mm 测试。标称单张 1.144 g 是等表观密度推算，弹性模量 3 GPa 为假设。[分段模型](scripts/elastic_card.py)把牌沿长边分成九段，八个无驱动铰链的刚度取 EI 除以段长，其中 I 为宽度乘厚度三次方再除以 12。它只近似沿长边的弯曲，忽略横向翘曲、扭转、层间分离和湿度效应。可参考[纸板抗弯特性](https://www.holmen.com/en/board-and-paper/insights/paper-academy/paperboard-know-how/paperboard-manual/baseboard-physical-properties/bending-stiffness/)和[悬臂梁计算](https://people.eecs.berkeley.edu/~pister/147fa22/Lectures/W4L2.pdf#page=3)。[自重挠度检查](outputs/v3/magic/rise_trials.json)的九段结果为 7.81 mm，线性梁估计 7.76 mm，检验的是数值实现。

**捻牌**。两张牌独立运动。两侧指腹钳形夹住，其他手指和手掌没有碰牌。指令行程 5 mm，牌间相对滑动 3.674 mm。仿真里先将两张牌错开，避免分段接缝对齐导致卡边。用外侧指腹力或关节力矩估计摩擦，详见[测量方案和数据格式](FRICTION.md)与[两页台架操作单](outputs/v3/magic/friction/bench.pdf)。起始已预放两张牌，没有从整副中自行分离两张。

**升牌**。参考[开孔牌盒升牌教程](https://howcast.com/videos/473224-how-to-do-the-rising-card-trick-card-tricks/)。四指托住牌盒，拇指沿背窗推最外一张。55 张静止牌和盒子合成一个自由刚体，活动牌独立碰撞且能弯曲。背面开窗是场景中明确允许的结构，没有弹簧、磁铁、牵引线或牌内驱动。盒子已在手中。腕部相机从窗口读纸张下缘和蓝色盒壁的分界，按已知牌长推算露出高度。

标称牌间系数为 0.40，腕部在 2.17 和 2.25 秒核对，估计露出 34.98 mm。自 2.46 秒起，拇指回程增加 2.75 mm、预载增加 0.738 N。最后牌顶退到盒口内 1.71 mm。动作和观测时序见[记录](outputs/v3/magic/wristrise.json)。下表比较[相同的 20 组变化](outputs/v3/magic/wrist_fixed.json)，覆盖摩擦、牌厚、刚度、指腹和导轨。牌厚作为已知参数输入。

| 回收策略 | 通过 | 22 个右手关节平均绝对机械功 | 拇指对活动牌平均法向冲量 |
|---|---:|---:|---:|
| 固定回程 | 10/20 | 0.270 J | 9.04 N·s |
| 固定增加 3.6 mm、0.95 N | 19/20 | 0.299 J | 10.32 N·s |
| 固定增加 3.6 mm、1.95 N | 20/20 | 0.319 J | 11.56 N·s |
| 根据腕部图像调整 | 20/20 | 0.288 J | 9.76 N·s |

视觉和最强固定回程通过数一样，视觉方案的平均绝对机械功少 9.8%，拇指冲量少 15.6%。机械功是各关节力矩乘角速度的绝对值积分之和，未计电机损耗、静止维持和相机耗电。

## 两杯两球

取[经典杯球教程](https://howcast.com/videos/515133-how-to-do-the-classic-cups-balls-trick-magic-card-flourishes/)中的一次套杯与揭示。[近景](outputs/v3/magic/cups.png) · [整机](outputs/v3/magic/cups_wide.png) · [接触记录](outputs/v3/magic/cups.json)

两个敞口杯各重 20.35 g，高 43 mm，杯口对边 54 mm。两枚同样的红球直径 16 mm，各重 1.1 g。近杯上方一枚、下方预藏一枚。远杯罩住上球后，右手完全放开约 320 ms，下移约 25 mm，用拇指、食指和中指改捏下杯。两杯一起提起 96.04 mm，露出桌上原有的球。手没有碰到桌面或球，末端落位误差 0.146 mm。没有球穿过杯壁，也没有凭空增删道具。

头部先定位两杯，腕部复核提杯与换握，球露出后由腕部和头部先后确认。杯子挡住球期间只知道运动计划，无法通过不透明杯壁确认球还在里面。[平移扰动](outputs/v3/magic/cup_trials.json)对照关闭途中的检查，固定动作通过 5/12，使用起始头部相机定位通过 12/12。

## 在 Moying5090 复现

整包附带程序、指令、主要轨迹、试验结果、输入照片和成片。原厂网格需要按固定版本单独获取。已配置机器可直接从回放开始。新解压环境需要 Git、Python 3.14、venv、FFmpeg、ffprobe 和 Mesa EGL。中文解说片重制还需要 Noto CJK 字体。

```bash
./run.sh setup
./run.sh setup-t800
./run.sh t800-view lowdrop --view wrist --once
./run.sh t800-view catchdrop --view body --once
./run.sh t800-view scanpick --view close --once
./run.sh t800-view wristrise --view wrist --once
./run.sh t800-view cups --view wide --once
./run.sh t800-view pinch --view close --once
./run.sh magic-check --photos --media
```

交互窗口可拖动，空格暂停，需图形桌面。无桌面时直接播放视频或用最后一条命令检查。默认重算 22 条主要动作及控制判断，复核试验条件、统计和保存的输入。附加 `--photos` 会用相同的光栅化器重拍主轨迹上的腕部照片和机位、时序测试，逐像素比较。`--media` 解码视频并校验图片。不同 MuJoCo、Mesa、CPU 和浮点库可能影响严格一致性。参数网格保留记录，默认检查不会重跑所有扰动试验。

重新生成记录会覆盖同名实验文件，建议在独立副本操作。以下是几条独立入口，完整相机实验见[腕部视觉与掌面光路](WRIST.md)。

```bash
./run.sh magic-pinch
./run.sh magic-rise
./run.sh wrist-rise
./run.sh magic-cups
./run.sh nail-coin
./run.sh rim-coin
./run.sh nail-scan
./run.sh wrist-peek --follow
./run.sh wrist-peek --low
```

重制接币影片需要 Blender 的 Python 环境和帧缓存，直接看现有视频或核对物理记录均不需要 Blender。以下使用 CPU，也可在显存足够时把 DEVICE 改为 OPTIX。更改动作或机位后使用 `--force` 清除对应帧的复用。

```bash
./run.sh setup --studio
export DEVICE=CPU
./run.sh magic-render catchdrop body close --spp 24
./run.sh magic-render lowdrop body close --spp 24
./run.sh magic-render lowdrop plate --times 4340 --spp 32
./run.sh magic-movie catchdrop lowdrop
./run.sh catch-movie
```

[轨迹保存与重放校验](scripts/magic_record.py)记录自由体姿态、指令、接触载荷和重叠量。每项主动作的 JSON 给出时间步长、通过条件结果和状态摘要，NPZ 保存全时序数据。桌面接触、指尖力和形变峰值会随接触软硬、时间步长和网格离散变化。实机验证时先独立测量几何、摩擦与相机配准，再决定是否上手测试。
