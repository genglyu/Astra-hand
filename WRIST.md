# 近景操作中的腕部视觉

[研究总览](research/README.md) · [双手安装与指令](DUAL.md) · [接币过程](MAGIC.md#硬币如何留在右掌) · [离线图像复核](REVIEW.md)

头部看不到硬币时，腕部相机可以确认放手前的夹持和落掌后的状态。接币时，手臂按预定动作迎接。照片只能确认几个关键时刻，不能说明控制器在飞行中一直追踪硬币。

## 机位和遮挡

[相机参数](scripts/wrist_profile.py)和[模型安装](scripts/wrist_sensor.py)使用手掌坐标系，长度单位为毫米。图像为 640 × 400，垂直视场为 58°。原光心为 `(47, -24, -7)`，低位为 `(30, -24, -7)`，两者相差 17 mm。原机位需要松开两指才能重新看到币缘，低位可在维持握姿时从指缝观察。

| 要判断什么 | 复核依据 | 实验机上的记录 |
|---|---|---|
| 移动相机能否减少手指遮挡 | [机位和支架间隙](scripts/wrist_mount.py) | [机位扫描](outputs/v3/magic/mount_sweep.json) |
| 松指复核与原地复核的动作代价和失败原因 | [原机位](scripts/catch_trials.py) · [低位](scripts/low_trials.py) | [原机位明细](outputs/v3/magic/catch_trials.json) · [低位明细](outputs/v3/magic/low_trials.json) |
| 腕部轮廓残缺时还有哪些证据 | [掌面遮光模型](scripts/palm_optics.py) | [遮挡与三路光束](outputs/v3/magic/blind_views.mp4) |
| 单目如何从桌面起手 | [取牌取币与交接](research/skills/README.md) | [移动腕部产生视差](outputs/v3/magic/scan_views.mp4) |

比较机位时分别统计实际持稳、视觉确认和整场合规。对外观相似的接币失败，要区分物体滑落、照片不足和动作超限。掌面遮光属于额外传感器，单独列组。转笔时的腕部运动核验见[固定腕判据](research/pen/WRIST.md)。
