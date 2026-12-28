# 屈曲弹簧能否减少持握发热

这是早期 15 轴线性模型。后续采用[16 轴独立卷簧和换向记忆](research/elastic/README.md)，食指不装弹簧。负载与动作阶段不同，两份结果各自使用对应的原手对照。

[断电与再张开录像](outputs/v4/spring/spring.mp4) · [空手静止姿态](outputs/v4/spring/rest.png) · [断电持物](outputs/v4/spring/cut.png) · [测试记录](outputs/v4/spring/bench.json) · [转笔与抛接](PEN_ADAPT.md)

**有条件地可以。** 在本次 180 g 圆柱的紧握试验中，默认弹簧在相近接触载荷下把稳态关节驱动力矩平方和降了 13.37%。代价是主动张开需要多做功，轻握时还要主动抵消多余的弹力。先把握力降到任务所需的水平，再考虑弹簧，收益更明确。

[![同一物体的断电持握对照](outputs/v4/spring/cut.png)](outputs/v4/spring/spring.mp4)

这是 Moying5090 上的 MuJoCo 接触仿真。研究原型借用了用户提出的自然屈曲思路。英国国家航天中心的 [Orlan 手套馆藏说明](https://www.spacecentre.co.uk/collections/categories/spacesuits-and-clothing/orlan-eva-spacesuit-spare-gloves/)介绍了压力手套和外层结构，本文未据此认定其采用同样的弹簧机构。以下参数均为仿真假设。

## 设计和控制

每只 Wave 01 有 22 个驱动，在其中 15 个屈曲轴并联等效扭簧和附加阻尼。侧摆、拇指对掌等其他轴保留原模型。平衡角取在关节范围内，手指可被外力撑开。断电时把 MuJoCo 的驱动全部禁用，并验证各步驱动力矩严格为零。被动弹簧、关节阻尼、摩擦和接触保留。

| 关节 | 平衡角 rad | 刚度 N·m/rad | 附加阻尼 N·m·s/rad |
|---|---:|---:|---:|
| 拇指腕掌屈伸 | 1.47 | 0.320 | 0.048 |
| 拇指掌指屈伸 | 0.53 | 0.160 | 0.018 |
| 拇指指间 | 1.04 | 0.060 | 0.009 |
| 其余四指掌指屈伸 | 1.36 | 0.240 | 0.027 |
| 近端指间 | 1.50 | 0.092 | 0.012 |
| 远端指间 | 0.92 | 0.033 | 0.005 |

弱档与加强档同时缩放刚度、附加阻尼，分别乘 0.35、1.5。分指方案给无名指和小指用弱档，其余三指用加强档。每个仿真样本只用一套固定机械参数，未在受力时瞬间切换刚度。

根据关节读数和速度估计，附加被动力矩为 $\tau_p=k(q_r-q)-b\dot q$。位置伺服目标改为 $u=\mathrm{clip}(u_0-\alpha\tau_p/K_p)$。$\alpha=1$ 时尝试维持原动作，$\alpha=0$ 时保留全部助力。速度、饱和、接触和摩擦会使补偿不完全。这里使用仿真速度读数，真实设备还要处理编码器微分噪声及延迟。[补偿器](scripts/spring_control.py)只依赖 NumPy。

## 机械文件与验证

| 装配 | URDF | MuJoCo | 关节参数 |
|---|---|---|---|
| 右手 | [URDF](outputs/v4/spring/right.urdf) | [MJCF](outputs/v4/spring/right.xml) | [JSON](outputs/v4/spring/right.json) |
| 左手 | [URDF](outputs/v4/spring/left.urdf) | [MJCF](outputs/v4/spring/left.xml) | [JSON](outputs/v4/spring/left.json) |
| 分指方案 | [右手](outputs/v4/spring/right_split.urdf) · [左手](outputs/v4/spring/left_split.urdf) | [右手](outputs/v4/spring/right_split.xml) · [左手](outputs/v4/spring/left_split.xml) | [右手](outputs/v4/spring/right_split.json) |
| T800 双腕 RGB | [URDF](outputs/v4/spring/dual_rgb.urdf) | [MJCF](outputs/v4/spring/dual_rgb.xml) | [JSON](outputs/v4/spring/dual_rgb.json) |

[URDF 关节定义](https://github.com/ros/urdfdom_headers/blob/master/include/urdf_model/joint.h)和[解析器](https://github.com/ros/urdfdom/blob/master/urdf_parser/src/joint.cpp)中的普通 dynamics 处理阻尼和摩擦。本项目在关节中另加带命名空间的 `astra:spring`，由[转换脚本](scripts/spring_hand.py)读出并写到 [MuJoCo 的 stiffness 和 springref](https://mujoco.readthedocs.io/en/3.10.0/XMLreference.html#body-joint)。直接把这份 URDF 交给本机 MuJoCo 原生读取器时，识别到的弹簧数为 0。需要使用导出的 MJCF 或显式解析扩展。模型通过相对路径引用工作区的厂家网格，厂家文件保持原样。

[加载与力矩校验](outputs/v4/spring/model_checks.json)覆盖左右手、分指方案以及双腕整机。两只独立手各 22 个自由度，整机 73 个自由度和 30 个弹簧。用四个姿态核对原生弹簧力矩与公式，记录的最大差值为零。整机检查只覆盖模型装配和力矩，以下动力学任务使用固定腕的右手。

## 同载荷与同输入的差别

普通圆柱直径 48 mm、长 170 mm、质量 180 g，滑动摩擦系数 0.68。圆柱有自由关节，重力沿手坐标负 Y 轴，模长 9.81 m/s²。0.62 秒完成合指，0.85 至 1.30 秒下移支撑台，1.50 秒开始持握计时，持续 30 秒，最后通电张开。每毫秒积分，每两毫秒更新目标。接触列为各接触点法向力标量之和，包含相互抵消的夹持力。

| 控制与结构 | 稳态总法向力 N | 稳态 Στ² (N·m)² | 张开正机械功 J | 张开后维持 Στ² (N·m)² |
|---|---:|---:|---:|---:|
| 原手 | 73.366 | 1.4248 | 0.355 | 0.0363 |
| 弱弹簧并补偿 | 73.364 | 1.3515 | 0.636 | 0.1102 |
| 默认弹簧并补偿 | 73.358 | 1.2343 | 1.158 | 0.4385 |
| 默认弹簧，保持原指令 | 83.347 | 1.4825 | 1.029 | 0.4056 |
| 原手轻握 | 4.565 | 0.0266 | 0.253 | 0.0350 |
| 默认弹簧轻握并补偿 | 4.626 | 0.0779 | 0.923 | 0.4365 |

同一圆柱上，原手轻握也能通过本次静态保持。默认弹簧在紧握时约节约 0.1905 (N·m)²，在张开维持时多用 0.4023 (N·m)²。仅按这两个稳态和相等电机权重估算，紧握时间占比需超过约 68% 才有净收益。按模拟的完整抓放周期积分，持握 30 秒节省约 5.60 (N·m)²·s，再维持张开约 13.9 秒即可抵消。默认弹簧张开时的弹性势能增加 0.634 J。[计算明细](outputs/v4/spring/split.json)

低增益试验在持握后 350 ms 内将位置误差缩至 10%，同时退出弹簧补偿。默认弹簧的法向力为 17.02 N，稳态 Στ² 为 0.0249，最大位移 3.36 mm。原手同法得到 7.95 N 和 0.0212。载荷不同，不能直接把两项比值称为等握力节电率。

另用固定测力圆柱，给 22 个电机回放完全相同的恒定力矩，持续 5 秒。最后一秒总法向力从原手 85.23 N 变为弱档 88.43 N、默认档 94.08 N、加强档 98.33 N。默认档提高约 10.4%。该量反映接触挤压力，实际能承受的轴向拉力还受摩擦和姿态影响。[同力矩实验](outputs/v4/spring/equal_torque.json)

## 关电以后

空手从同一姿势断电 5 秒，四指的掌指、近端和远端指间平均屈曲角分别从原手的 17°、32°、21° 变为默认弹簧的 70°、82°、49°。真实静止姿态还取决于减速器、腱绳回差、静摩擦和驱动器断电模式。

| 方案 | 180 g 首次位移达到 10 mm | 180 g 首次下落超过 50 mm | 12 秒负载组合通过 | 转笔三次内通过 |
|---|---:|---:|---:|---:|
| 原手 | 0.138 s | 0.305 s | 0/12 | 64/64 |
| 弱档 | 1.070 s | 1.569 s | 1/12 | 61/64 |
| 默认档 | 26.731 s | 30 秒内未发生 | 8/12 | 22/64 |
| 加强档 | 30 秒内未达到 | 30 秒内未发生 | 10/12 | 30/64 |
| 分指 | 29.643 s | 30 秒内未发生 | 5/12 | 61/64 |

保持要求全程距断电时位置小于 10 mm 且无支撑台承托。默认档最大位移 10.35 mm，加强档 7.88 mm。负载组合为 100、180、300、420 g 各配 0.42、0.68、0.86 摩擦系数，每格一个确定性场景。加强档的两次失败都在最低摩擦系数，分别为 300 g 和 420 g。没有统计制造偏差、跌落冲击、外部拉拽或真实温度。断电后重新通电的开指阶段存在指令限幅，掉落或松手后圆柱撞台的接触深度也可能超过 1.3 mm。没有将撞台后的滚动距离当作握持漂移。

[负载记录](outputs/v4/spring/loads.json) · [分指记录](outputs/v4/spring/split.json) · [转笔迁移](outputs/v4/spring/spin.json) · [分指与加强档转笔](outputs/v4/spring/split_spin.json)

转笔在[配重碰撞包围盒修正](scripts/pen_bounds.py)后重跑。各档均用同一个冻结的 `pen_open.npz`，16 对相反配重、16 对混合物性，3 次内 5 圈并停稳。表中弹簧手启用全量补偿。默认弹簧完全沿用原目标只有 5/64，补偿后 22/64。分指方案等载持握的力矩平方和降了 12.75%，同时保留较好的转笔能力。强弹簧能让握持更稳定，增益与转笔成功率之间没有简单的单调关系。

## 转成样机前要测什么

对每一路分别标定力矩常数 $K_t$、传动比 $N$、效率 $\eta$、绕组电阻 $R$ 与驱动器的电流读数。简化的铜耗估计为 $\sum_i R_i[\tau_i/(N_i\eta_iK_{t,i})]^2$。真实发热还与摩擦、保持电流、控制器和散热路径有关。这里的 Στ² 没有按电机型号加权，不能直接读成电流、瓦数或温升。参见 [maxon 力矩常数说明](https://support.maxongroup.com/hc/en-us/articles/360005873794-Motor-constants)与[手持工具的电机发热说明](https://support.maxongroup.com/hc/en-us/articles/360004427413-On-the-heating-of-motors-in-hand-held-tools)。

下一版样机可比较可调预紧、机械脱开和分指固定弹簧。先在带限位和防护的测力夹具上测试断电闭合与手动释放，再测同载荷下的分路电流、温升、静置滑移和无电后是否能解夹。主动张开才能松脱的结构有夹困风险，应保留独立的机械解脱路径。这里没有做真机安全验证。

## 重跑

```bash
./run.sh spring-hand --t800
./run.sh spring-bench
./run.sh spring-load
./run.sh spring-spin
./run.sh spring-split
./run.sh spring-film
```

需先安装 Wave、T800 模型并准备 `models/pen_open.npz`。渲染和视觉对照可使用[复现文档的 EGL 设置](PEN_RUN.md)。
