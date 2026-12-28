# 让优化器自己选用哪些手指

[原动作与低耗动作同步视频](outputs/v3/economy/comparison.mp4) · [苹果预览](outputs/v3/economy/apple_preview.png) · [球体预览](outputs/v3/economy/ball_preview.png) · [逐指停用结果](outputs/v3/economy/roles.json) · [相机预测与控制](VISION.md)

**苹果保留中指、无名指和小指的周期动作。球保留拇指、中指和小指。** 这两组是从五指都能运动的初值搜索得到的。没有写入必须用几根手指或哪些手指必须接触。其余手指仍可参与预握、避让、支撑与收尾。标准回放分别为 2.015 和 2.008 圈。

实验使用固定手腕、正常重力和位置伺服，1 kHz 物理步、500 Hz 指令。物体预置在手上，之后为自由刚体。两个标准动作的运行策略无触觉、无视觉。计算做功与接触只用于优化和离线评价。偏重笔的四次视觉纠偏仍使用食指与中指的既有六关节动作库，本次五指自由选择只用于苹果和球。

## 成本如何定义

[实现](scripts/effort.py)在完整试验上统计 22 个关节，包括预握和停稳。每个时间步使用同一积分区间的执行器广义力矩与实际关节位移。

| 项 | 计算 | 权重 | 目的 |
| --- | --- | ---: | --- |
| 行程 | 所有关节实际角位移绝对值之和，rad | 0.40 | 抑制反复摆动 |
| 正机械功 | 每个关节、每步先取 max(力矩 × 角位移, 0) 再相加，J | 0.35 | 不让一根手指的制动抵消另一根手指的驱动 |
| 持续用力 | 力矩平方 × 时间步长的总和，N²·m²·s | 0.10 | 限制静止时持续顶住物体或其他手指 |
| 周期动作 | 每指一个完整内部周期的目标角总行程为 a，求和 a / (0.25 rad + a) | 0.15 | 使低贡献手指可以退出周期动作，保留一次性调整 |

先除以相应物体原动作的基准值，再按表加权。默认总系数为 0.7，`--penalty 0` 关闭这四项。正机械功和力矩平方积分只能作为仿真负担指标。没有电机效率、减速器、电流、再生制动或电池模型，无法据此承诺实际节电比例。

[轨迹优化器](scripts/effort_train.py)为每个关节搜索预握目标、旋转期静止姿态、正弦和余弦项。静止姿态可在 160 ms 内渐进调整。整指及单关节都可缩小、停用和重新激活。两轮搜索共用同一套任务验收条件，第二轮还重新遍历各指的静止位置。起点是原版五指轨迹，未用手工三指版初始化。优化结果可能是局部最优解。

未通过的试验计任务失败，动作成本用基线值计，避免通过静止或掉落获取低成本。最后以独立验证场景筛选，优先保留接近最高通过数的候选，再检查无传感器的标称回放。训练使用快速接触近似，最终统计逐次重新做[完整物理验收](scripts/fruit.py)。

## 同一起点、同等训练预算

各物体分别做 512 次配对试验，种子 938473。每次位置各轴在 ±1 mm 内扰动，质量在标称的 ±5% 内变化，摩擦系数为 0.74–0.82，初始朝向固定。只对初始相交的摆放重采样。四套策略使用相同扰动。各成本列为全部试验的中位数。

| 物体与方案 | 合格数 / 512 | 正机械功 J | 行程 rad | 力矩平方积分 |
| --- | ---: | ---: | ---: | ---: |
| 苹果原版 | 471 | 12.82 | 164.3 | 1.975 |
| 苹果手工三指版 | 495 | 5.81 | 89.3 | 1.037 |
| 苹果训练，成本关闭 | 493 | 7.04 | 106.2 | 1.266 |
| 苹果训练，成本开启 | 487 | 5.67 | 91.9 | 0.983 |
| 球原版 | 495 | 10.49 | 149.5 | 1.573 |
| 球手工三指版 | 511 | 7.87 | 104.3 | 1.434 |
| 球训练，成本关闭 | 510 | 9.17 | 125.1 | 1.549 |
| 球训练，成本开启 | 512 | 5.20 | 76.6 | 0.972 |

对照组同样可以停用手指，任务损失相同。每个物体的两组都用相同的随机种子、候选生成规则、种群参数、迭代轮数和场景数量。不同优化结果导致最后去重后进入筛选的候选数可以不同。以下降幅仅用两组都合格的配对试验，对比两组均值。

| 加成本相对关闭成本 | 共同合格 | 正机械功 | 行程 | 力矩平方积分 | 成功率差的 95% 配对重采样区间 |
| --- | ---: | ---: | ---: | ---: | --- |
| [苹果](outputs/v3/economy/apple_paired.json) | 468 | −19.4% | −13.5% | −22.2% | −3.71 至 +1.37 个百分点 |
| [球](outputs/v3/economy/ball_paired.json) | 510 | −43.3% | −38.8% | −37.3% | 0 至 +0.98 个百分点 |

相对最初动作，正机械功在双方都成功的样本中分别下降 55.8% 和 50.4%。其中一部分来自重新优化任务本身。苹果的低耗策略比手工版略省正机械功，但行程稍长，合格数也略低。若苹果不装相机且追求固定朝向的成功率，可以沿用[手工版](controls/apple_simple.json)。若可以安装相机，建议优先测试低耗策略配视觉收尾。

验收需要物体留在手内，每轮向目标方向转动，最终两圈的绝对误差小于 0.06 圈，峰值倾角小于 30°，最后 500 ms 中心跨度小于 1 mm、偏航跨度小于 2°，同时通过接触率、关节速度、目标范围以及物体与手指间小于 1 mm 的穿透检查。所有比例都是仿真样本上的结果。

## 静止和避让分别起了什么作用

视频的亮点表示该手指和物体之间的合计法向力大于 0.01 N，横条为从预握开始的累计正机械功。周期指令由内部完整周期的目标变化自动识别，接触由仿真另行记录。

- 苹果拇指在预握、旋转、收尾分别接触 365、49、833 ms。食指全程与苹果零接触。食指从起始张开位保持会转到 1.828 圈，先调整到预握位再保持则仍有 2.015 圈。
- 苹果预握后，分别保持中指、无名指或小指的目标不再变化，最终只有 0.518、1.174 和 0.176 圈。
- 球的食指和无名指都没有直接触球。无名指与中指仍有 319 ms 的指间接触。预握后分别保持拇指、中指或小指，最终只有 0.566、0.057 和 0.766 圈。保持无名指为 1.988 圈。
- 这些测试只改变指定指的目标，允许被动运动，其他指令不变。它们解释的是当前策略，没有证明某根手指在所有策略中都必需。

[苹果标称结果](outputs/v3/economy/apple.json) · [苹果逐毫秒接触转矩](outputs/v3/economy/apple_torque.csv) · [球标称结果](outputs/v3/economy/ball.json) · [球逐毫秒接触转矩](outputs/v3/economy/ball_torque.csv) · [逐指干预详情](outputs/v3/economy/roles.json)

## 加一台相机是否有用

复用[俯视相机收尾](scripts/apple_camera.py)，用两枚色点在图像上的相对方向累积转角，每轮调整下一次拨动量或停下。50 fps、20 ms 延迟，含几何遮挡、1 px 标准差和 3% 漏检。这一路使用模拟投影色点，不同于[转笔实验](VISION.md)中直接处理的 RGB 帧。

| 苹果低耗策略 | 固定动作 | 保留同一策略并加视觉收尾 | 共同留手 |
| --- | ---: | ---: | ---: |
| [固定朝向](outputs/v3/economy/apple_paired_feedback.json) | 487/512 | 508/512 | 512 |
| [随机朝向](outputs/v3/economy/apple_feedback.json) | 141/256 | 243/256 | 256 |

[随机朝向初态](outputs/v3/economy/apple_yaw.json)在 ±180° 内均匀取样。加视觉收尾在这组中救回 103 次，另有 1 次原本通过的试验未通过。正机械功中位数从 5.69 增至 5.89 J。多拨几轮会增加做功，合格率的收益更明显。

## 运行

```bash
./run.sh inhand all --economy --usd
./run.sh view apple --economy --once --speed 1
./run.sh view ball --economy --once --speed 1
./run.sh prop apple --economy --camera --seed 777
./run.sh view apple --trial --once --speed 1
./run.sh check-learning
```

[苹果 USD](outputs/v3/economy/apple_replay.usdc)和[球 USD](outputs/v3/economy/ball_replay.usdc)是 200 Hz 的记录回放。完整物理轨迹保存在 [apple.npz](outputs/v3/economy/apple.npz) 和 [ball.npz](outputs/v3/economy/ball.npz)，包含 1 kHz 广义坐标、关节力矩、指令、接触及穿透量。

下面的命令用已保存的控制参数重跑配对测试和视觉复测。安装过 Blender 渲染依赖后，`./run.sh effort-movie --render` 可重建视频。

```bash
./run.sh effort-eval ball --jobs 12
./run.sh effort-eval apple --jobs 12
./run.sh effort-eval apple --policies original simple economy --yaw --n 256 --seed 835113
./run.sh effort-feedback --jobs 10
```

要从原始控制参数重新搜索，可运行以下命令。输出先放在缓存目录。第一阶段 42 轮、种群参数 32、64 个验证场景，第二阶段 26 轮、种群参数 26、96 个验证场景。验证集各含一条标称场景。

```bash
for item in apple ball
do
  ./run.sh effort-train "$item" --jobs 10 --out .cache/economy/auto
  ./run.sh effort-train "$item" --jobs 10 --penalty 0 --out .cache/economy/zero
  ./run.sh effort-train "$item" --seed 11303 --polish .cache/economy/auto --out .cache/economy/refine --jobs 8 --rounds 26 --population 26 --validation 96
  ./run.sh effort-train "$item" --seed 11303 --polish .cache/economy/zero --out .cache/economy/task --penalty 0 --jobs 8 --rounds 26 --population 26 --validation 96
done
./run.sh prop apple --variant .cache/economy/refine/apple.json
```

发布的[苹果参数](controls/apple_economy.json)和[球参数](controls/ball_economy.json)取自 refine，对应的[苹果对照](controls/apple_task.json)和[球对照](controls/ball_task.json)取自 task。训练记录保存在 [苹果筛选记录](outputs/v3/economy/training/apple_refine.json) 和 [球筛选记录](outputs/v3/economy/training/ball_refine.json) 所在目录。要重新评估不同参数，可以在工作副本里替换对应控制文件并一起重建回放、训练记录和测试数据。
