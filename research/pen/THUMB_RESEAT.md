# 拨笔前，能否用拇指把笔摆回去

2026-12-29 · MuJoCo 3.10.0 · [汇总](../../reports/pen/thumb_reseat/summary.csv) · [固定腕逐场结果](../../reports/pen/thumb_reseat/wrist.csv) · [T800 逐场结果](../../reports/pen/thumb_reseat/body.csv)

**拇指微动能改变支撑位置和笔的横向速度。它能否提高转笔成功率，取决于仿真步长。** 保留候选模型，暂不切换默认控制。下一步优先定位拨动、离指和接回阶段的数值敏感性。

## 最重要的反例

固定腕新样本共 160 对。保持位置内环和决策频率 1 kHz，改变 MuJoCo 物理步长。表内数字是成功场次，分母均为 160。

| 策略 | 1 ms | 0.5 ms | 0.25 ms |
| --- | ---: | ---: | ---: |
| 不调整，按需看，在线选拨笔 | 25 | 50 | 未测 |
| 主动调整，按需看，在线选拨笔 | 40 | 15 | 未测 |
| 不调整，固定每场在 1 ms 选中的拨笔 | 25 | 51 | 29 |
| 固定每场在 1 ms 选中的调整和拨笔 | 40 | 13 | 2 |

[半步长在线复测](../../reports/pen/thumb_reseat/half.csv)中，固定调整再按需看成功 11 场，调整前先看再按需复看也成功 11 场。[固定决策复跑](../../reports/pen/thumb_reseat/replay.csv)冻结上层选择，编码器误差、校准与位置伺服仍随实际运动更新。主动组从 1 ms 改到 0.25 ms，110 ms 时笔心横向位置的逐场绝对差平均为 0.00408 mm，横向速度差平均为 0.052 mm/s。原先的 40 场成功中有 39 场丢失。180–400 ms 的惯性段通过数从 47 降到 3。换动作不能单独解释变化。未确定是哪次接触导致差异，也没有证据说明最小步长已经收敛。

## 1 ms 下的观察代价与动作选择

各格依次列出成功数和总帧数。固定腕复用组与[上轮](THUMB_INSPECT.md)相同，供纵向检查。新组独立留出。T800 复用上轮混合组 64 个种子，提前让头部对准预期手位。各组的绝对成功率不横向合并。

| 策略 | 固定腕复用 160 场 | 固定腕新 160 场 | T800 混合 64 场 |
| --- | ---: | ---: | ---: |
| 不调整，90 ms 按需看 | 27 / 34 | 25 / 33 | 6 / 29 |
| 固定调整 47，90 ms 按需看 | 35 / 123 | 39 / 129 | 20 / 10 |
| 自主调整，完全不用视觉 | 27 / 0 | 32 / 0 | 18 / 0 |
| 自主调整，90 ms 按需看 | 31 / 98 | 40 / 102 | 20 / 4 |
| 自主调整，仅 19 ms 看 | 48 / 160 | 46 / 160 | 19 / 64 |
| 自主调整，19 ms 看，90 ms 按需看 | 45 / 184 | 45 / 184 | 19 / 83 |
| 自主调整，两次都看 | 41 / 320 | 49 / 320 | 18 / 128 |

- **主动调整与保持原位。** 90 ms 按需看时，新组挽回 28、丢失 13，精确配对检验 p=0.0275。复用组挽回 19、丢失 15，p=0.608。T800 挽回 16、丢失 2，p=0.00131。均为探索性双侧检验，未校正多重比较。只在 19 ms 看一次时，固定腕新组保持原位、固定调整、自主调整分别为 23、42、46。尚不能确认自主选择优于好的固定动作。
- **动作改变了什么。** 按需组的新样本在 110 ms 时，笔心相对拇指远节质心的横向距离平均绝对误差由 0.559 降到 0.405 mm，笔心横向速度误差由 11.41 降到 6.64 mm/s。各项均以无扰动、无调整的标称轨迹为参照，非目标函数。30–110 ms 拇指五关节累计绝对运动从 1.49 增至 22.49 mrad。80 个采样步拇指支撑均超过 5 mN。这里只在支撑中调整，未松开重抓。
- **固定腕新组有 114/160 场在 18 个候选中至少有一个成功**，只允许原位三种拨笔时为 46。T800 对应 51/64 和 10/64。事后取优使用真值，不能当成控制器成绩。进一步复用每场按需策略选定的拨笔，只撤掉准备动作，新组成功 27、复用组 38、T800 为 5。复用组再次说明调整可能有害。
- **人形的四帧只统计拨笔前。** 头部从对准位置起步，没有遮挡，不包含转头和接后抬手复核。按需策略 60 场全程未拍，4 场各拍一帧。固定调整与自主调整都成功 20 场，运动检查未过各有 10、2 场，均已计为失败。完全不用视觉也有 18 场成功，不能由此断言四帧具有稳定收益。

## 实验条件和证据

- Astra-hand 起点 90c9093。沿用[位置环误差与触觉](THUMB_PROBE.md)和[拇指尖四项联合判据](THUMB_SPIN.md)。原有训练批次和桌面实验保持暂停。本次为局部策略仿真，未接入织翎跨资源执行，未做真机验证。
- [动作筛选](../../reports/pen/thumb_reseat/grid.csv)使用 5500000–5500031。比较保持原位和 60 个单轴动作。按覆盖不同成功起点选取 47、38、8、4，再从笔偏向 y 正向的 10 个开发起点[补筛双轴动作](../../reports/pen/thumb_reseat/high.csv)，保留 65。具体波形见[动作生成器](../../scripts/thumb_reseat_data.py)。47 在拇指 MCP 侧摆轴给 35 mrad 单周期正弦。调整窗口 30–100 ms，110 ms 拨笔。食指侧向目标相对上轮 5 号拨笔改变 0、−1.8、+1.8 mrad，接法 112。每个动作有独立的标称校准轨迹。
- [固定腕分支](../../reports/pen/thumb_reseat/wrist_choices.csv)为 608 × 18。种子 5100000 起前 288 个开发，后 160 个复用评估。5600000 起 160 个为新组。混合扰动叠加前 13 轴 ±200 µrad 未知起手角和四类编码器误差。速度阻尼仍用真值。视觉来自固定俯视相机。[人形分支](../../reports/pen/thumb_reseat/body_choices.csv)为 192 × 18，开发 5700000–5700127，复测 5400001–5400064。固定骨盆、理想关节反馈，使用头部左眼 RGB 和模拟触觉。两种平台分别训练。人形无编码器偏置试验，未验证跨步长。
- 人形 3456 个分支中有 5 个在 665–953 ms 出现数值警告，训练 4 个，复测 1 个。保留 warning_ms，整场判失败，后续物理结果未知。汇总中各策略均未选中这些分支。人形另检查关节角、速度及身体力矩是否超限。运动检查通过不代表硬件安全。
- [学习程序](../../scripts/thumb_reseat_fit.py)用四折预测估计动作收益。每个选择器含 16 棵深度至多 5 的随机树，通过得 1，未过运动检查或数值失稳扣 1，复看代价为 0.03。是否先拍由试验组指定。29 ms 按触觉、固定腕编码器残差和可选 19 ms 图像选准备动作。89 ms 根据已有证据及六段触觉均值决定是否在 90 ms 拍摄。109 ms 选拨笔。图像假定 10 ms 后可用。没有用笔位真值决策。
- [轻量推理](../../scripts/thumb_reseat.py)读取[固定腕权重](../../controls/thumb_reseat_wrist.npz)和[人形权重](../../controls/thumb_reseat_body.npz)。全分支采集时渲染备选图像，表格按策略实际使用计费。两个按需组另作[固定腕 640 场](../../reports/pen/thumb_reseat/wrist_live.csv)和[人形 128 场](../../reports/pen/thumb_reseat/body_live.csv)在线验证，逐场核对拍摄、准备动作、拨笔和四项判据。其余策略均为相同前缀的离线配对选择。

## 复核与重建

在 Astra-hand 根目录执行。原始分支状态、相机特征留在本机。最后一条带目录参数的命令用于更新归档与模型，日常检查使用不带参数的版本。

```sh
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=scripts MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/thumb_reseat_stats.py
python -B -m unittest thumb_reseat_test thumb_inspect_test thumb_probe_test thumb_spin_test
D=outputs/reseat/rebuild
mkdir -p "$D"
python scripts/thumb_reseat_data.py "$D"
python scripts/thumb_reseat_data.py "$D" --high
python scripts/thumb_reseat_collect.py "$D" 0 47 38 8 4 65
python scripts/thumb_reseat_fit.py "$D"
python scripts/thumb_reseat_body.py "$D/body"
python scripts/thumb_reseat_fit.py "$D/body" --body
python scripts/thumb_reseat_live.py "$D"
python scripts/thumb_reseat_live.py "$D/body"
python scripts/thumb_reseat_live.py "$D" --half
python scripts/thumb_reseat_replay.py "$D"
python scripts/thumb_reseat_stats.py "$D"
```
