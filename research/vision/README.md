# 固定腕转笔的短时预判

这项研究只允许一台标定单目、带噪关节角、控制时钟和刚发出的关节目标。物体参数、真值姿态、接触、关节力矩、仿真关节速度及试验结果只用于离线监督和评分。已有策略及 `models/turn_sense.npz` 冻结。新估计器放在本目录，单独评测。实验不改原有 V5 记录或策略。

## 在评测新估计器前确定的方案

- 开发数据由 `scripts/turn_bank.py` 用 `models/training/desk_starts_v2.npz` 重新做固定腕仿真。按 `scene % 5` 分组，2、3、4 训练，1 选模型，0 校准。相同源场景两侧和多次扰动均在同一组。训练时使用带噪投影和缺帧，测试时使用由 RGB 识别的色环。
- 旧的 `outputs/v5/desk` 已有汇总结果。这是回放诊断集，不参与训练、选模型、定阈值。640 次放笔组成 320 个配对场景。分子和分母保留没有转笔段的放笔。1,859 段包含重试，所有时间窗均为同次放笔的重复观测。区间按场景分组重采样，保留配重方向、控制条件和轮次的配对关系。
- 每 20 ms 输出未来 20、40、80 ms 的几何中心和**有方向的**笔轴。当前时刻最多使用 20 ms 前曝光的画面。报告运动段、长缺测、离手和制动的误差，单独统计反向超过 90° 及暂缓判断。未来时刻是否仍在手附近只作事后分层。每轮结束只根据传感器历史判断是否有证据确认五圈并停稳。局部成功和此前整个任务都符合约束分别计分。
- 用相同记录对比原始、连续缺帧、单端缺测、两端颠倒和整段无图像。录制后遮挡只作用于估计器。原动作已经响应过未遮挡图像，这类结果不能证明闭环性能。用原始近景 RGB 额外检查遮掉一侧、只剩条纹、错置色环等情况。笔轴方向和重心符号是两项不同的问题。
- 另用种子 38122647 创建独立的固定腕仿真。以 `pen_protocol.cases` 生成 ±14 mm、混合物性、扩围三组，分别 24、24、12 对。每对同起姿、同噪声、同外观、内部配重相反。每次只放一次，连续三轮，手和笔不重置。比较正常画面、周期性遮到只剩一侧、整段缺测。遮挡施加在图像进入策略之前。控制器保持冻结，每一例仅执行指定策略。单独报告重新仿真与回放结果。

## 开发集生成

在项目根目录、安装好项目依赖、Wave 01 和 CPU 版 PyTorch 后运行。

```bash
export PYTHONPATH=scripts:.cache/adapt/cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p .cache/vision
.venv/bin/python scripts/turn_bank.py --jobs 3 --size 64 --batches 32 \
    --repeat 3 --seed 14291228 --out .cache/vision/wrist.npz
```

## 独立入口

```bash
export PYTHONPATH=scripts:.cache/adapt/cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
.venv/bin/python research/vision/train.py
.venv/bin/python research/vision/closed_loop.py --jobs 2
.venv/bin/python research/vision/evaluate.py closed
.venv/bin/python research/vision/evaluate.py desk
```

`observer.py` 可独立用 NumPy 调用。前两条计算命令互相独立，分别产生新的估计器与新场景原始记录。桌面回放额外需要既有的 `outputs/v5/desk/{samples,results.jsonl,protocol.json}` 和 `outputs/v5/forecast`。可用 `scripts/hand_evaluate.sh desk` 和 `scripts/hand_evaluate.sh forecast` 在空的 V5 输出目录生成这两组原始记录。

## 固定判据

估计器每次读无名指、小指的 9 个角度、4 ms 前的自身指令和一份可缺失的两端投影。首帧目标取当前角度。门控要求色环几何拟合和投影方向均可信。禁止把端点交换作为补救。朝向不明的帧整帧缺测。已知手的朝向和指法给出固定的正半空间先验，未覆盖笔在手中掉头再抓等任务。

三个预测时距分别估计轴向误差和中心误差的尺度。在校准组用场景加权的误差与尺度比值第 90 百分位调整宽度。以预计角度宽度不超过 20°、位置宽度不超过 15 mm、末次可信曝光距今不超过 260 ms 作为可用区间。真实覆盖率要另外实测。覆盖不足或超出手部区域的失败同样统计。

表中将冻结观察器、新观察器、二者同时同意三个停止规则并列。三者共享仅用角度和目标差分的保留门。新观察器额外要求末帧曝光年龄不超过 160 ms，整段至少 8 帧可用，预测相位、半径、末段支撑均通过后再应用校准阈值。校准中一次误批的代价取 24 次正确批准。停止许可只在一整轮结束后给出，每次放笔只取最早的许可。全程判定使用获准时刻以前的记录，后续强制重试结果不影响该次停机。
