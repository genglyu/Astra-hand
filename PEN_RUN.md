# 复现固定腕转笔与抛接

[转笔结果](PEN_ADAPT.md) · [传感与估计](PEN_SENSING.md) · [抛接](PEN_THROW.md) · [简化弹簧](SPRING.md) · [本地影片目录](outputs/v4/index.html) · [校验摘要](reports/vision/v4.json)

这里有三种不同的检查。第一种仅凭保存的图像和关节角重建动作，几秒内即可核对推理。第二种从已有权重重新进行物理仿真。第三种在已有完整记录上重算统计并核对影片。它们回答不同的问题，传感器回放不会产生新的独立测试样本。所有命令从仓库根目录运行。

## 1　只检查端侧推理

仓库随附两个 Python 和 NumPy 样例。有可用的 Python 和 NumPy 时可直接运行，当前版本不连接硬件。

```bash
(cd deploy/pen_edge && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B pen_runtime.py --repeats 1)
(cd deploy/pen_vision && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B vision_runtime.py)
```

已建项目虚拟环境也可用下列入口。

```bash
./run.sh pen-runtime --repeats 1
./run.sh vision-runtime
```

[基本转笔](deploy/pen_edge/README.md)包含 12 段传感器记录，每轮 1,680 个目标，每个目标持续 2 ms。[扩展推理](deploy/pen_vision/README.md)覆盖 6 段早期探测转笔、2 组连续再起转、2 组低抛、2 组落手后纠偏、4 组连续抛接和 2 组联合物性估计。此次两套回放均与各自参考指令逐项一致，最大绝对误差 0 rad。误差比较要用同一套导出物。参考指令只能用于事后核对。

相机以 RGB 顺序提供 480 × 360 的 8 位图像，实际数组形状为 `(360, 480, 3)`。关节角为 22 个弧度值，排列及时间戳分别见 [基本接口](deploy/pen_edge/interface.json) 和 [扩展接口](deploy/pen_vision/interface.json)。固定腕转笔与掌心抛接各有自己的固定标定位。缺帧要传缺测，重试同一支笔时保留估计，更换笔时清除。端侧样例未包含相机驱动、电机总线、硬件保护或真实延迟标定。

[适用直径 12 mm 的 A4 色环套纸](reports/vision/pen_12mm.pdf)来自 `scripts/pen_template.py`。用系统 Python 和 Cairo 可重新生成。打印选择实际尺寸，贴纸会改变接触与质量分布。

```bash
./run.sh pen-template --dense --diameter 12 --out reports/vision/pen_12mm.pdf
```

## 2　重做物理实验

### 环境

初次设置会联网安装依赖和模型资源。`setup` 固定 Sharpa Wave 01 的版本，`setup-t800` 供弹簧阶段的 T800 几何检查使用。只运行转笔与抛接时可省略 `setup-t800`。本次检查使用 MuJoCo 3.10.0、NumPy 2.5.5、CPU PyTorch 2.12.1。项目依赖见 [requirements.txt](requirements.txt)，额外训练依赖单独装入 `.cache/adapt/cpu`。

```bash
./run.sh setup
./run.sh setup-t800
./run.sh pen-train deps
./run.sh pen-train check
.venv/bin/python scripts/pen_bounds.py
```

最后一条核对改变内部配重后的双端接触。当前 6 种姿态 × 7 种布局 × 2 个模板共 84 例，对照逐支重新编译的模型，最大广义位置差为 4.44 × 10⁻¹⁶。它是碰撞包围盒回归检查，不能替代整轮仿真。[源码](scripts/pen_bounds.py)

在安装 Mesa EGL 的 Linux 机器上可以显式选择软件渲染。录制时的渲染器、驱动、时间步和浮点库会影响视觉闭环。改变环境可能改变少量边界样本，需记录新结果。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
```

### 使用现有权重

[批处理脚本](scripts/pen_evaluate.sh)把协议、记录和媒体写入 `outputs/v4/`。Git 仅随附演示索引，完整轨迹、影片和中间数组由本地运行生成。变更模型或仿真器后使用新工作目录保留旧记录，部分试验会检查协议哈希并复用现有缓存。以下分段命令按依赖顺序排列，全部阶段也可以一次运行 `./run.sh pen-evaluate all`。制作影片需要 FFmpeg 与中文字体。

```bash
./run.sh pen-evaluate spin
./run.sh pen-evaluate repeat
./run.sh pen-evaluate sense
./run.sh pen-evaluate toss
./run.sh pen-evaluate field
./run.sh pen-evaluate spring
./run.sh pen-evaluate verify
./run.sh pen-evaluate movies
```

| 阶段 | 主要内容 | 对照位置 |
|---|---|---|
| `spin` | 每轮可重新放笔、清空记忆、互换历史、预夹与指缝变化 | [test](outputs/v4/pen/test/metrics.json)、[early](outputs/v4/pen/early/metrics.json) |
| `repeat` | 一次放笔转三轮、连续二十圈、未知笔物性 | [retry](outputs/v4/pen/retry/metrics.json)、[steady](outputs/v4/pen/steady/metrics.json)、[unknown](outputs/v4/pen/unknown/metrics.json) |
| `sense` | 运动、受力和抛物线的离线辨识 | [传感研究](PEN_SENSING.md) |
| `toss` | 抛起、接稳、五次回位、延迟及落手后纠偏 | [series](outputs/v4/pen/series/metrics.json)、[forecast](outputs/v4/pen/series/forecast.json) |
| `field` | 组合扰动、遮挡、传感器消融和二十次抛接 | [field](outputs/v4/pen/field/metrics.json)、[channels](outputs/v4/pen/channels/metrics.json) |
| `spring` | 简化关节弹簧的断电保持与转笔迁移 | [弹簧实验](SPRING.md) |
| `verify` | 从记录重新生成动作、复算部分物理轨迹、配对统计、刷新部署文件 | [物理复核](outputs/v4/pen/crosscheck.json)、[差值与区间](outputs/v4/pen/contrasts.json) |
| `movies` | 用既有记录和同模型重放制作十段演示 | [离线索引](outputs/v4/index.html) |

`verify` 会更新 `deploy/pen_edge` 和 `deploy/pen_vision` 等导出物。仅需检查现有输出时可用下一节的只读核对脚本。若要重新训练，先在另一份干净工作树准备环境再用 `./run.sh pen-train all`。训练会替换对应的 `models/` 权重，[训练脚本](scripts/pen_train.sh)还提供分阶段入口。

## 3　复核既有影片和统计

准备好上述记录与影片、FFmpeg、ffprobe 后，执行以下命令。它只读取既有 V4 实验目录，写入精简的 `reports/vision/v4.json`。

```bash
PYTHONPATH=scripts .venv/bin/python research/vision/check_v4.py
```

- 检查 480 条再起转记录，共 1,440 轮。重新生成初次和再起转的指令，核对每轮哈希，按两种记忆条件重算累计结果。
- 对照三种转笔视频的源行，核对二十圈、落手后纠偏、连续五抛和连续二十抛的录像来源，复核低抛位置和断电期间的驱动力矩。解码十段 MP4 并记录文件哈希。视频编码器或元数据差异会改变文件哈希。
- 保留记忆的 240 次放笔来自 120 个镜像场景。累计通过 **190 → 216 → 222**，三轮全部通过 123 次。±14 mm 组 48 对、96 次放笔对应 **83 → 95 → 95**，三轮全部通过 65 次。索引中的录像展示选定样例，不能据此推算成功率。

更多单目预测、遮挡、反配重与停止许可实验单独放在 [research/vision](research/vision/README.md)。它们使用独立训练和验证记录，不改写以上 V4 输出。
