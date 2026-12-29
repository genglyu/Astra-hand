# 拇指尖转笔时，什么时候值得看一眼？

2026-12-29 · Wave 01 · MuJoCo 3.10.0 · [逐对实跑](../../reports/pen/thumb_attention/pairs.csv) · [分组结果](../../reports/pen/thumb_attention/second.csv) · [首批及敏感性](../../reports/pen/thumb_attention/summary.csv) · [冻结规则](../../controls/thumb_attention.json)

**在第二批 1,536 对仿真里，局部技能把相机调用从 1,536 次降到 311 次，减少 79.8%。** 每场都看的 C 成功 995 场，按需看的 band 成功 1,003 场。若在意每一次原本能完成的动作，首批的保守规则 guard 有更好的记录。它少看 58.8%，与同批 C 逐场成败一致。换仿真步长或编码器零点后发现了反例。两批使用不同种子，各与本批 C 比较。

后续[编码器漂移实验](THUMB_RELIABLE.md)已验证局部网络对读数可靠性和接笔风险的判断。

## 先决定要不要看，再决定怎么接

沿用[惯性转笔](THUMB_SPIN.md)的预置笔、固定腕、正常重力、拨笔和位置伺服，以及[单帧 C](THUMB_ONCE.md)的橙色像素判别和接法。350 ms 有一次拍摄机会，拍摄时刻由实验固定。让技能从练习里找出关节、时间窗口和决策区间。目前没有学习任意曝光时刻，也没有从书写握姿开始。

1. 每毫秒读一次关节。给局部技能的角度加独立高斯噪声，标准差 50 µrad，再按 100 µrad 取整。这个观测模型不改变 MuJoCo 内部伺服。决策不接收物体位姿、速度、接触、扰动类别、种子、积分步长或评分。
2. [学习器](../../scripts/thumb_attention_fit.py)从拇指五个关节中选出末节 IP，累加 311–350 ms 共 40 个读数。下表用均值表示，边界按[实际整数和](../../scripts/thumb_attention.py)比较。只选一次动作，空档时继续原轨迹。
3. 需要视觉时才请求 620 × 488 RGB，假设延迟 10 ms，图像噪声、遮挡和拒判处理沿用 C。360 ms 前三种接法的目标完全相同。图像不可用时按原动作 0 接笔，照常计分。没有上级在线建议或重复观测。

| IP 均值，单位 mrad | 保守 guard | 三选一 band |
| --- | --- | --- |
| 低于 495.135 或高于 495.345 | 直接用接法 1 | 直接用接法 1 |
| 495.270 至 495.310，含两端 | 拍一帧 | 直接用接法 3 |
| 其余 | 拍一帧 | 拍一帧 |

接法 1 是上次重新搜索的固定接法。接法 3 把原开环动作的四个启动时间推迟 4 ms。技能学的是哪个动作可能从一帧图像中获益。仅读关节时，它没有估计完整笔姿。相同关节读数仍可能对应不同笔姿。

## 首批比较

[开发集](../../reports/pen/thumb_attention/dev.csv)共 2,880 个配对条件，各有接法 1、3 和 C 的完整仿真结果。每组前 320 个用于拟合，后 160 个选规则。对 C 成功且接法 1 失败的样本，搜索五个关节与 10–50 ms 窗口，取包含这些样本的区间，总和两端各外扩 500 µrad。选验证集中没有漏救且省帧最多的组合。另训练深度 2 的分类树 sparse，叶内漏救比例大于 3% 时拍照。纯关节 joint 用一次阈值比较，训练只计接法 1 和 3 结果不同的条件。树的随机种子 10。

首批用 [guard 实跑](../../scripts/thumb_attention_trials.py)。另存[关节窗口和曝光特征](../../reports/pen/thumb_attention/samples.csv)，[每个不同动作](../../reports/pen/thumb_attention/physics.csv)都经织翎执行。未拍照的 guard 结束后，评测端才从同一时刻快照为 C 渲染对照帧。核对 350 ms 状态完全相同后，其他策略可离线复用选中接法的物理结果。帧数按各自策略所需计，不包括评测端为其他策略补的帧。

| 每种策略 1,536 场 | 帧数 | 成功 | 比 C 挽回 | 比 C 丢失 |
| --- | ---: | ---: | ---: | ---: |
| 每场拍一帧 C | 1,536 | 1,002 | 0 | 0 |
| guard | 633 | 1,002 | 0 | 0 |
| sparse | 374 | 988 | 0 | 14 |
| joint | 0 | 984 | 10 | 28 |
| 固定接法 1 | 0 | 879 | 0 | 123 |

guard 覆盖了单帧相对固定接法能挽回的全部 123 场。若在每组内随机分配相同帧数，没拍照就用接法 1，期望成功 977.0 场。计算为每组固定成功数加上该组拍照比例乘以 C 与固定的成功数差，再合计。未观察到损失依然存在抽样误差。假定各场独立，零损失对应这六组等权平均漏救概率的单侧 95% 上界约 0.195%（`1 − 0.05^(1/1536)`）。

## 第二批独立对照

首批后增加 band。只用原开发集在 guard 需要拍照的区间内搜索可以直接用接法 3 的子区间。每 100 µrad 总和评一格，要求六组各自净通过数不降、两段开发集各自净通过数不降、总丢失不超过 3 场，优先减少帧数。冻结后换新种子。[两臂分别重置、请求图像并执行](../../scripts/thumb_attention_pair.py)，共 3,072 次完整运行。检查同对曝光时刻物理状态一致，双方都拍时 RGB 一致，接法相同时完整评分一致。

| 每行 256 对 | C 成功 | band 成功 | band 拍照 | 挽回 / 丢失 |
| --- | ---: | ---: | ---: | ---: |
| 微风，1 ms | 249 | 254 | 39 | 5 / 0 |
| 较强气流，1 ms | 129 | 131 | 69 | 3 / 1 |
| 质量和摩擦，1 ms | 148 | 148 | 138 | 1 / 1 |
| 混合扰动，1 ms | 33 | 34 | 16 | 1 / 0 |
| 微风，0.5 ms | 256 | 256 | 0 | 0 / 0 |
| 较强气流，0.5 ms | 180 | 180 | 49 | 0 / 0 |

- 912 场直接用接法 1，313 场直接用接法 3。跳过图像的 1,225 场中 750 场成功。混合扰动下两边都常失败，省下的帧也包括两种接法都救不回的场次。条件等权是实验选择，不能照搬到真实使用频率。
- 两臂成功率 64.78% 与 65.30%，净差 +0.52 个百分点。10 胜 2 负的双侧精确 McNemar 检验 p = 0.0386，仅描述这次总体配对，未对多次探索校正。没有预设非劣界限，不能推断所有工况无损或已找到最低视觉用量。
- 两次丢失分别是较强气流 1501052 和物性 1502158。IP 总和都是 19,810,900 µrad。band 直接用 3，夹持稳定，但一个笔端只扫过 338.30° 和 335.22°，都低于要求。C 选择 1 并通过。两臂各有 4 场不满足模型限制，均计失败。

## 哪些条件会失效

- 首批额外留出 0.25 ms 的微风与较强气流、1 ms 的初始位姿扰动，各 96 场。C 依次通过 96、78、12，guard 通过 96、77、12。微风 1 ms 下 guard 拍了 256/256 帧，0.5 ms 下却为 0/256。规则有可能利用了解算步长带来的关节响应差异。
- 在首批主测试上回放传感误差。噪声标准差从 50 增至 200 µrad，guard 降至 985 场。给读数加固定 +100 µrad 零偏，降至 889 场。后加的 band 在同批回看分别为正常 1,008、加噪 981、零偏 790 场，不能作为第二批独立复验。偏差仅改变决策端的编码器，未改变内环。单帧自身仍受[相机偏差](THUMB_ONCE.md)影响。
- 同一机构、同一支笔族和固定相机。下一项优先验证零点校准、随机延迟和漂移告警，校准失效时评估回到 C 的代价。可以让本地小模型预测每种接法的失败风险，再与这套整数规则比较。上层目标、平台写入和独立验收保持固定。没有改动通用 22 轴原型，也未把实验候选设为硬件默认值。

## 织翎接入与轻量实现

**接入更新**　当前执行端按[织翎 0.2](https://github.com/genglyu/weftlark-framework/tree/71cff9e6a1cf82ec039d0dae32e5888ee9b1c002)分别声明关节编码器和动作通道。`Inline<22,22>` 取自 Wave 01 模型与本地 C 接口，按原轴序使用 nrad。运行 `cargo test --locked --manifest-path deploy/thumb_gate/Cargo.toml` 核对末轴越界、退出和验收。这里只重测接口，未重跑转笔实验。下文成绩使用实验当时的 0.1 实现，严格复现用本仓 `1e89da9` 和下列框架提交。

[执行端](../../deploy/thumb_gate/src/lib.rs)通过路径依赖使用 [Weftlark Rust 核心 5f39219](https://github.com/genglyu/weftlark-framework/tree/5f392192c3e7ba8af0b7d043858296d0ba70897f)。每次仿真建独立资源，仿真时钟从零开始。固定目标和预算由脚本给出，Python 局部技能持有学习规则和动作，Rust LocalSkill 提议，Resource 检查后唯一提交给同步仿真端。摄像机属于本地技能的可选输入，协议观测流为 22 轴关节读数。每拍一个样本和一个候选，1 ms 控制周期，寿命 2 ms，按模型轴序 wave.0–21，位置单位 nrad，限幅取模型控制范围，步差取冻结动作库的逐轴最大步差，最小为 1 nrad。动作整数化后两臂使用同一版 C，旧浮点结果不并入。

每场 1,150 次提交。只有写入返回值进入 MuJoCo，下一拍确认上个模拟区间。结束后[原验收器](../../scripts/thumb_trials.py)独立核对转角与末段稳定、全程限制、惯性窗口。仿真停止且没有在途命令后报告退出，核对 Verify 结果和 Exit。拒绝、缺证、未交还或评分不一致中止批次。保存逐场判据与提交总数，未存逐拍协议日志。使用基础协议 0.1，未实施可选 Scope、Lock、Learning 版本采纳流程。没有接硬件或测量实时时限。

[轻量 C99 版本](../../deploy/thumb_gate/compact.c)只累加一个关节，保守规则两道边界，band 四道。共用拨笔前缀，仅保存变动的关节目标。[导出与核对](../../scripts/thumb_attention_compact.py)在本机得到状态 100 字节、动作表 9,844 字节，三张完整 int32 表合计 303,600 字节。各分支逐拍 22 轴完全相等，决策与已存正常读数一致。这里不含可执行代码、图像处理、框架、仿真和调用栈。配对实跑用 Python 策略与 Rust 执行端，C99 独立核对，未声称端侧延迟或能耗。

## 复现

从 Astra-hand 根目录运行，基线为 544a3dd，依赖 requirements-train.txt、C99 编译器、Rust 和相邻的 weftlark 仓库。模型初态、气流与物性范围、曝光与像素噪声同[单帧实验](THUMB_ONCE.md)。EGL，RTX 5090。不同解算和渲染环境可能改变结果。主条件顺序同第二批表。各组起始种子为基数加 1,000 倍从零开始的组号，组内递增。开发、首批、第二批基数为 1200000、1300000、1500000。迁移基数 1400000，顺序为强气流、微风、位姿。编码器随机流 [5719, seed] 用于 301–350 ms 拇指，其余为 [5720, seed]，RGB 噪声用 [9321, seed]。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="$PWD/.venv/bin:$PATH"
# 本机工具链
. ../weftlark/build/rust/env
(cd deploy/thumb_gate && cargo test --locked && cargo build --locked --release)
mkdir -p outputs/attention
python scripts/thumb_attention_fit.py reports/pen/thumb_attention outputs/attention/refit.json
cmp controls/thumb_attention.json outputs/attention/refit.json
python scripts/thumb_attention_test.py
python scripts/thumb_attention_compact.py outputs/attention/compact
# 完整重做，另存结果
python scripts/thumb_attention_data.py outputs/attention/new
python scripts/thumb_attention_fit.py outputs/attention/new outputs/attention/new/model.json
cmp controls/thumb_attention.json outputs/attention/new/model.json
python scripts/thumb_attention_trials.py outputs/attention/new
python scripts/thumb_attention_pair.py outputs/attention/new/pairs.csv
python scripts/thumb_attention_stats.py outputs/attention/new
```
