# 松夹后要不要再看一眼

2026-12-30 · Moying5090 · [三路慢放](../../reports/pen/thumb_relook/release.mp4) · [同一时刻的两个反例](../../reports/pen/thumb_relook/evidence.mp4) · [独立确认](../../reports/pen/thumb_relook/confirmation.csv) · [逐对比较](../../reports/pen/thumb_relook/effect.csv) · [交接时的余速](THUMB_HANDOVER.md) · [拇指与食指配合](THUMB_PAIR.md) · [织翎的职责划分](../weftlark/BOUNDARIES.md)

**本次最有用的改变，是让手自己判断何时需要重夹，以及怎样调整拨笔。** 手用首帧、编码器和三处模拟触觉，就能挽回一部分原本会错过的转笔。允许它在松开时再拍一帧，也能挽回一些个例，但在更大一批新起点上，没有增加总成功数。等图会让一部分动作来不及执行。

后续实验追问三件事。若上层只给开始信号，手应该[为什么事取像](THUMB_CUE.md)？若已经重夹成功，下一步是否能[容忍微小速度变化](THUMB_HANDOVER.md)？若两指各自能做修正，能否[直接组合](THUMB_PAIR.md)？

本机 MuJoCo，Wave 01 固定右腕，正常重力。14 g 均匀笔预置在拇指尖，转满一圈后接稳。仍未验证书写握姿绕拇指背的经典动作、自动取笔或真机。沿用[上轮夹稳等待](THUMB_PAUSE.md)和[原惯性转笔判据](THUMB_SPIN.md)。本组没有更改默认策略，也未恢复旧批次。

## 先看独立确认

按相同初态、扰动和模拟回复时间配对。纵向每格都含早停、无效拨出和最终失败。1 和 0.5 ms 共享 2,400 个种子，0.25 ms 是其中前 480 个，不能把三行相加当独立样本。下表四组都先拍一帧，局部调整仍然保留这帧和旧的视觉建议。

| 物理步长 | 上轮按需夹稳 | 局部调整和重夹，不补拍 | 再允许按需补拍 | 可拍时都在松开后 100 ms 补拍 | 按需 / 总是补拍的帧数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 ms | 862/2400 | **1163/2400** | 1155/2400 | 1125/2400 | 481 / 1648 |
| 0.5 ms | 1234/2400 | **1420/2400** | 1404/2400 | 1407/2400 | 507 / 1646 |
| 0.25 ms | 173/480 | **248/480** | 243/480 | 247/480 | 99 / 320 |

- **局部调整加重夹，相对上一轮。** 1 ms 时 35.9% → 48.5%，挽回 403 场、损失 102 场，差值 +12.54 个百分点，95% 区间 [+10.88, +14.21]。0.5 ms 时 51.4% → 59.2%，挽回 281 场、损失 95 场，差值 +7.75 个百分点，区间 [+6.17, +9.25]。这包括没有重夹但改选拨法的贡献。
- **额外补拍，相对局部调整。** 三档步长分别挽回 32、33、5 场，损失 40、49、10 场。差值 −0.33、−0.67、−1.04 个百分点，区间分别为 [−1.04, +0.38]、[−1.42, +0.08]、[−2.71, +0.42]。双侧精确配对检验 p 约 0.410、0.097、0.302。没有预设等效性界限，不能据此断言同样可靠。
- **改变仿真步长。** 前 480 个共同起点上，三档均成功的数量依次为旧策略 71、局部 129、按需补拍 130、总是晚拍 116。另有 131 个局部策略只通过一个步长。详见[交集](../../reports/pen/thumb_relook/overlap.csv)。接触求解差异尚大。

[统计程序](../../scripts/thumb_relook_evidence.py)按起点计算成对差。固定物理步长，按两种环境、四种编码器误差、三种等待区间分成 24 组，各组内有放回抽样 20,000 次，取合计差值的 2.5% 和 97.5% 分位数，随机种子 7448。p 值取结果不同的配对做精确二项检验。主要比较是按需补拍对局部调整，其他多项比较用于解释机制，未做多重校正。

## 手在什么时候做了哪些事

记回复到达、开始退回的时刻为 R。若又夹了一次，第二次退回从 R + 100 ms 开始。将最后一次开始退回记为 S。所有时间按仿真时钟。

| 时刻 | 能用的证据和选择 | 余下责任 |
| --- | --- | --- |
| 20 ms | 按[上一轮共享树](../../reports/pen/thumb_pause/policy.json)判断。预计等候超过 89 ms 就先夹稳，否则原姿拍首帧 | 原姿分支在收到建议且不早于 110 ms 拨出，不进入后面的松夹流程 |
| 170 ms 至 R | 夹持分支拍首帧。利用笔的轮廓质心、无向角和尺度选择初步拨法 | 等待中两侧每拍都要有触觉支撑。回复延迟是合成值 |
| R + 18 ms | 检查最近五拍拇指承载、两侧已经松开。用[局部接触及关节变化](../../scripts/thumb_relook_early.py)和首帧预测，沿原路退回能否达到拨笔姿势 | 仅当首帧角度小于 −0.40° 或 y 小于 243.7 像素，且恢复失败评分大于 0.5，才允许重夹。这一范围来自预试 |
| R + 28 至 R + 100 ms | 需要时食指和中指回到笔两侧，拇指配合调整，末 25 ms 检查夹稳，再退回 | 至多重夹一次，增加 100 ms。重夹失败保留未知 |
| S + 40 ms | [局部模型](../../scripts/thumb_relook_fit.py)使用关节、触觉历史、首帧和原建议，在保持原样、七种食指拨法、八种拇指调整之间选择 | 正常退回时最高动作评分低于 0.4 就在此拍摄，10 ms 后决定。重夹后低于 0.6 则预约 S + 100 ms 拍摄 |
| S + 50 至 S + 120 ms | 早决定时可以叠加一次拇指正弦目标。晚图只允许保留原拨法或改选七种食指侧摆之一 | 图像迟到或缺失就使用仍能执行的局部选择。禁止补写已经过去的拇指动作 |
| S + 120 ms | 最后五拍触觉要求拇指超过 50 mN，食指、中指各低于 20 mN，达到才拨出 | 独立验收仍检查起姿、惯性转动、接稳和全程约束。拨出后保留 1,040 ms |

**哪些是人给的。** 人指定重夹的动作结构、一次修复预算、候选采样时刻和独立验收。先扫 28 个动作，再保留 [16 个选项](../../scripts/thumb_relook_actions.py)。食指修正在拨出后的前 33 ms 覆盖侧摆量，取 −3、−1.5、−0.7、0、+0.7、+1.5、+3 mrad。拇指目标峰值为 16 或 40 mrad。重夹使用[另行搜索的握姿](../../controls/thumb_relook_grasp.json)，拨法从零侧摆增量重新选择。相机没有直接测出三维姿态或角速度。

**哪些来自练习。** [CMA-ES](../../scripts/thumb_relook_grasp.py)用 6 条预试轨迹分三组搜索 20 个关节修正参数，先比较夹稳，再计入恢复。每组两阶段各 96、64 代，每代 16 个候选，随机种子 945 + 组号 + 阶段号。三套轨迹各配三种食指侧摆，选用第 3 套的零侧摆版，覆盖练习和校准的 278、79 次允许重夹的对照。相同前缀分别尝试不同后续动作，物理评分只作训练标签。12 棵深度至多 5 的随机树预测恢复失败，校准时先减少漏判再减少误报。另用 12 棵深度至多 8 的树预测各动作的完整成功减去恢复失败和物理违规各 0.4 的代价。分别校准两类退回的拍摄时刻与阈值，先比较恢复失败、约束失败，再按一次成功抵 50 帧取舍。评分不等于校准过的成功概率。控制器看不到仿真步长、风、真实笔位、接触真值或候选结果。

## 夹稳了、能拨了、转成了，分别统计

下表取局部调整组。[逐环节检查](../../reports/pen/thumb_relook/process.csv)中，错误放行指已实际拨出但独立起姿检查失败，未知指触觉等检查否决后未执行完。物理约束失败可和起姿失败重叠。

| 步长 | 先夹稳 | 决定重夹 | 重夹且恢复通过 | 重夹后完成一圈 | 错误放行，旧 → 新 | 未知，旧 → 新 | 平均实际拨出时刻，旧 → 新 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 ms | 1651 | 191 | 191 | 42 | 115 → 6 | 85 → 4 | 399.3 → 410.9 ms |
| 0.5 ms | 1651 | 179 | 179 | 85 | 110 → 5 | 80 → 6 | 399.9 → 410.3 ms |
| 0.25 ms | 322 | 22 | 22 | 10 | 14 → 2 | 12 → 2 | 395.2 → 402.5 ms |

191、179、22 场重夹对应的旧策略都没有成功。0.5 ms 的 179 场中，旧策略有 74 次否决、105 次起姿不合格。新策略把这些起点全部摆回合格区，仍有 94 场转笔失败。末端姿势相同也可能带有不同余速。[交接试验](THUMB_HANDOVER.md)在同一姿势下只改一个速度分量，检查这项差别。

**增益来自哪一段。** 按[局部策略实际走的分支](../../reports/pen/thumb_relook/pathways.csv)拆开，在 0.5 ms 下，原姿等待的 749 场结果不变。夹稳后未重夹的 1,472 场挽回 196、损失 95，净增 101。重夹的 179 场挽回 85、损失 0，合计净增 186。1 ms 的净增 301 场由普通退回的 259 和重夹的 42 组成。分支由局部策略选择，风险不同，不能据此比较两组难度或把后一组改善全部归因于夹持动作。

剩余错误放行中，1 ms 仅有一次来自夹持分支，种子 6240430 的评分 0.343，笔心偏差 2.064 mm。其他分别为 5、5、2 场，来自没有夹稳等待的直接分支。局部组仍有 3、2、5 场物理约束失败。最终完成的一圈不能追认先前违规。

## 一张图的价值与等图的损失

把每个实际补拍的起点从头再跑两次。一次按时曝光但第 11 ms 才能用，另一次不曝光却等待同样久。控制器只等 10 ms，两次在相同的可行动作中回退，逐场动作和结果一致。其余没补拍的起点沿用已核对的相同分支。这样可以拆开[时间和信息](../../reports/pen/thumb_relook/deadline.csv)。

| 步长 | 立即用局部信息 | 等到同一时刻，没用上图 | 等到同一时刻，用上图 | 等待改变选项 | 图像改变选项 | 图像挽回 / 损失 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 ms | 1163 | 1154 | 1155 | 117 | 270 | 33 / 32 |
| 0.5 ms | 1420 | 1405 | 1404 | 79 | 225 | 31 / 32 |
| 0.25 ms | 248 | 248 | 243 | 5 | 45 | 5 / 10 |

这里等图不推迟预定拨笔。决定较晚会错过拇指调整的开始时刻。0.5 ms 那 160 次重夹后晚拍，原本完成 73 次，同刻无图 58 次，有图 54 次。普通退回的 347 次早拍则从 57 变为 60。两类样本风险不同，不能直接比较绝对成功率。

- [三种策略慢放](../../reports/pen/thumb_relook/release.mp4)用 6230058。旧策略笔心偏 2.41 mm，局部重夹后偏 1.33 mm 但转到 380.30° 未接稳。补拍组在 538 ms 拍摄，558 ms 拨出，356.26° 接稳。同刻无图也选了相同拨法，所以这段演示只能说明整条策略不同。
- [同一时刻的两个反例](../../reports/pen/thumb_relook/evidence.mp4)核对拨出前的位置、速度和命令完全相同。6230376 有图时从 227.34° 变成 358.33°，挽回一次。6230076 从 357.37° 变成 397.43°，丢掉一次。两组均为 1 ms。拍摄、实际使用、换动作、挽回成功是四项不同记录。

## 其他检验

1. **旧样本和第一批新样本。** [上轮 120 场复跑](../../reports/pen/thumb_relook/old_summary.csv)中，旧策略 40、66 场，局部和按需补拍都是 52、82 场。[第一批新起点](../../reports/pen/thumb_relook/rust_summary.csv)每步长 600 场，旧策略 240、310，局部 278、346，按需补拍 283、353。前 240 个用 0.25 ms 重算为 74、118、119。这一小批里补拍带来的正差没有在独立确认重现。
2. **单独改变动作。** [第一批离线分支](../../reports/pen/thumb_relook/test_summary.csv)中，只调整拨法时成功 272、333，只增加重夹时 243、314，合用且不补拍为 278、346。恢复姿势与增加最终成功的作用不同。这里用浮点目标，Rust 下发的整数目标复跑另表。
3. **图像标定。** 在[补图特征敏感性检查](../../reports/pen/thumb_relook/sensitivity.csv)中只把补图中心 y 减 1 像素，600 场从 283、353 降到 275、344。未改变首帧、拍摄决定及重夹。离线只允许八种晚期候选则为 281、354，0.25 ms 时 119 降至 112。尚无跨步长一致的简化结论。
4. **提前复看。** [另一个诊断候选](../../scripts/thumb_relook_exam.py)考虑把这一帧提前到 R + 18 ms。以种子分组做 3、5、8 折训练内比较，选出恢复风险大于 0.4 且不超过 0.5 时复看，三个折数合计触发 13 条。独立确认实际触发 0 次。结果和按需补拍完全相同，不能说明这项诊断有效。

## 环境、执行与证据边界

- [初态与扰动](../../scripts/thumb_trials.py)沿用前轮。每类一半阵风、一半混合。风速逐轴上限 ±0.20、±0.20、±0.10 m/s，绝对时刻 220 ms 改变。混合组另加笔位各轴 ±0.10 mm、两角 ±0.08°、质量和惯量同步 ±1%、摩擦系数变化 ±0.01，前 13 轴起手 ±0.2 mrad。响应时间在 30–89、90–179、180–550 ms 三档各占三分之一，预计耗时含标准差 25 ms 的误差，最低 10 ms。
- [编码器](../../scripts/thumb_timing_servo.py)含标准差 50 µrad 白噪声，量化至 100 µrad。四组为仅白噪声、四分之一幅度的零偏和线性漂移、零偏和线性漂移、零偏和随机游走。全幅零偏 ±200 µrad，线性项每 350 ms 变化 ±200 µrad，游走增量标准差 10 µrad/ms。位置误差进入伺服，前 20 ms 按对应步长的标称参考校准，速度阻尼仍读真值。模拟触觉聚合各指定指节上的全部接触，加 1.5 mN 标准差噪声，按 1 mN 量化。相机沿用[单帧试验](THUMB_ONCE.md)，假定全局瞬时曝光。
- [独立判据](../../scripts/thumb_pause_data.py)要求夹稳期间每个物理子步笔和两侧手指各承力超过 5 mN，笔心三轴极差范数小于 1 mm。重夹检查最后 25 ms。拨出时前 13 轴偏差小于 25 mrad、笔心偏差小于 2 mm、倾角小于 3°，此前 5 ms 拇指持续承载、两侧已解除。保留原两端绕拇指、一圈角度、拨出后 70–290 ms 惯性段大于 210°、末 500 ms 接稳及全程物理限制。验收读取仿真真值。
- [逐拍执行](../../scripts/thumb_relook_rust.py)使用织翎 0.2 Rust 核心 ab219c0，协议 a01d966。每毫秒把 22 路关节读数和 3 路触觉交给[唯一写入端](../../deploy/thumb_gate/src/lib.rs)，MuJoCo 仅执行返回的 22 路整数纳弧度目标。采样有效期 2 ms，最多 2,000 拍，拨出只能登记一次，结束后核对任务、约束和历史。触觉否决停止仿真、记未知，没有伪造退出证明。变化上限来自本动作库，未作真机限速验收。
- [Sampling 1](../../reports/pen/thumb_relook/sampling.json)是对第一批新起点中松夹后补拍的独立离线映射。983 个机会，281 次曝光并使用，702 次跳过，没有新增上层求助。Python 和 Rust 对 983 条和 8 个反例结论一致，日志另拒绝了重复提交。首帧由原程序内的视觉树处理，未接实时上层服务。补拍时序用模拟时钟约定，未取得 Transition 1 切换许可、硬件回执或设备时限证据。

## 复现

从 Astra-hand 运行。起点代码 3d8471b，使用本机 Wave 01 资源、前轮控制与模型。Python 3.14.4、MuJoCo 3.10.0、NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.10.0、cma 4.6.0、GCC 15.2 的 C++17、Rust 1.101.0、NVIDIA EGL。更换光栅化实现可能改变轮廓，需另记。慢放用 FFmpeg 8.0.1、Pillow 13.0.0 和本机中文字体。织翎编译时为 ab219c0，后在 5d4f5a1 复核，协议同为 a01d966，Rust 执行代码相同。

旧样本 6140000 起 120 个，预试 6200000 起 144 个，练习 6210000 起 1200 个，校准 6220000 起 360 个，第一批留出 6230000 起 600 个，独立确认 6240000 起 2400 个。每种起点复用在 1 和 0.5 ms。0.25 ms 分别取两批留出的前 240、480 个。625 至 628 系列另用于开始信号、图像用途、拨法、容错和两指配合检验。训练、校准、留出按种子隔开。后续拿旧留出训练新任务时使用新的检验组。

只核对存档和反例可以运行以下命令。使用相邻的织翎仓库，已有 Rust 时可省去加载本地工具链。单元测试会用临时目录重学选择器，另复算少量轨迹。

```sh
export PATH="$PWD/.venv/bin:$PATH" MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
(cd ../weftlark && . ./build/rust/env && cargo build -p weftlark-wire --release --locked --offline --bin weftlark-sampling --bin weftlark-learn)
(. ../weftlark/build/rust/env && cd deploy/thumb_gate && cargo test --locked --offline && cargo build --release --locked --offline)
python -B scripts/thumb_relook_fast.py
python -B -m unittest discover -s scripts -p 'thumb_relook*_test.py'
```

也可以运行 `python -B scripts/thumb_relook_verify.py`，在临时目录从已有的逐场表格、分支数据和冻结模型重建汇总。[核对程序](../../scripts/thumb_relook_verify.py)在本机重建了 22 份 CSV 和 2 份织翎记录，全部逐字节一致。此步骤需要上文构建的两个织翎检查程序，不重跑相机和物理试验。

完整重跑另建目录，保留上一段的环境和编译产物。如下使用已冻结的重夹轨迹。若要重新搜索，先在新目录运行 `python scripts/thumb_relook_grasp.py "$D" --search`，逐项核对该目录的 `grasp.json` 和库中 `controls/thumb_relook_grasp.json`。脚本不会替换控制文件。

```sh
mkdir -p outputs
D=$(mktemp -d outputs/relook.XXXXXX)
python scripts/thumb_relook_fast.py
set -- pilot train cal old test fine
python scripts/thumb_relook_data.py "$D" "$@" --jobs 4
python scripts/thumb_relook_data.py "$D" "$@" --images --jobs 4
python scripts/thumb_relook_early.py "$D" "$@"
python scripts/thumb_relook_early.py "$D" "$@" --images
python scripts/thumb_relook_actions.py "$D" "$@"
python scripts/thumb_relook_grasp.py "$D" "$@"
python scripts/thumb_relook_return.py "$D" train cal old test fine
python scripts/thumb_relook_return.py "$D" train cal old test fine --images --jobs 4
python scripts/thumb_relook_fit.py "$D"
python scripts/thumb_relook_eval.py "$D" old test fine
python scripts/thumb_relook_online.py "$D" old test fine
python scripts/thumb_relook_rust.py "$D" test fine --jobs 4
python scripts/thumb_relook_audit.py "$D"
python scripts/thumb_relook_exam.py "$D" --fit --run --jobs 4
python scripts/thumb_relook_deadline.py "$D" test fine confirm confirm_fine
python scripts/thumb_relook_deadline.py "$D"
python scripts/thumb_relook_evidence.py "$D"
python scripts/thumb_relook_cue.py "$D" --fit --run
python scripts/thumb_relook_signal.py "$D" --run
python scripts/thumb_relook_motor.py "$D" --fit --run
python scripts/thumb_relook_value.py "$D" --signals --fit
python scripts/thumb_relook_handover.py "$D" --run --options
python scripts/thumb_relook_reflex.py "$D" train cal --fit --explore
python scripts/thumb_relook_catch.py "$D" train cal confirm
python scripts/thumb_relook_catch.py "$D" train cal confirm --images
python scripts/thumb_relook_catch_fit.py "$D"
python scripts/thumb_relook_fresh.py "$D" --baseline
python scripts/thumb_relook_fresh.py "$D" --live
python scripts/thumb_relook_catch.py "$D" fresh
python scripts/thumb_relook_catch.py "$D" fresh --images
python scripts/thumb_relook_fresh.py "$D"
python scripts/thumb_relook_reflex.py "$D" --fresh
python scripts/thumb_relook_tolerance.py "$D" --fit
python scripts/thumb_relook_tolerance.py "$D" --baseline
python scripts/thumb_relook_tolerance.py "$D" --stress
python scripts/thumb_relook_information.py "$D" --fit
python scripts/thumb_relook_value.py "$D" --run
python scripts/thumb_relook_pair.py "$D" practice calibration --collect --grid --fit
python scripts/thumb_relook_pair.py "$D" assessment --collect --grid
python scripts/thumb_relook_pair.py "$D"
python scripts/thumb_relook_information.py "$D" --run
python scripts/thumb_relook_pair_live.py "$D" --run
python scripts/thumb_relook_pair_movie.py "$D"
python scripts/thumb_relook_movie.py "$D"
python scripts/thumb_relook_bridge.py "$D"
python scripts/thumb_relook_learning.py "$D"
for f in confirmation deadline effect pathways handover_summary cue signal motor value fresh fresh_reflex tolerance tolerance_mixing information pair_summary pair_effects pair_choices pair_examples
do
  cmp "$D/$f.csv" "reports/pen/thumb_relook/$f.csv"
done
```
