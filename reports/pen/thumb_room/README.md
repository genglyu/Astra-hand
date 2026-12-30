# 松夹与拨笔试验记录

[结论](../../../research/pen/THUMB_ROOM.md) · [比较方案](../../../research/pen/THUMB_ROOM_PROTOCOL.md) · [逐场查看](index.html) · [同步慢放](handoff.mp4) · [轻量选择器](../../../deploy/thumb_room/README.md)

## 输入版本

- Astra-hand 沿用 `633fcbb` 的预摆、夹持、感知与验收。[初始方案](https://github.com/genglyu/Astra-hand/tree/a3027c00496fd6537a4a6d6f2ead65e9c8a5efa1)和[练习记录](https://github.com/genglyu/Astra-hand/tree/d6d660958f76164129f212fd3100edf0de3bb8e6)早于新组计分。[冻结动作库与选择器](https://github.com/genglyu/Astra-hand/tree/134c97a8b77c78188186da4c17438eee737d2299/reports/pen/thumb_room)的应用范围限第二次松夹，逐拍记录带有 `policy.json` 的摘要。
- Sharpa 资产 `8007f8aba499373bf6cae0e5c2d8fd10148cae36`。右手高精度模型由[原构建程序](../../../scripts/hand.py)载入，沿用[笔与手](../../../scripts/thumb_spin.py)、[扰动和独立验收](../../../scripts/thumb_trials.py)、[伺服误差](../../../scripts/thumb_timing_servo.py)。织翎 0.2 源码参照 [54d7414](https://github.com/genglyu/weftlark-framework/tree/54d7414364f5b9052036db07a9c4ee965a99e17d)，协议 [a01d966](https://github.com/genglyu/weftlark-protocol/tree/a01d96643d1e5f15ef060b728fa8af8ffcf0fc3c)。复核时的 `ecc252a` 与该版本的 Rust 源码、依赖锁和协议指针一致。
- 本机 Python 3.14.4、MuJoCo 3.10.0、NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.10.0、cma 4.6.0、PyOpenGL 4.0.0、GCC 15.2、Rust 1.101.0、Pillow 13.0、FFmpeg 8.0.1。相机走 NVIDIA EGL，RTX 5090，驱动 595.112.07。旧参考种子 6240045。摄像机与物理仿真分工不同，物理积分用 CPU。

## 怎样读表

用 `(seed, sub)` 连接起点。一个控制周期为 1 ms，`sub` 是每个控制周期的物理积分次数，1、2、4 分别对应 1、0.5、0.25 ms。种子在三个步长复用。一个起点的分支、重放和多次扰动都归于这个起点。

| 要找什么 | 文件与范围 |
| --- | --- |
| 练习经过 | [预试](pilot.npz)、[两种目标各 24 代](search.npz)、[姿势复选](rank_pose.npz)、[下游表现复选](rank_room.npz)、[选中轨迹与排名](preparations.json) |
| 学习输入 | [练习](practice.npz)取 624、626 系列，[校准](calibration.npz)取 628 系列，均限前两个步长。[冻结模型](policy.json)含比较规则和校准统计 |
| 完整新组 | [1 ms](starts_1.csv)、[0.5 ms](starts_2.csv)、[0.25 ms](starts_4.csv)各 4,800 个起点，含短等待、不重夹和停止。保留[相机参考](camera.json)。只有到达第二次松夹后 40 ms 的行才有 `x` |
| 事后对照 | [新组枚举](assessment.npz)保留每条准备轨迹、每种食指修正和三个速度点的结果。[逐场选择](choices.csv)是各方案用当时输入选中的一项。文件中的 `program` 和 `finger` 从 0 编号 |
| 主要统计 | [总表](results.csv)、[配对得失](paired.csv)和[跨步长同一起点](matched.csv)。总表 `n` 是到达选择时刻的起点数，`starts` 是完整分母，`whole_ok` 只指原速完成数。配对差为后者 `after_method` 减前者 `before_method`，单位为百分点。只有两项主要比较填写 `holm` |
| 机会与能力 | [失败分解](barriers.csv)、[同一指令能否跨步长](resolution.csv)、[分数排序](rank_ability.csv)、[末段反馈](feedback.csv)、[小模型输入](sensors.csv)、[交叉使用两指修正](crossed.csv)。`feedback` 的 `after` 都指 `options`，`sensors` 的得失都相对 `compact` |
| 补充扰动 | [加密余速和横风](stress.npz)与[汇总](stress.csv)。同一拨法额外检查六个中间速度，再在原速下检查 0 和 ±0.4 m/s 的短时风速变化。零风速变化的分段复算必须与原速相同。`nine` 要求九点全过，`all` 再加原速横风，得失相对 `old` |
| 速度交换 | [双方均获触觉许可的模拟干预](exchange.npz)和[汇总](exchange.csv)。原样与按姿势练习的两种退回交换笔的横向速度、三轴平移速度或全部六项速度。只用于追查失败原因，不能由当前手直接执行 |
| 拨笔接触 | [三条退回、同一食指指令的重放](contact.npz)与[中位数](contact.csv)。`force` 是拨出后至 70 ms 每个物理间隔食指与中指作用于笔的法向力，单位 N，尾部用 NaN 填充。`angle` 是每毫秒相对拨出时的笔轴水平转角，单位为度。`offset` 为拨出时笔心相对拇指远节质心的世界系位移，单位 mm |
| 接触角冲量 | [首次接触后 5 ms 的分项](impulse.npz)和[汇总](impulse.csv)。与接触表按起点、退回对齐。只取惯性段内时间完整的窗口。`*_braking` 计相应部位顺时针角冲量为负的窗口，允许重叠。`constraint`、`passive` 是约束与被动力矩积分，`change` 是角动量净变化，`residual` 为扣除两项后的差额。单位均为 µN·m·s，分项中位数不能相加 |
| 分项与分段复核 | [各自满足的物理条件](criteria.csv)可以重叠。以同一 0.5 ms 历史分叉做[局部步长细化](refine.npz)，[分段统计](refine.csv)按切换时刻由晚到早排列，每一行的得失均相对原步长。`kept_so_far` 只计截至该行所有设置下三点均通过的起点 |
| 自我判断 | [低分能否预示失败](warnings.csv)。校准定阈值，新组不重调。只是假设发出提示，未调用上层。`warned_fail` 和 `warned_pass` 是报低分后实际失败和成功数。`missed_fail` 是没有预警的失败数。AUC 以成功为正类 |
| 改用旧动作 | [按预警回退的离线分支](reversion.csv)中 `early` 按早期预警换整套，`wait` 仍看早期预警但等到后期只换食指，`late` 看后期，`confirm` 要求两次都报低分。得失均相对 `options`。`possible_repair` 是触发时仍有解的三点失败数 |
| 比较两种熟练做法 | [按风险或预计收益分流](routing.csv)在松夹后 40 ms 选择继续采用 `options` 或换用 `aim`。`gain` 取负分差计算阈值，严格低于阈值才换。`changed_any_outcome` 计至少一个速度点或横风结果不同的起点 |
| 独立执行 | [五种方案逐拍复跑](live.csv)和[校准胜出方案的补充复跑](live_nominee.csv)记录三个速度点的实选、决策时的输入摘要和验收结果。轻量组另记建议返回时的六项读数摘要。[织翎离线审查](learning.json)分开记录三个候选和三个步长 |
| 逐点退步 | [每个起点的丢失速度点](retention.csv)中 `lost` 指旧策略完成而候选未完成，`new_limit` 和 `new_invalid` 指新增的违规与误放行。后缀 `nominal`、`minus`、`plus` 分别对应原速和加减速度中的 −1 与 +1 mm/s。一次可以有多列同时为 1 |
| 压缩与例子 | [Rust 表](picker_data.rs)及[核对结果](compact.json)。[慢放的两个起点](examples.csv)取一组挽回、一组退步，优先两法原速都通过、失利方没有共同拨法、食指修正相同的例子。展示选择发生在评分之后 |

## 数组与判据

用 `numpy.load(path, allow_pickle=False)` 读取。练习、校准和新组枚举表结构相同。

- `profiles` 依次为旧模型给出的拇指修正、原样退回、姿势复选、按后续表现复选、互补备选、固定搭配的退回。第一种随观测变化，其他五项的三个幅度向量见 `params`，单位 mrad。七种食指修正见 `shifts`。物理状态的三个增量见 `deltas`，单位 mm/s，顺序为 0、−1、+1。
- `x` 为选择退回时的 90 项输入。`late` 为每种退回在拨出前 10 ms 所对应的 179 项读数特征。执行时只能读取选中退回的那一份。第一个选择看不到它们。
- `hand` 依次按起点、退回、字段排列，字段名在 `handoff`。包含触觉许可、独立起姿、笔心与关节误差、轴向、速度、行程和拇指载荷。除触觉许可用于否决外，均供离线标签、诊断或计分。`history` 保存此前两段支撑是否真正成立。
- `grid` 依次按起点、退回、食指、速度点、物理字段排列，字段名在 `effects`。`ok` 要求先前支撑、起姿、触觉、约束、完整转动、惯性段、接稳均通过。否决时 `ok=0`，其余效果为空值。统计未知时看 `hand` 或执行状态，不能把空值当作违规或放行。
- 每个决策起点只属于总表中 `unknown`、`bad_start`、`absent`、`split`、`miss`、`three` 之一，分别表示否决、交接不合格、至少一个速度点无解、三点各有解但不存在共同拨法、有共同拨法却没选中、选中且通过。共同拨法总数 `count` 可能大于起点数，有机会的起点数为 `common = miss + three`。
- 速度交换表的 `qv` 保存四元数、世界系线速度和局部角速度，单位为 m/s 和 rad/s。`grid` 按起点、接收速度的退回动作、交换类型、食指、速度点、物理字段排列。双方中有一方被否决则不交换。`available` 计有共同拨法的起点，`three` 仍按交换前的当次实选拨法计算。
- 接触表的 `coast` 按起点、三种固定退回、`coast_names` 排列。惯性段为拨出后 [70, 290) ms。`first_other_ms` 和 `first_far_ms` 从拨出算起，无事件记 −1，汇总中位数时剔除。`impact` 是非拇指载荷首次达到 5 mN 的物理间隔内，食指、中指、其余非拇指部位各自对笔的法向力（N），缺失为 NaN。`onset_*` 分列统计其中载荷为正的次数，可以重叠。`both_violations` 同时发生非拇指接触与水平偏离超限，`far_first` 仅计偏离先发生，`tied` 为同一物理间隔。
- `lz70`、`lz180`、`lz290` 是绕笔质心的世界竖直角动量，顺时针为正，单位 µN·m·s。`delta_lz_5ms` 是从首次非拇指接触起 5 ms 的净变化，未接触或剩余不足 5 ms 记 NaN。`full_5ms` 是可计算的次数，`spin_lost` 计其中角动量降低的次数。`reversal_vs_plain` 统计同一起点相对原样退回同时满足 70 ms 角动量更高、290 ms 更低且惯性段转角更小的次数。这里的事后真值都未提供给手。
- 分段步长表的 `schedule` 是拨出后多久切换（ms）和切换后每控制周期的积分次数。`scores` 的维度为起点、方案、步长安排、速度点、物理字段。切换前沿用原积分结果。仅为适配原来的等间隔验收程序，按时长重复已有样本，使位置与支点保持对齐。没有为控制器增加任何观测。另用独立 Python 物理循环核对切换后的末态。

## 从存档复核

从 Astra-hand 根目录运行。需要相邻的织翎和原试验依赖。该检查在临时目录重算搜索过程、复选、拟合、校准及统计，检查已存逐拍输入与物理效果，编译查表程序并重做离线换版检查。它不会重新渲染、跑物理仿真或向设备发送指令。

```sh
export PATH="$PWD/.venv/bin:$PATH" MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
. ../weftlark/build/rust/env
(cd ../weftlark && cargo build -p weftlark-wire --release --locked --offline --bin weftlark-learn)
python -B scripts/thumb_room_verify.py
```

## 在新目录复跑物理仿真

沿用上面的环境。在本机需使用 NVIDIA EGL。每个渲染进程先复核同一旧起点的图像特征。软件渲染可能改变像素和动作，此时停止。要改相机应另建一组研究，不能把两类结果串在同一张表里。

```sh
(cd deploy/thumb_gate && cargo test --locked --offline && cargo build --release --locked --offline)
python -B scripts/thumb_relook_fast.py
python -B -m unittest discover -s scripts -p 'thumb_room*_test.py'
D=$(mktemp -d outputs/room-run.XXXXXXXX)
python -B scripts/thumb_room_search.py "$D" pilot pose room --jobs 8
python -B scripts/thumb_room_rank.py "$D" --run --jobs 8
python -B scripts/thumb_room_grid.py "$D" practice calibration --jobs 8
python -B scripts/thumb_room_policy.py "$D"
python -B scripts/thumb_room_census.py "$D" --jobs 5
python -B scripts/thumb_room_grid.py "$D" assessment --jobs 8
python -B scripts/thumb_room_live.py "$D" --run --jobs 5
python -B scripts/thumb_room_live.py "$D" --run --nominee --jobs 3
python -B scripts/thumb_room_evidence.py "$D"
python -B scripts/thumb_room_information.py "$D"
python -B scripts/thumb_room_stress.py "$D" --run --jobs 8
python -B scripts/thumb_room_exchange.py "$D" --run --jobs 8
python -B scripts/thumb_room_refine.py "$D" --run --jobs 8
python -B scripts/thumb_room_contact.py "$D" --run --jobs 3
python -B scripts/thumb_room_impulse.py "$D" --run --jobs 3
python -B scripts/thumb_room_warning.py "$D"
python -B scripts/thumb_room_learning.py "$D"
python -B scripts/thumb_room_compact.py "$D"
python -B scripts/thumb_room_movie.py "$D"
python -B scripts/thumb_room_page.py "$D"
python -B scripts/thumb_room_verify.py "$D"
```

物理复跑需要本机 Wave 01 模型、[原动作与练习记录](../../../research/pen/THUMB_RELOOK.md)、[两指练习起点](../../../research/pen/THUMB_PAIR.md)和 C++17 编译器。慢放使用 FFmpeg 和 Noto CJK 字体。可先用 `--capture-only` 代替 `--run` 独立采集逐拍数据，在枚举结束后单独运行 `thumb_room_live.py "$D"` 复核。并行时可以先跑已收齐的步长，最终仍须包含三个步长。
