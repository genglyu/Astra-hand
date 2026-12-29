# 拨笔前一毫秒，手能否预判自己的容错范围

[两个反例的交互扫描图](../../reports/pen/thumb_margin/scan.html) · [预测汇总](../../reports/pen/thumb_margin/summary.csv) · [逐场预测](../../reports/pen/thumb_margin/forecasts.csv) · [等待试验](../../reports/pen/thumb_margin/delays.csv) · [织翎离线收据](../../reports/pen/thumb_margin/receipt.json)

**模型能粗分工况，对相似起点的辨别力还不够。** 1 ms 下只用关节与触觉，模型选出 35/160 场，其中 31 场经受了三个测试点，增加两个中间点后还剩 30 场。35 场全部来自较容易的阵风组。同组内排序接近随机。模型保持旁路运行，没有用于批准拨笔、改变控制或更新默认行为。

## 测的是哪一种误差

Wave 01 固定右腕，正常重力，拇指尖预置均匀笔。沿用[上轮 0 号准备、0 号拨笔](THUMB_RESEAT.md)和 112 接法。第 109 ms 结束前用关节与触觉估计，另设 90 ms 取得一帧俯视 RGB 特征的对照，假定到帧延迟 10 ms。第 110–142 ms 仅改变食指侧摆关节的位置目标，单位为微弧度。它与笔的空间偏移、编码器误差是不同的量。

- 每个起点用相同噪声测试 0、−200、+200、−600、+600 五个目标偏差。核对拨笔前的状态、传感器特征与采样时的姿势一致。[原四项判据](THUMB_SPIN.md)每场独立计算。主要预测目标要求 0 和 ±200 三次都通过。另分开预测零偏差、负侧三点、正侧三点、全部五点通过。
- 训练、校准、留出依次为 288、96、160 个起点，种子基数 5800000、5810000、5820000，各从 0 连续递增。偶数为阵风和标称起手，奇数为混合扰动和前 13 轴 ±200 微弧度未知起手。每两场轮换一类[编码器噪声](THUMB_TIMING.md)，位置环含误差，速度阻尼仍读真值。模型没有种子、工况标签或笔真值。两组同时改变物理扰动与起手，不能分解单个因素的影响。
- [训练器](../../scripts/thumb_margin_fit.py)在 1 和 0.5 ms 各拟合两种输入的模型。每个模型 16 棵随机树，深度至多 4，叶子至少 10 例。输入为 51 个局部特征，可加 4 个轮廓特征。校准组以 0.05 为间隔搜索 0.50–0.95 的最低阈值，要求至少选出 12 场且其中至少 90% 三点都通过。没有合格阈值就全部请求复核。90% 是校准筛选条件，不能承诺新样本表现。

## 预测能否泛化

每行 160 个相同留出起点。模型在[在线仿真](../../scripts/thumb_margin_online.py)里只看当时可用的输入，先预测再继续原动作。320 场仿真同时记录两种输入的共 640 条判断，[在线表](../../reports/pen/thumb_margin/online.csv)和离线重算逐条一致。两个模型共享同一场物理试验，局部模型不读取图像。

| 物理步长与输入 | 实际三点通过 | 模型选出 | 选中且通过 | 误判 | 整体 AUC | 阵风组 AUC | 混合组 AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 ms 关节和触觉 | 76 | 35 | 31 | 4 | 0.876 | 0.555 | 0.598 |
| 1 ms 加一帧 | 76 | 0 | 0 | 0 | 0.897 | 0.590 | 0.717 |
| 0.5 ms 关节和触觉 | 81 | 74 | 60 | 14 | 0.770 | 0.530 | 0.268 |
| 0.5 ms 加一帧 | 81 | 69 | 59 | 10 | 0.860 | 0.797 | 0.553 |

AUC 衡量把通过起点排在失败起点前面的能力，随机排序为 0.5。1 ms 下阵风组自身已有 67/80 通过，混合组仅 9/80。图像改善了整体排序，但 1 ms 图像模型在校准时没有阈值达标。0.5 ms 下纯局部模型在混合组甚至把风险排反。样本有限，没有证据支持按预测值直接放行。

跨步长用原种子配对。未训练的 0.25 ms 条件有 78/160 三点通过。[局部推理代码](../../scripts/thumb_margin.py)对越出训练步长的请求全部返回未知。表中该组概率与 AUC 仅是强制套用 0.5 ms 模型的诊断。三个步长都通过三点的有 55 场，加入 ±100 两个额外点后只剩 50 场。1 ms 局部模型选中的 35 场中，24 场在三种步长的这五点都通过。

## 两个打破直觉的现象

**偏差更小，也可能失败。** 1 ms 下 76 个三点通过的起点中，7 个在 [±100 复测](../../reports/pen/thumb_margin/interior.csv)中至少失败一次。种子 5820154 被局部模型选中，−200、0、+200 均过关，−100 时转了 359.02° 却没接稳。另选 5820017 复查。[每隔 10 微弧度扫描](../../reports/pen/thumb_margin/scan.csv)，该种子在 1、0.5、0.25 ms 各通过 99、76、0 个点，分母均为 121。两例因出现反例才选入，不能估计总体概率。有限点也无法保证点之间连续通过。

**托得住和等得起需要不同证据。** [等待实验](../../scripts/thumb_margin_wait.py)把拨笔与后续动作整体向后移，保持 1 kHz 位置反馈，校准值在 109 ms 冻结，惯性段判据同步后移，仍在 1150 ms 结束并检查最后 500 ms。等待压缩了末段时间，风和编码器噪声仍按原时钟变化。此处不模拟真实咨询耗时。

| 延后毫秒 | 0 | 1 | 5 | 10 | 20 | 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 ms 成功 / 160 | 101 | 91 | 82 | 42 | 77 | 37 |
| 0.5 ms 成功 / 160 | 106 | 93 | 95 | 63 | 77 | 8 |

延后 10 ms 时两组 160 场的拇指对笔法向力均持续超过 5 mN，1 ms 组却丢失 64 场、挽回 5 场。20 ms 成功数再次回升。延后 40 ms 时模拟触觉近 20 点均值仍全部高于 80 mN，独立检查却发现两组分别有 2、4 场未保持连续支撑。当前证据不能给出统一的最长等待时间。

## 接入织翎 0.2

Astra-hand 起点 b949472，MuJoCo 3.10.0，织翎框架 cdb6511，协议 3a2cad0。[桥接程序](../../scripts/thumb_margin_bridge.py)用 Learning 1 建立隔离的仿真基线，通过 Authoring 1 只导出练习与校准特征、偏差点和通过标签，重新训练后核对[权重](../../reports/pen/thumb_margin/policy.npz)字节。Python 和 Rust 校验器接收同一份离线作品，移除附件被拒绝。完整本机对象归档位于 outputs/margin/authoring.4vxwuul1。没有发布新选择。

另作一个独立的 Transition 1 反例。假定 109 ms 想从支撑切到拨笔，恢复能力未知。两种检查器均给出 protect / no_recovery。该反例只检验协议逻辑，没有执行物理保护、发起真实咨询或取得实机许可。这些范围测量尚未成为人形控制器或织翎默认技能。

下一步应在同一扰动类型内留出新样本，预测拨笔后接触与接稳的分阶段风险。独立验证维持和恢复动作后，再研究非阻塞咨询能否挽回失败。既有训练、持握和桌面批次保持暂停。

## 复现

在 Astra-hand 根目录执行。前两行只复核归档。重建需要手模、EGL 和旁边的织翎仓库。

```sh
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=scripts MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B scripts/thumb_margin_stats.py && python -B -m unittest thumb_margin_test
D=outputs/margin/rebuild
python scripts/thumb_margin_data.py "$D" train_1 cal_1 train_2 cal_2
python scripts/thumb_margin_fit.py "$D" "$D/policy.npz"
(cd ../weftlark && . ./build/rust/env && cargo build --release --locked --bin weftlark-transition --bin weftlark-author --bin weftlark-learn)
python -B scripts/thumb_margin_bridge.py "$D"
python scripts/thumb_margin_data.py "$D" test_1 test_2 test_4
python scripts/thumb_margin_data.py "$D" --interior
python scripts/thumb_margin_data.py "$D" --scan
python scripts/thumb_margin_online.py "$D"
python scripts/thumb_margin_wait.py "$D"
python scripts/thumb_margin_stats.py "$D"
python scripts/thumb_margin_plot.py "$D"
cmp "$D/summary.csv" reports/pen/thumb_margin/summary.csv
```
