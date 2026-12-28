"""Render physical hand response differences from the audited ID 81 trace."""

import csv
import hashlib
import json
import shutil

from late_check import trace_check

SIGNALS = (
    ("request", "手指请求", "#a44925"),
    ("motor", "电机目标", "#315875"),
    ("angle", "实际关节角", "#007962"),
)


def chart(rows):
    samples = rows[:241]
    curves = []
    for k, label, color in SIGNALS:
        points = " ".join(
            f"{45 + 2 * i},{218 - float(row[k + '_deg']) * 5:.2f}"
            for i, row in enumerate(samples)
        )
        dash = 'stroke-dasharray="6 5"' if k == "request" else ""
        curves.append(
            f'<polyline points="{points}" {dash} fill="none" stroke="{color}" stroke-width="2.8" stroke-linejoin="round"><title>{label}</title></polyline>'
        )
    grid = "".join(
        f'<path d="M45 {218 - i * 5}H525" stroke="#d8dfda"/><text x="37" y="{223 - i * 5}" text-anchor="end">{i}°</text>'
        for i in range(0, 41, 10)
    )
    times = "".join(
        f'<text text-anchor="middle" x="{45 + 2 * (t - 80)}" y="242">{t}{" ms" if t == 320 else ""}</text>'
        for t in (80, 111, 148, 200, 260, 320)
    )
    labels = "".join(
        f'<span style="--mark:{color}">{label} <b id="{k}Delta">{float(samples[31][k + "_deg"]):.2f}°</b></span>'
        for k, label, color in SIGNALS
    )
    values = [
        [round(float(row[key + "_deg"]), 5) for key, _, _ in SIGNALS] for row in samples
    ]
    return f"""
    <figure>
    <div class="legend chartkeys">{labels}</div>
    <svg id="responsePlot" viewBox="0 0 560 255" role="img" aria-label="同一初握下，每个时刻 22 个轴的最大角差。探测开始后 80 到 320 毫秒。">
    {grid}{times}{curves[1]}{curves[0]}{curves[2]}
    <line id="timeMark" x1="107" x2="107" y1="15" y2="218" stroke="#1b3034" stroke-width="1.4"/>
    </svg>
    <label class="scrubber">探测后<input id="moment" type="range" min="80" max="320" step="1" value="111" aria-label="探测后的毫秒数"><output id="momentNow" for="moment">111 ms</output></label>
    <div class="controls"><button type="button" data-moment="80">首条指令</button><button type="button" data-moment="111">迟帧到达</button><button type="button" data-moment="148">实际角差峰值</button></div>
    <figcaption>移动滑杆查看每毫秒的最大绝对差。三条曲线各自取 22 个手指轴中差值最大的一个，对应轴号可随时间改变。</figcaption>
    </figure>
    <script type="application/json" id="traceValues">{json.dumps(values, separators=(",", ":"))}</script>
    """.rstrip()


def panel(source, publish=None, *, pilot=False):
    stem = "late_original" if pilot else "late_probe"
    path = source / (stem + ".json")
    if not path.exists():
        return ""
    result = json.loads(path.read_text())
    table = source / (stem + ".csv")
    trace = source / (stem + "_trace.csv")
    assert hashlib.sha256(table.read_bytes()).hexdigest() == result["table_sha256"]
    with table.open() as handle:
        original = [r for r in csv.DictReader(handle) if r["shard"] == "original"]
    assert [r["run"] for r in original] == ["ontime", "late", "preview"]
    initial, delayed, candidate = original
    trace_check(trace, result, delayed)
    with trace.open() as handle:
        timeline = list(csv.DictReader(handle))
    for f in (path, table, trace):
        if publish:
            shutil.copyfile(f, publish / f.name)
    links = " · ".join(
        f'<a href="{"" if publish else "late/"}{p.name}">{text}</a>'
        for p, text in (
            (trace, "完整逐毫秒角差"),
            (table, "逐场初估和判据"),
            (path, "分组与配对统计"),
        )
    )
    start = float(initial["com_80ms_mm"])
    changed = float(delayed["com_80ms_mm"])
    peak = float(delayed["vs_ontime_angle_turn_deg"])
    request = float(delayed["vs_ontime_request_first_deg"])
    motor = float(delayed["vs_ontime_motor_first_deg"])
    fired = candidate["decision"] == "used"
    method = "外推生效" if fired else "外推候选因观测不足拒判"
    return f"""
    <section class="chapter" id="timing">
    <div class="heading"><div><div class="kicker">06 / 初握时序</div><h2>一张图迟到 31 毫秒，手指偏了多少？</h2></div></div>
    <p class="lead">复现执行器测试中的第 81 号场景。第三张初握图在探测后 60 ms 曝光，原定 80 ms 到达，改为 111 ms。其他测量按原计划进行。三个版本都从同一桌面位置开始。已逐项核对首次起转前的整机姿态和电机指令。</p>
    <div class="columns">{chart(timeline)}
    <div class="side"><h3>电机限幅后，实际角度逐步变化</h3>
    <p>沿笔轴的重心初估从 {start:+.2f} 变为 {changed:+.2f} mm。首包请求最大相差 {request:.2f}°，送到电机的目标最大相差 {motor:.2f}°。实际关节角差要到 {delayed["vs_ontime_angle_turn_ms"]} ms 才达到峰值 {peak:.2f}°。</p>
    <p>原时序第 {initial["first_local_pass"]} 轮完成五圈，第 {initial["first_vote"]} 轮获许可。迟帧后第 {delayed["first_local_pass"]} 轮才完成，第 {delayed["first_vote"]} 轮获许可。{method}。</p>
    <p class="accent">三次都在模拟器中驱动整机。每一步指令都改变接下来的相机画面与关节数据。</p></div></div>
    {independent(result)}
    <p class="note emplace">{links}</p></section>
    """.rstrip()


def independent(result):
    if "independent" not in result:
        return ""
    rows = []
    for key, caption in (
        ("ontime", "原时序"),
        ("late", "第三帧迟到"),
        ("preview", "迟到且尝试外推"),
    ):
        g = result["independent"][key]
        c = g["counts"]
        n = g["timing"]
        rows.append(
            f'<tr><th scope="row">{caption}</th><td>{n["started"]}</td><td>{n["80"]["signed_correct"]}</td><td>{n["800"]["signed_correct"]}</td><td>{c["within_full_safe"][0]}</td><td>{c["success"]}</td><td>{c["confirmed"]}</td><td>{c["confirmed_budgets"]["both"]} / 16</td></tr>'
        )
    used = len(result["independent"]["preview"]["timing"]["id_used"])
    effects = []
    for label, key in (
        ("迟帧相对原时序", "late_minus_ontime"),
        ("加入外推相对原缺测处理", "preview_minus_late"),
    ):
        diff = result["contrasts"][key]["confirmed"]
        lo, hi = diff["ci95"]
        effects.append(
            f"{label}，确认且合规率变化 {diff['mean_difference']:+.2f} 个百分点，配对 95% 区间 {lo:+.2f} 至 {hi:+.2f}。"
        )
    if used == 0:
        effects[-1] = "本批没有触发外推，无法评价其作用。"
    total = sum(s["raw_archives_checked"] for s in result["sources"].values())
    return f"""<h3 class="emplace">固定条件，另取 16 对新起点</h3>
    <p class="lead">每组各 32 场，同一对只交换 ±14 mm 内部配重。方向判断只在实际开转后计算。外推只修正第一次物性估计，本批触发 {used} 场。拒判、掉落和未开转始终保留在整场分母中。</p>
    <div class="overflow" tabindex="0" aria-label="独立的初握迟帧对照，可横向滚动"><table><thead><tr><th>时序</th><th>开转</th><th>80 ms 判对</th><th>800 ms 判对</th><th>一次内通过</th><th>三次内通过</th><th>确认且合规</th><th>整对确认</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    <p class="note emplace">{"".join(effects)} 以上原场复现及另取的 16 对样本共 {total} 份电机记录，均已从桌面初态重放，单独统计。</p>"""
