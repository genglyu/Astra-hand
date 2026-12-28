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


def hold_panel(source, publish=None):
    """Separate the reused diagnostic pairs from the independent replication."""
    sections = []
    for split, title in (
        ("diagnostic", "复用前面 16 对起点"),
        ("independent", "另取 12 对新起点"),
    ):
        folder = source / split
        path = folder / f"hold_{split}.json"
        if not path.is_file():
            continue
        table = path.with_suffix(".csv")
        result = json.loads(path.read_text())
        assert result["split"] == split
        assert hashlib.sha256(table.read_bytes()).hexdigest() == result["table_sha256"]
        if publish:
            for file in (path, table):
                shutil.copyfile(file, publish / file.name)
        url = "" if publish else f"hold/{split}/"
        rows = []
        n = result["arms"]["hold"]["counts"]["n"]
        for key, caption in (
            ("ontime", "原时序"),
            ("late", "迟帧立即转"),
            ("hold", "迟帧多等 40 ms"),
        ):
            arm = result["arms"][key]
            counts = arm["counts"]
            valid = counts["confirmed_budgets"]
            rows.append(
                f'<tr><th scope="row">{caption}</th><td>{counts["success"]}</td><td>{counts["confirmed"]}</td><td>{valid["both"]} / {n // 2}</td><td>{arm["initial"]["correct"]}</td><td>{arm["revised"]["correct"]}</td><td>{arm["drop_after_cut"]}</td><td>{valid["spin_plus_extra_pickups"]["scenes"][-1]}</td></tr>'
            )
        notes = []
        for key, caption in (("success", "整场通过率"), ("confirmed", "有效确认率")):
            effect = result["contrast"]["hold_minus_late"][key]
            low, high = effect["ci95"]
            notes.append(
                f"{caption}变化 {effect['mean_difference']:+.2f} 个百分点，配对 95% 区间 {low:+.2f} 至 {high:+.2f}。"
            )
        arm = result["arms"]["hold"]
        sections.append(f"""<h3 class="emplace">{title}，每种条件各 {n} 场</h3>
    <div class="overflow" tabindex="0" aria-label="{title}的三种时序比较，可横向滚动"><table><thead><tr><th>时序</th><th>整场通过</th><th>有效确认</th><th>整对确认</th><th>初次判对</th><th>复判正确</th><th>80 ms 后掉笔</th><th>计入重取后确认</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    <p class="note emplace">同样迟帧，多等一帧相对立即行动，{"".join(notes)}核对保持组，{arm["matching_prefixes"]} 场与原时序在 80 ms 时整机位置和此前电机指令一致，{arm["same_sensors"]} 场前三张图像和初始读数一致。</p>
    <p class="note"><a href="{url}{table.name}">逐场动作与判断</a> · <a href="{url}{path.name}">成对统计和电机重放</a></p>""")
    if not sections:
        return ""
    return f"""
    <section class="chapter" id="hold">
    <div class="heading"><div><div class="kicker">07 / 初握保持</div><h2>初握迟帧，多等 40 毫秒</h2></div></div>
    <p class="lead">只在初握第三帧没按时送达时，多保持一个相机周期。手指持续伺服，笔会随接触移动。相机在第 111 毫秒送达迟帧，第 120 毫秒再送来一帧。使用最近三张真实图像和同期角度启动。所有尝试都从桌面开始，使用标准交接。每对笔的配重方向相反，重心偏移 14 mm。</p>
    <p class="note">原时序和迟帧立即行动均在 80、800 ms 判断配重方向。保持组改为 120、840 ms。有效确认要求最后一轮获得传感许可、实际达标且整场合规。最后一列把额外取笔和转笔合计，最多三次。未开转、判断失败和掉笔均保留在分母中。</p>
    {"".join(sections)}
    <p class="note emplace">诊断组复用原时序和迟帧立即行动的记录。新起点独立检验，两个批次单独统计。保持既改变启动时间也更新了图像和关节窗口，无法据此分离其中一种变化的效果。</p></section>""".rstrip()
