"""Render the measured source joint, free cylinder and responding joint in one example."""

import csv
from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from glove_charts import axes, point, trace
from glove_digest import TARGET
from glove_paths import DEST, tasks
from glove_rig import assembly
from hand_film import (
    AMBER,
    BLUE,
    LINE,
    MUTED,
    TEAL,
    TEXT,
    Studio,
    footer,
    label,
    page,
    panel,
)
from PIL import ImageDraw


def snapshot(q):
    spec = next(
        job[0]
        for job in tasks()
        if job[1]["case"] == "014_01" and job[1]["policy"] == "pad"
    )
    xml = assembly(replace(spec, system="spiral").scene, visual=True, empty=False)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.geom("platen").rgba[3] = 0.0
    m.geom("sample_grip").rgba[:] = [0.20, 0.55, 0.70, 1.0]
    for g in range(m.ngeom):
        name = m.body(m.geom_bodyid[g]).name
        if name.startswith(("right_thumb_", "right_middle_")) and m.geom_group[g] < 3:
            m.geom_matid[g] = -1
            m.geom_rgba[g, :3] = (
                [0.92, 0.63, 0.21] if "thumb" in name else [0.08, 0.68, 0.57]
            )
    studio = Studio(708, 423, m)
    try:
        studio.has_item = False
        studio.view(
            eye=(0.69, 0.06, 0.78),
            up=(0.0, 1.0, 0.0),
            aim=(0.047, 0.0, 0.082),
            span=0.177,
        )
        return studio.frame(q)
    finally:
        studio.close()


def render():
    with (TARGET / "paths.csv").open() as f:
        sample = {
            v["mode"]: v
            for v in csv.DictReader(f)
            if v["case"] == "014_01" and v["policy"] == "pad" and v["roots"] == "both"
        }
    runs = {}
    for name, v in sample.items():
        with np.load(DEST / (name + ".npz"), allow_pickle=False) as data:
            a = runs[name] = dict(data)
        np.testing.assert_array_equal(a["ms"], np.arange(3904))
        assert not a["middle_ref_deg"].any()
        assert np.isclose(
            np.max(abs(a["middle_deg"])), float(v["peak_other_deg"]), atol=1e-12, rtol=0
        )
        assert np.isclose(
            np.max(a["object_mm"]), float(v["delta_object_mm"]), atol=1e-12, rtol=0
        )
    a, b = runs["normal"], runs["no_load"]
    for key in a:
        np.testing.assert_array_equal(a[key], runs["no_digits"][key])
        np.testing.assert_array_equal(b[key], runs["neither"][key])
    for key in (
        "object_mm",
        "middle_deg",
        "middle_motor_Nm",
        "middle_contact_N",
        "middle_spring_Nm",
    ):
        assert not b[key].any()
    fields = [f for f in a if f not in ("posture", "peak")]
    with (TARGET / "path_trace.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([*fields, *["no_load_" + k for k in fields[1:]]])
        for i in a["ms"]:
            writer.writerow(
                [*[a[k][i] for k in fields], *[b[k][i] for k in fields[1:]]]
            )
    k = int(a["peak"])
    im = page(
        "拇指动了，中指为什么也跟着动",
        "CONTACT PATH",
        "同指补偿   /   014_01   /   固定右腕",
        18,
    )
    pen = ImageDraw.Draw(im)
    panel(im, (60, 175), 720, 786)
    panel(im, (809, 175), 1051, 786)
    label(im, (96, 228), f"中指末节偏移最大时     {k / 1000:.3f} s", 30, TEXT, "Bold")
    im.paste(snapshot(a["posture"]), (66, 266))
    for x, txt, c in (
        (113, "中指 · 第 12 轴", TEAL),
        (376, "圆柱", BLUE),
        (550, "拇指 · 第 1 轴", AMBER),
    ):
        label(im, (x, 717), txt, 23, c)
    pen.line([(100, 762), (739, 762)], fill=LINE, width=2)
    label(im, (100, 806), "中指末节目标角变化", 25, MUTED)
    label(im, (733, 806), "0.000°", 29, TEXT, anchor="rm", mono=True)
    label(im, (100, 856), "中指末节实际角度变化", 25, MUTED)
    label(
        im, (733, 856), f"{a['middle_deg'][k]:+.3f}°", 29, TEAL, anchor="rm", mono=True
    )
    label(im, (100, 906), "中指末节电机力矩变化", 25, MUTED)
    label(
        im,
        (733, 906),
        f"{1e3 * a['middle_motor_Nm'][k]:+.2f} mN·m",
        28,
        TEXT,
        anchor="rm",
        mono=True,
    )
    t = a["ms"] * 0.001
    label(im, (851, 222), "相对零输入的变化", 29, TEXT, "Bold")
    label(im, (1314, 222), "实线   正常接触", 23, TEXT)
    label(im, (1515, 222), "虚线   关闭拇指与圆柱接触", 23, MUTED)
    for offset, (key, name, ticks, color) in enumerate(
        [
            ("thumb_deg", "拇指侧摆  /  °", np.array([0.0, 0.7, 1.4]), AMBER),
            ("object_mm", "圆柱位置差  /  mm", np.array([0.0, 0.3, 0.6]), BLUE),
            ("middle_deg", "中指末节  /  °", np.array([-0.4, 0.0, 0.4]), TEAL),
        ]
    ):
        start = 308 + offset * 218
        label(im, (850, start - 34), name, 25, color, "Medium")
        idx = np.argmax(abs(a[key]))
        label(
            im,
            (1813, start - 34),
            f"峰值    {a[key][idx]:.3f}     /     {t[idx]:.3f} s",
            23,
            color,
            anchor="rm",
        )
        xy = axes(
            im,
            (937, start, 1800, start + 126),
            [0, 1, 2, 3, 4],
            ticks,
            xformat=(str if offset == 2 else lambda x: ""),
            yformat=lambda y: f"{y:.1f}",
        )
        x, y = xy
        trace(pen, xy, t, a[key], color, 3)
        for j in range(0, len(t), 72):
            trace(pen, xy, t[j : j + 40], b[key][j : j + 40], MUTED, 3)
        point(pen, x(t[idx]), y(a[key][idx]), color, 7)
    label(im, (1373, 930), "自探测窗口开始的时间  /  s", 22, MUTED, anchor="mm")
    footer(
        im,
        "拇指侧摆目标增加 1°，其余四指目标保持不变。关闭拇指与圆柱接触后，中指角度差为零。每条曲线均减去同条件静止对照。",
        "仿真   /   1 kHz",
    )
    im.save(TARGET / "path_trace.png")


if __name__ == "__main__":
    render()
