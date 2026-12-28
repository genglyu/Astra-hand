"""Free-body diagrams from real contact rows. No drawn vectors enter dynamics."""

import csv
import json
from functools import lru_cache

import numpy as np
from chop_loads import SAMPLE
from chop_model import OUT, model
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, layout
from PIL import Image

NAMES = {
    "right_hand_C_MC": "掌部",
    "right_thumb_PP": "拇指近节",
    "right_thumb_DP": "拇指末节",
    "right_ring_DP": "无名指末节",
    "right_index_PP": "食指近节",
    "right_index_MP": "食指中节",
    "right_index_DP": "食指末节",
    "right_middle_DP": "中指末节",
    "bite": "方块反力",
}


@lru_cache
def bodies():
    with np.load(OUT / "pick.npz") as z:
        m = model(True, False, table=z["table"], target=z["center"])
    return {i: m.body(i).name for i in range(m.nbody)}


def index_contacts(rows, n):
    """Separate distal pad from more proximal index-finger supports."""
    near = np.array([bodies()[j] != "right_index_DP" for j in range(len(bodies()))])
    hits = rows[(rows[:, 1] == 1) & (rows[:, 2] == 2)]
    ids = hits[:, 0].astype(int), near[hits[:, 3].astype(int)].astype(int)
    force = np.zeros((n, 2))
    point = np.zeros((n, 2, 3))
    np.add.at(force, ids, hits[:, 7])
    np.add.at(point, ids, hits[:, 4:7] * hits[:, 7, None])
    point[force == 0] = np.nan
    point /= np.maximum(1.0e-12, force[:, :, None])
    return force, point


def extract():
    idx = SAMPLE * 2
    with np.load(OUT / "forces.npz") as z:
        xyz = z["com"][idx, :2]
        direction = z["shaft"][idx]
        rows = z["contact_rows"]
    contacts = rows[(rows[:, 0] == idx) & (rows[:, 1] < 2)]
    tips = xyz + 0.098 * direction
    axis = tips[1] - tips[0]
    axis[2] = 0.0
    axis /= np.linalg.norm(axis)
    records = []
    for j, name in enumerate(("lower", "upper")):
        data = contacts[contacts[:, 1] == j]
        for group in np.unique(data[:, 3]):
            part = data[data[:, 3] == group]
            r = part[:, 4:7] - xyz[j]
            load = part[:, 7]
            axial = np.average(r @ direction[j], weights=load) * 1.0e3
            F = part[:, 8:11].sum(0)
            moment = (np.cross(r, part[:, 8:11]) + part[:, 11:14]).sum(0) * 1e3
            records.append(
                {
                    "time_ms": SAMPLE,
                    "stick": name,
                    "link": bodies()[int(group)],
                    "contacts": len(part),
                    "axial_mm": axial,
                    "normal_n": load.sum(),
                    "closing_component_n": axis @ F,
                    "Fx": F[0],
                    "Fy": F[1],
                    "Fz": F[2],
                    "Mx_Nmm": moment[0],
                    "My_Nmm": moment[1],
                    "Mz_Nmm": moment[2],
                }
            )
    return records, axis


def arrow(dr, x, y, value, color):
    sign = 1 if value > 0 else -1
    end = y - sign * (10 + abs(value) * 62)
    if abs(value) > 0.08:
        dr.line((x, y - 6 * sign, x, end + 6 * sign), fill=color, width=6)
    dr.polygon(
        [(x, end), (x - 8, end + sign * 12), (x + 8, end + sign * 12)], fill=color
    )
    dr.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline=BG, width=2)
    return end


def figure(records, sheet):
    im = Image.new("RGB", (1780, 1150), BG)
    dr, put = layout(im)
    put(62, 62, "两根筷子怎样保持平衡", 42, LIGHT, "bold")
    put(1715, 65, "T800 Pro    /    Wave 01       2.150 s", 24, MUTED, "regular", "rm")
    put(
        62,
        126,
        "沿筷身展开，以质心为零点。箭头表示开合方向的力分量，向上指向上筷一侧。",
        24,
        MUTED,
    )
    dr.line((62, 165, 1715, 165), fill=RULE, width=2)
    for j, (name, tone) in enumerate([("upper", AMBER), ("lower", MINT)]):
        y = 375 + j * 394
        xmid = 679
        put(
            62,
            y - 161,
            ["上筷   /   调节开合", "下筷   /   稳定支撑"][j],
            28,
            tone,
            "bold",
        )
        dr.line((112, y, 1246, y), fill=RULE, width=19)
        dr.line((112, y, 1246, y), fill="#d5b89a", width=12)
        for mm in (-100, -50, 0, 50, 100):
            x = xmid + mm * 5.55
            dr.line((x, y - 13, x, y + 13), fill=LIGHT, width=2)
            put(x, y + 199 - 27, f"{mm:+d}" if mm else "0", 19, MUTED, "mono", "mm")
        put(1301, y + 172, "mm", 18, MUTED, "regular", "rm")
        dr.line((123, y + 151, 1234, y + 151), fill=RULE, width=2)
        for row in records:
            if row["stick"] != name:
                continue
            x = xmid + row["axial_mm"] * 5.55
            link = row["link"]
            f = row["closing_component_n"]
            end = arrow(dr, x, y, f, tone)
            xoff = 0
            if link == "right_thumb_DP":
                xoff = -15
            if link == "right_middle_DP":
                xoff = 65
            if link == "right_index_PP":
                xoff = -43
            if link == "bite" and j == 0:
                xoff = -12
            labelx = x + xoff
            if f > 0:
                ly = y - 133 if link != "bite" else y - 98
                if link == "right_hand_C_MC":
                    ly = y - 100
                if xoff:
                    dr.line((x, end - 4, labelx, ly + 52), fill=tone, width=2)
                put(labelx, ly, NAMES[link], 22, LIGHT, "bold", "mm")
                put(labelx, ly + 32, f"{f:+.3f} N", 20, tone, "mono", "mm")
            else:
                ly = y + 75 if link != "right_index_DP" else y + 88
                if link == "right_index_DP":
                    labelx = x + 130
                    dr.line((x + 8, y + 97, labelx - 65, y + 97), fill=tone, width=2)
                if link == "right_thumb_PP":
                    ly = y + 98
                put(labelx, ly, NAMES[link], 22, LIGHT, "bold", "mm")
                put(labelx, ly + 31, f"{f:+.3f} N", 20, tone, "mono", "mm")
        dr.rounded_rectangle((1334, y - 132, 1718, y + 134), 16, fill=PANEL)
        put(1366, y - 90, "绕筷身质心的力矩大小", 22, LIGHT, "bold")
        for k, (a, metric) in enumerate(
            (("手部合力矩", "hand"), ("方块反力矩", "cube"))
        ):
            m = sheet[name]["at_reference_" + metric + "_moment_nmm"]
            put(1366, y - 25 + 59 * k, a, 20, MUTED)
            put(1687, y - 25 + 59 * k, f"{m:.3f}", 27, tone, "mono", "rm")
        put(1687, y + 92, "N·mm", 19, MUTED, "regular", "rm")
        if not j:
            dr.line((62, 580, 1715, 580), fill=RULE, width=2)
    dr.line((62, 976, 1715, 976), fill=RULE, width=2)
    f = sheet["cube_vertical_by_stick_n"]
    put(62, 1028, "方块竖直受力", 26, LIGHT, "bold")
    put(340, 1028, f"上筷 {f[1]:+.4f} N", 24, AMBER, "bold")
    put(660, 1028, f"下筷 {f[0]:+.4f} N", 24, MINT, "bold")
    put(970, 1028, f"合计 {sum(f):+.4f} N", 24, LIGHT, "bold")
    put(1339, 1028, f"重力 −{sheet['weight_n']:.4f} N", 24, LIGHT, "bold")
    put(
        62,
        1092,
        "每个圆点按法向力加权定位。力矩按三维接触逐点计算，包含接触本身的扭矩。竖直力取向上为正。",
        21,
        MUTED,
    )
    return im


def main():
    records, axis = extract()
    sheet = json.loads((OUT / "forces.json").read_text())
    with np.load(OUT / "forces.npz") as z:
        required = z["inertial"][SAMPLE * 2]
    for idx, name in enumerate(("lower", "upper")):
        rows = [v for v in records if v["stick"] == name]
        moment = np.array(
            [[v[k] for k in ("Mx_Nmm", "My_Nmm", "Mz_Nmm")] for v in rows]
        )
        np.testing.assert_allclose(moment.sum(0), required[idx, 3:] * 1000, atol=0.0001)
        np.testing.assert_allclose(
            sum(v["closing_component_n"] for v in rows),
            required[idx, :3] @ axis,
            atol=1e-5,
        )
    print("Horizontal projection axis", axis)
    with (OUT / "force_components.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    figure(records, sheet).save(OUT / "forces.png")


if __name__ == "__main__":
    main()
