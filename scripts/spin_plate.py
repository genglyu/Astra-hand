"""Show the same delayed RGB sample with three controlled occlusion patterns."""

import json

import numpy as np
from lab_movie import AMBER, BG, LIGHT, MINT, MUTED, PANEL, RULE, layout
from PIL import Image
from spin import DIR
from spin_camera import metric_pose, observe, read
from spin_occlusion import mask


def diagram():
    with np.load(DIR / "lower.npz") as z:
        base = z["frames"][3]
        stamp = int(z["exposure_ms"].ravel()[3])
    item = json.loads((DIR / "occlusion.json").read_text())
    n = item["images_per_mode"]
    modes = ("clear", "edge", "one_side", "wrong_color")
    titles = ("完整六环", "末端色环遮住一半", "只看见一侧", "两端颜色对调")
    notes = (
        "六环几何一致，可估计深度。",
        "剔除残缺色环，保留图像位置。",
        "看不清两端的相对位置。",
        "颜色顺序与空间投影冲突。",
    )
    board = Image.new("RGB", (1680, 1090), BG)
    draw, put = layout(board)
    draw.rounded_rectangle((52, 49, 60, 104), 4, fill=MINT)
    put(83, 71, "色环遮挡时，哪些信息还能用？", 40, LIGHT, "bold")
    put(1625, 70, "WAVE 01    /    RGB    /    25 Hz", 22, MUTED, "mono", "rm")
    put(
        54,
        141,
        f"同一幅仿真画面，曝光时刻 {stamp} ms。白圈为参与拟合的色环，橙色虚线为被剔除的残缺色环。",
        22,
        MUTED,
    )
    for j, k in enumerate(modes):
        x = 52 + j * 398
        draw.rounded_rectangle((x, 194, x + 380, 854), 20, fill=PANEL)
        put(x + 23, 238, titles[j], 24, LIGHT, "bold")
        rgb = mask(base, k, 4)
        v = read(rgb)
        fit = observe(v)
        value = (
            Image.fromarray(rgb)
            .crop((36, 24, 312, 300))
            .resize((380, 380), Image.Resampling.LANCZOS)
        )
        board.paste(value, (x, 279))
        if fit is not None:
            for i, (a, b) in enumerate(v[:, :2]):
                u = x + (a - 36) * 380 / 276
                w = 279 + (b - 24) * 380 / 276
                rect = (u - 19, w - 19, u + 19, w + 19)
                if i in fit[3]:
                    draw.ellipse(rect, outline="#dfeaf5", width=2)
                else:
                    for l in range(0, 360, 45):
                        draw.arc(rect, start=l, end=l + 25, fill=AMBER, width=3)
        credible = metric_pose(fit) is not None
        color = MINT if credible else (AMBER if fit is not None else "#ff9698")
        label = (
            "图像位置和深度"
            if credible
            else "仅图像位置"
            if fit is not None
            else "拒绝这一帧"
        )
        put(x + 22, 704, label, 24, color, "bold")
        put(x + 22, 751, notes[j], 18, LIGHT)
        stat = item["rows"][k]
        put(x + 22, 808, "图像通过", 18, MUTED)
        put(x + 355, 808, f"{stat['uv_count']:,} / {n:,}", 21, color, "mono", "rm")
    draw.line((52, 900, 1628, 900), fill=RULE, width=2)
    put(52, 945, "控制规则", 22, MINT, "bold")
    put(
        199,
        945,
        "每圈取最近三帧，至少两帧可信才纠偏。信息不足就按盲操轨迹继续，不沿用旧坐标。",
        23,
        LIGHT,
    )
    put(52, 1006, "检验范围", 22, MUTED, "bold")
    put(
        199,
        1006,
        f"每类 {n:,} 帧。{len(item['rows'])} 类仿真检查中，通过的投影未出现头尾颠倒。深度结果不进入控制器。",
        22,
        MUTED,
    )
    board.save(DIR / "occlusion.png")


if __name__ == "__main__":
    diagram()
