"""Pack a local comparison of plans, individual continuations and external cues."""

import argparse
import json
from pathlib import Path

import numpy as np
from thumb_defer_compare import NONE, alternatives
from thumb_defer_evidence import plain
from thumb_defer_live import edition
from thumb_defer_memory import select
from thumb_defer_sim import data
from thumb_defer_source import CLOCKS, DEST, inputs
from thumb_defer_transfer import choices
from thumb_room_census import SUBSTEPS
from thumb_room_motion import SHIFTS
from thumb_room_movie import PREP
from thumb_signal_motion import ARMS
from thumb_signal_trials import INNER
from thumb_signal_trials import pairs as new_cases

LABELS = {
    "fixed_0": "按期松夹 · 原策略",
    "gain": "主对照 · 按预计收益申请",
    "fixed_aim": "事后对照 · 按期只用 aim",
    "local": "主对照 · 最多 5 ms",
    "risk": "主对照 · 按失败风险申请",
    "ready": "主对照 · 预先给足时间",
    "included": "探索 · 下层见过起点",
    "fresh": "探索 · 只用较晚一批练习",
    "excluded": "探索 · 留出后按收益申请",
    "excluded_local": "留出 · 最多 5 ms",
    "excluded_denied": "留出 · 按时拒绝",
    "excluded_silent": "留出 · 不答复",
    "excluded_last": "留出 · 等答复，耗时 25 ms",
    "excluded_expired": "留出 · 等答复，耗时 26 ms",
    "excluded_reply_-20_free_25": "留出 · 可先松夹，耗时 25 ms",
    "excluded_later": "留出 · 临松夹再问，耗时 20 ms",
    "excluded_risk": "留出 · 按失败风险申请",
    "excluded_ready": "留出 · 预先给足时间",
    "excluded_photo": "留出 · 给足时间并补拍",
    "excluded_instant": "留出 · 只选退回办法",
    "excluded_time": "留出 · 只改时间",
    **{f"fixed_{w}": f"固定多夹 {w} ms · 原策略" for w in CLOCKS[1:]},
}
FINGERS = {
    "common": "固定一种食指侧摆",
    "per_return": "按退回编号查表",
    "tiny": "4 棵小树 · 18 个输入",
    "early": "提前选择 · 96 个输入",
    "original": "原食指策略",
    "practiced": "等待后另练食指",
    "camera": "另练食指并补拍",
}
SIGNALS = dict(zip(ARMS, ("原动作", "只练准点", "五种时刻混练"), strict=True))
TEMPLATE = Path(__file__).with_suffix(".html")


def pack(g):
    """One integer for all three outcomes. 0 denotes no scored motion."""
    issued = np.isfinite(g[..., 1])
    code = np.where(issued, 32, 0)
    for j in range(5):
        code |= (g[..., j] == 1).astype(int) << j
    assert np.array_equal((code & 1) == 1, g[..., 0] == 1)
    assert not ((~issued) & (code != 0)).any()
    return (code * np.array([1, 64, 4096])).sum(axis=-1)


def entry(g, picks):
    shape = g.shape[:-2]
    degrees = np.rint(np.nan_to_num(g[..., 5:7]) * 10).astype(int).reshape(*shape, 6)
    return np.concatenate((picks, pack(g)[..., None], degrees), axis=-1)


def intent(r):
    # action 0..9, requested, approved, exposed, used, failed to hold, answer.
    return (
        r["action"]
        + 16 * r["asked"].astype(int)
        + 32 * r["permit"].astype(int)
        + 64 * r["capture"].astype(int)
        + 128 * r["seen"].astype(int)
        + 256 * r["veto"].astype(int)
        + 512 * (r["arrived"] != NONE).astype(int)
    )


def settings(row):
    c, _ = row
    return [c[0], c[1], c[2], c[4]]


def held(folder):
    d = data(folder / "test.npz")
    b = data(folder / "transfer_test.npz")
    v = data(folder / "test_view.npz")
    cases = inputs(folder, "test")
    a = alternatives(folder, d, v)
    choices_at = np.stack([intent(a[k]) for k in LABELS], axis=1)
    fp = choices(edition(folder, "practiced")[0], b, v)
    fp.update(select(json.loads((folder / "small.json").read_text()), b))
    fingers = np.stack([fp[k] for k in FINGERS], axis=1)
    g = entry(d["grid"], d["picks"])
    pp = np.empty((len(cases), 7, 2), dtype=int)
    pp[..., 0] = b["program"][:, None]
    pp[..., 1] = np.arange(7)
    strikes = entry(b["grid"], pp)
    h = d["hold"]
    contacts = np.rint(h[..., [0, 1, 2, 3, 6]] * [1000, 10000, 1000, 1, 1]).astype(int)
    groups = {}
    for sub in SUBSTEPS:
        found = []
        for i in np.flatnonzero(d["sub"] == sub):
            assert cases[i][0][0] == d["seed"][i]
            found.append(
                {
                    "id": settings(cases[i]),
                    "p": choices_at[i],
                    "h": contacts[i],
                    "g": g[i].reshape(10, -1),
                    "f": fingers[i],
                    "s": strikes[i],
                    "v": int(np.isfinite(v["extra"][i]).all()),
                }
            )
        groups[sub] = found
    z = json.loads((folder / "summary.json").read_text())
    return {
        "held": groups,
        "census": {int(k): v["census"] for k, v in z["sub"].items()},
        "primary": z["main"],
        "cross": z["cross"]["n"],
        "audit": z["audit"],
    }


def signal(folder):
    d = data(folder / "cues.npz")
    inner = data(folder / "inner.npz")
    cases = new_cases(folder)
    by_key = {
        (s, t): i
        for i, (s, t) in enumerate(zip(inner["seed"], inner["sub"], strict=True))
    }
    outer = pack(d["grid"])
    middle = pack(inner["grid"])
    groups = {}
    for sub in SUBSTEPS:
        found = []
        for i in np.flatnonzero(d["sub"] == sub):
            assert cases[i][0][0] == d["seed"][i]
            j = by_key.get((d["seed"][i], sub))
            cells = np.full((len(ARMS), 21), -1, dtype=int)
            cells[:, CLOCKS] = outer[i].T
            if j is not None:
                cells[:, INNER] = middle[j].T
            found.append({"id": settings(cases[i]), "grid": cells})
        groups[sub] = found
    report = json.loads((folder / "summary.json").read_text())
    return {"signal": groups, "general": report["sub"], "spot": report["rust"]}


def write(out, payload, verify=False):
    values = {
        "choices": LABELS,
        "finger": FINGERS,
        "signals": SIGNALS,
        "shifts": SHIFTS,
        "prep": PREP,
    } | payload
    wire = json.dumps(
        values,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=plain,
    )
    raw = TEMPLATE.read_text()
    assert raw.count("@@PAYLOAD@@") == 1
    result = raw.replace("@@PAYLOAD@@", wire.replace("<", r"\u003c"))
    if verify:
        if out.read_text() != result:
            raise ValueError("stale offline report")
    else:
        out.write_text(result)
    print(out, len(result.encode()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=DEST)
    p.add_argument("--signal", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    write(
        a.out or a.folder / "index.html",
        held(a.folder) | signal(a.signal or a.folder.parent / "thumb_signal"),
        a.verify,
    )
