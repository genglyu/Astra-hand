"""Pack the binary success grid and actual decisions for offline exploration."""

import argparse
import json
from pathlib import Path

import numpy as np
from thumb_relook_audit import rows
from thumb_room_census import SUBSTEPS
from thumb_room_evidence import decisions
from thumb_room_grid import dataset, load
from thumb_room_live import LIVE
from thumb_room_motion import SHIFTS
from thumb_room_movie import ORDER, select
from thumb_room_policy import METHODS, PROFILES, choices, frozen
from thumb_room_refine import NATIVE, SCHEDULE, STUDY, reference
from thumb_room_refine import verify as verify_schedule
from thumb_room_sim import DENSE, EFFECTS, STEPS
from thumb_room_stress import manifest, verify
from thumb_room_warning import scores, threshold

LABELS = {
    "old": "原局部策略",
    "raw_pose": "只练姿势",
    "fixed": "固定搭配",
    "plain": "固定退回再选拨法",
    "pose": "练姿势再选拨法",
    "wide": "按后续表现固定退回",
    "retune": "旧退回再选拨法",
    "aim": "按最佳搭配选退回",
    "options": "按可用拨法选退回",
    "early": "提前选完",
    "compact": "四棵浅树",
    "calibrated": "校准选项",
}
TEMPLATE = Path(__file__).with_name("thumb_room_page.html")
METRICS = (
    "n",
    "three",
    "miss",
    "count",
    "nominal",
    "invalid",
    "unknown",
    "any_limit",
    "whole_ok",
    "starts",
    "first",
    "regrip",
    "nine",
    "gusts",
)


def packed(d, m):
    """A bit per strike and speed. Three consecutive bits are nominal, -1, +1."""
    assert tuple(LABELS) == METHODS
    ok = d["grid"][..., 0].astype(int)
    code = ok.reshape(*ok.shape[:2], 21) @ (1 << np.arange(21))
    np.testing.assert_array_equal(
        (code[..., None] >> np.arange(21)) % 2, ok.reshape(*ok.shape[:2], 21)
    )
    g = d["hand"]
    state = np.where(
        g[..., 0] == 0,
        0,
        np.where(g[..., 1] == 0, 1, np.where(d["history"][:, None], 3, 2)),
    )
    panels = np.stack(
        (code, np.rint(g[..., 2] * 1000), np.rint(g[..., 11] * 100), state), axis=-1
    ).astype(int)
    picks = np.stack(
        [choices(m, name, d) @ np.array([7, 1]) for name in METHODS], axis=1
    )
    data = {k: [] for k in SUBSTEPS}
    for i, sub in enumerate(d["sub"]):
        data[int(sub)].append(
            [int(d["seed"][i]), panels[i].tolist(), picks[i].tolist()]
        )
    return data


def checks(folder, d, m, cases):
    """Add actual-choice evidence only. The user can still probe the 7 x 3 grid."""
    extra = verify(load(folder / "stress.npz"), d, manifest(d, m))
    ok = extra[..., 0].astype(int)
    # Increasing speeds, then both winds. The central wind repeats the nominal run.
    assert len(DENSE) == 9 and ok.shape[-1] == 12
    bits = ok[..., [*np.argsort(DENSE), 10, 11]] @ (1 << np.arange(11))
    np.testing.assert_array_equal((bits >> 4) % 2, ok[..., 9])
    path = verify_schedule(load(folder / "refine.npz"), reference(d, m))
    fine = path[..., 0].astype(int).sum(-1)
    _, prior = scores(dataset(folder, "calibration"), m)
    _, current = scores(d, m)
    low = np.stack(
        [y < threshold(z) for y, z in zip(current, prior, strict=True)], axis=1
    )
    for sub, data in cases.items():
        ids = np.flatnonzero(d["sub"] == sub)
        for k, (i, row) in enumerate(zip(ids, data, strict=True)):
            assert row[0] == d["seed"][i]
            row.extend(
                [
                    bits[i].tolist(),
                    low[i].tolist(),
                    fine[k].tolist() if sub == NATIVE else [],
                ]
            )


def payload(folder):
    d, m = dataset(folder, "assessment"), frozen(folder)
    cases = packed(d, m)
    checks(folder, d, m, cases)
    groups = {k: {} for k in SUBSTEPS}
    stress = {(int(r["sub"]), r["method"]): r for r in rows(folder, "stress.csv")}
    for r in rows(folder, "results.csv"):
        s, name = int(r["sub"]), r["method"]
        extra = stress[s, name]
        assert all(r[k] == extra[k] for k in ("three", "n", "unknown", "nominal"))
        stats = {k: int((r | extra)[k]) for k in METRICS}
        for key in ("prep_rad", "travel_rad"):
            stats[key] = f"{float(r[key]):.3f}" if r[key] else "—"
        assert len(cases[s]) == stats["n"]
        groups[s][name] = stats
    plans = [decisions(d, m, name) for name in ("plain", "options")]
    selected = [
        (i, name, a, k)
        for i in select(d, plans)
        for name, a in zip(("plain", "options"), plans, strict=True)
        for k in ORDER
    ]
    keys = []
    for r, (i, name, a, k) in zip(rows(folder, "examples.csv"), selected, strict=True):
        p, j = a["program"][i], a["finger"][i]
        assert (int(r["sub"]), int(r["seed"])) == (2, d["seed"][i])
        assert (r["method"], int(r["program"]), int(r["finger"])) == (name, p, j)
        assert int(r["delta_mm_s"]) == STEPS[k] and int(r["available"]) == a["count"][i]
        np.testing.assert_array_equal(
            [float(r[key]) for key in EFFECTS], d["grid"][i, p, j, k]
        )
        keys.append((int(r["sub"]), int(r["seed"])))
    return {
        "labels": LABELS,
        "refined": STUDY,
        "schedule": SCHEDULE,
        "live": (*LIVE, m["selected"]),
        "shifts": SHIFTS,
        "groups": groups,
        "calibrated": m["selected"],
        "profiles": PROFILES,
        "cases": cases,
        "examples": list(dict.fromkeys(keys)),
    }


def render(data, out):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    source = TEMPLATE.read_text()
    if "<" in raw or source.count("__ROOM_PAYLOAD__") != 1:
        raise ValueError("invalid offline report payload")
    (out / "index.html").write_text(source.replace("__ROOM_PAYLOAD__", raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    render(payload(a.folder), a.folder)
