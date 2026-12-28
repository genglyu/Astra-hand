"""Replay one loaded extreme per hand with the two contact paths independently interrupted."""

import argparse
import csv
import hashlib
from dataclasses import asdict, dataclass, replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np
from glove_balance import weights
from glove_buffer import Hardware
from glove_contact import Gauge, simulate
from glove_coupling import START, TRANSFER_MS, Probe, Transfer
from glove_cycles import block
from glove_isolation import OUT
from glove_model import write_json
from glove_phase import DIGIT

FIRST = START + TRANSFER_MS - 4
HOLD = 5700
TABLE = Path(__file__).resolve().parents[1] / "reports/elastic/coupling.csv"
DEST = OUT / "paths"
MASKS = ("normal", "no_digits", "no_load", "neither")


@dataclass(frozen=True)
class Mount(Hardware):
    split_palm: bool = False
    split_reference: bool = False


class HalfTransfer(Transfer):
    """Same 50% reserve as the original-hand powered grip baseline."""

    def apply(self, y, i, previous, ff):
        u, effort, count = super().apply(y, i, previous, ff)
        return 0.5 * u + 0.5 * self.original, 0.5 * effort + 0.5 * self.bias, count


class CutPath(Gauge):
    """Only change the collision masks between the chosen bodies after seating."""

    def __init__(self, m, n, *, axis, mask):
        super().__init__(m, False)
        self.mask = mask
        self.src = int(DIGIT[axis]) + 1
        self.other = (self.label > 0) & (self.label < 6) & (self.label != self.src)
        self.hand = self.label == self.src
        self.data = {"path_force": np.zeros((n, 3)), "bias_trace": np.zeros((n, 22))}
        if m.npair or any(
            np.any(x != 1)
            for x in (
                m.geom_contype,
                m.geom_conaffinity,
                m.body_contype,
                m.body_conaffinity,
            )
        ):
            raise ValueError("This probe expects the Wave scene with uniform masks")
        if not np.all(self.label[m.jnt_bodyid[:22]] == DIGIT + 1):
            raise ValueError("Ambiguous finger assignment")

    def inspect(self, m, d, i):
        if i < FIRST - 1:
            return
        if i == FIRST - 1:
            if self.mask:
                # Only source (1) against excluded (2) loses contact. All
                # remaining bodies (3) share a bit with both categories.
                excluded = (
                    self.other.copy() if self.mask & 1 else np.zeros(m.nbody, bool)
                )
                excluded[self.gauge] = bool(self.mask & 2)
                bits = np.where(self.hand, 1, np.where(excluded, 2, 3))
                m.body_contype[:] = m.body_conaffinity[:] = bits
                m.geom_contype[:] = m.geom_conaffinity[:] = bits[m.geom_bodyid]
            return
        self.data["bias_trace"][i] = d.qfrc_bias[:22]
        for k in range(d.ncon):
            a, b = self.axes[d.contact[k].geom]
            if self.hand[b]:
                a, b = b, a
            if self.hand[a] and self.other[b]:
                j = 0
            elif self.hand[a] and b == self.gauge:
                j = 1
            elif (a == self.gauge and self.other[b]) or (
                b == self.gauge and self.other[a]
            ):
                j = 2
            else:
                continue
            mj.mj_contactForce(m, d, k, self.force)
            self.data["path_force"][i, j] += self.force[0]


def replay(job, *, record_trace=False, stock=False):
    spec, row, mask, roots = job
    axis, sign = int(row["axis"]), float(row["sign"])
    base = Mount(
        **asdict(spec),
        thumb=0.5,
        springs=True,
        ratios=weights(),
        buffer=True,
        split_palm=roots in ("plant", "both"),
        split_reference=roots in ("reference", "both"),
    )
    c = replace(
        base,
        control="capped",
        mode="powered",
        duration=HOLD * 0.001,
        system="spiral",
        model="memory",
        damper=1.0,
        close="guard",
        release="recover",
    )
    assert c.seed == int(row["seed"])
    if stock:
        if roots != "both" or record_trace:
            raise ValueError("Stock probes use the separate fixed roots")
        c = replace(
            c,
            system="stock",
            springs=False,
            damper=0.0,
            buffer=False,
            ratios=None,
            thumb=1.0,
        )

    def trial(step):
        request = Probe(np.deg2rad(step), row["policy"], HOLD, axis, timing=c)
        if stock:
            request.transfer = HalfTransfer()
        return simulate(
            c,
            sequence=request,
            record=partial(CutPath, axis=axis, mask=mask),
        )

    base_info, b = trial(0.0)
    test_info, t = trial(sign)
    other = DIGIT != DIGIT[axis]
    w = slice(FIRST, t["stop"])
    packed = hashlib.sha256()
    for name in ("q", "vel", "command", "feed", "passive", "tau"):
        end = FIRST + int(name == "q")
        np.testing.assert_array_equal(b[name][:end], t[name][:end])
        packed.update(b[name][:end])
    np.testing.assert_array_equal(b["command"][w, other], t["command"][w, other])
    x = t["q"][w] - b["q"][w]
    change = np.rad2deg(x[:, :22])
    j = int(np.argmax(np.where(other, abs(change).max(0), -1)))
    k = int(np.argmax(abs(change[:, j])))
    force = np.maximum(b["path_force"][w].max(0), t["path_force"][w].max(0))
    if (mask & 1 and force[0]) or (mask & 2 and force[1]):
        raise ValueError("Contact remained on a disconnected path")

    def change_on_others(key):
        return abs(t[key][w, other] - b[key][w, other]).max(1)

    trace = change_on_others("bias_trace")
    first = np.flatnonzero(trace)
    result = {
        "roots": roots,
        "policy": row["policy"],
        "case": row["case"],
        "seed": c.seed,
        "axis": axis,
        "sign": sign,
        "mode": MASKS[mask],
        "before_sha256": packed.hexdigest(),
        "other_command_deg": float(np.rad2deg(change_on_others("command").max())),
        "first_other_bias_ms": int(first[0]) if len(first) else -1,
        "first_other_bias_Nm": float(trace[first[0]]) if len(first) else 0.0,
        "peak_other_feed_Nm": float(change_on_others("feed").max()),
        "peak_other_passive_Nm": float(change_on_others("passive").max()),
        "peak_other_velocity_rad_s": float(change_on_others("vel").max()),
        "actual_deg": sign * float(change[-250:, axis].mean()),
        "peak_other_deg": float(abs(change[k, j])),
        "largest_other_axis": j,
        "peak_delay_ms": k,
        "delta_object_mm": float(1e3 * np.linalg.norm(x[:, 22:25], axis=1).max()),
        "peak_other_torque_Nm": float(
            abs(t["tau"][w, other] - b["tau"][w, other]).max()
        ),
        "digit_pair_peak_N": float(force[0]),
        "digit_load_peak_N": float(force[1]),
        "other_load_peak_N": float(force[2]),
        "both_retained": bool(base_info["retained"] and test_info["retained"]),
    }
    if stock:
        col = 1 + int(DIGIT[axis])
        result.update(
            system=c.system,
            before_force_N=float(b["contacts"][FIRST - 100 : FIRST, col].mean()),
            spring_Nm=float(max(abs(r["passive"]).max() for r in (b, t))),
            reserve_pct=50,
            before_other_N=float(
                b["contacts"][FIRST - 100 : FIRST, 1:6].sum(1).mean()
                - b["contacts"][FIRST - 100 : FIRST, col].mean()
            ),
            commanded_deg=float(
                np.rad2deg(
                    sign * (t["command"][w, axis][-1] - b["command"][w, axis][-1])
                )
            ),
        )
        if result["spring_Nm"]:
            raise ValueError("Original hand has a hidden passive element")
    if record_trace:
        # The trace is relative to the separate zero-command replay of this mask.
        if row["case"] != "014_01" or row["policy"] != "pad" or roots != "both":
            raise ValueError("The trace uses the compensated thumb pulse only")
        name = DEST / (MASKS[mask] + ".npz")
        name.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            name,
            ms=np.arange(len(change)),
            thumb_ref_deg=np.rad2deg(t["command"][w, axis] - b["command"][w, axis]),
            thumb_deg=change[:, axis],
            object_mm=1000 * np.linalg.norm(x[:, 22:25], axis=1),
            middle_ref_deg=np.rad2deg(t["command"][w, 12] - b["command"][w, 12]),
            middle_deg=change[:, 12],
            middle_motor_Nm=t["tau"][w, 12] - b["tau"][w, 12],
            middle_spring_Nm=t["passive"][w, 12] - b["passive"][w, 12],
            middle_contact_N=t["contacts"][w, 3] - b["contacts"][w, 3],
            posture=t["q"][FIRST + k],
            peak=k,
        )
    if roots == "shared" and not mask:
        for field in (
            "peak_other_deg",
            "delta_object_mm",
            "peak_other_torque_Nm",
            "actual_deg",
            "largest_other_axis",
        ):
            np.testing.assert_allclose(
                result[field], float(row[field]), rtol=0.0, atol=1e-10
            )
    return result


def tasks():
    with TABLE.open() as f:
        rows = list(csv.DictReader(f))
    for i, c in block("cylinder", 12, 50937417):
        for policy in ("pad", "seated"):
            candidates = (
                r
                for r in rows
                if r["run"] == "buffered_" + policy
                and int(r["seed"]) == c.seed
                and float(r["target_before_N"]) > 0.1
            )
            worst = max(candidates, key=lambda r: float(r["peak_other_deg"]))
            for roots in ("shared", "both"):
                for mask in range(4):
                    yield c, worst, mask, roots
            if (policy, worst["case"]) in (("seated", "010_09"), ("pad", "016_18")):
                for roots in ("plant", "reference"):
                    yield c, worst, 3, roots


def main(jobs, stock=False):
    data = []
    selected = (job for job in tasks() if not stock or job[-1] == "both")
    with get_context("spawn").Pool(jobs) as pool:
        for v in pool.imap(partial(replay, stock=stock), selected):
            data.append(v)
            if v["mode"] == MASKS[-1] and v["roots"] in ("shared", "both"):
                if len({r["before_sha256"] for r in data[-4:]}) != 1:
                    raise ValueError("Different pre-intervention trajectories")
                print(
                    v["roots"],
                    v["case"],
                    v["policy"],
                    *[round(x["peak_other_deg"], 8) for x in data[-4:]],
                    flush=True,
                )
    assert len(data) == (96 if stock else 196)
    write_json(DEST / ("stock.json" if stock else "metrics.json"), data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace", action="store_true")
    mode.add_argument("--stock", action="store_true")
    opt = parser.parse_args()
    if opt.trace:
        for job in tasks():
            _, row, mask, roots = job
            if roots == "both" and row["case"] == "014_01" and row["policy"] == "pad":
                result = replay(job, record_trace=True)
                print(result["mode"], result["peak_other_deg"])
    else:
        main(opt.jobs, opt.stock)
