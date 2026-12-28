"""Separate finger withdrawal from the torque needed at the stationary target."""

import argparse
import hashlib
from dataclasses import asdict, dataclass
from multiprocessing import get_context

import numpy as np
from glove_accuracy import dwell_stats
from glove_cycles import block
from glove_isolation import OUT
from glove_model import write_json
from glove_reopen import Reopen, conditions, metrics
from glove_reserve import collect
from glove_trim import START


@dataclass(frozen=True)
class Terminal(Reopen):
    stop_settle: str | None = None


def measurements(c, x, r):
    row = metrics(c, x, r)
    b = r["stop"]
    p = b + START

    def digest(a):
        return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

    q = r["q"]
    cmd = r["command"]
    tau = r["tau"]
    residual = np.rad2deg(q[p:-1, :22] - r["ref"][p:])
    err = abs(residual).max(1)
    over = np.flatnonzero(err > 0.10)
    motion = np.diff(tau[p - 1 :], axis=0)
    spectrum = dwell_stats(
        None, residual[-600:], np.rad2deg(r["vel"][-600:, :22]), np.arange(22)
    )
    unchanged = np.setdiff1d(np.arange(22), [4, 11, 15, 20])
    curve = residual.reshape(-1, 20, 22)
    row.update(
        other_positions_sha256=digest(q[p:, unchanged]),
        other_motors_sha256=digest(tau[p:, unchanged]),
        other_commands_sha256=digest(cmd[p:, unchanged]),
        peak_amp_deg=spectrum["peak_amp_deg"],
        peak_hz=spectrum["peak_hz"],
        peak_joint=spectrum["peak_joint"],
        errors_20ms_deg=np.max(abs(curve), axis=(1, 2)).tolist(),
        release_pose_sha256=digest(q[: p + 1]),
        release_drive_sha256=digest(tau[:p]),
        command_sha256=digest(cmd),
        unchanged_target_deg=float(np.rad2deg(np.ptp(r["ref"][p:], axis=0)).max()),
        effort_upto_Nm2s=float((tau[b:p] ** 2).sum() * 0.001),
        effort_after_Nm2s=float((tau[p:] ** 2).sum() * 0.001),
        max_after_deg=float(err.max()),
        load_after_N=float(r["contacts"][p:, :6].sum(1).max()),
        inter_after_N=float(r["inter"][p:].sum(1).max()),
        moving_step_Nm=float(abs(np.diff(tau[b - 1 : p], axis=0)).max()),
        tail_step_Nm=float(abs(motion).max()),
        last_over_0_10_ms=int(over[-1] + 1) if len(over) else 0,
        early_ms_before_tail=int(len(err) - 600),
        worst_tail_velocity_deg_s=float(np.rad2deg(abs(r["vel"][-600:, :22]).max())),
    )
    if len(err) < 600 or not np.isclose(
        row["effort_upto_Nm2s"] + row["effort_after_Nm2s"],
        float((tau[b:] ** 2).sum() * 0.001),
        atol=1e-12,
    ):
        raise ValueError("Incomplete release")
    return row


def task(job):
    i, c, mode, pct, method = job
    orig = conditions(c, mode, pct, method == "all")
    t = Terminal(
        **asdict(orig), stop_settle=method if method in ("late", "local") else None
    )
    v = collect(
        t, "fitted", 0, clearance=None if t.off else True, diagnose=measurements
    )
    return f"{i:03}_{mode}_{pct}_{method}", v


def main(opt):
    pilot = opt.phase == "tune"
    cells = block("cylinder", 2 if pilot else 16, 97164825 if pilot else 15479310)
    out = OUT / "buffer" / ("settle_" + opt.phase)
    jobs = [
        (i, c, mode, pct, method)
        for i, c in cells
        for mode in (("powered", "sudden") if pilot else ("powered", "fade", "sudden"))
        for pct in (80, 100, 120)
        for method in ("raw", "all", "late", "local")
    ]
    rows = {}
    with get_context("spawn").Pool(opt.jobs) as pool:
        for key, v in pool.imap_unordered(task, jobs):
            rows[key] = v
            write_json(out / (key + ".json"), v)
            print(
                len(rows),
                key,
                v["opened"],
                *[
                    round(v[k], 6)
                    for k in (
                        "reopen_max_abs_deg",
                        "reopen_max_pp_deg",
                        "max_after_deg",
                        "reopen_Nm2s",
                        "last_over_0_10_ms",
                        "tail_step_Nm",
                        "unchanged_target_deg",
                        "load_after_N",
                    )
                ],
                flush=True,
            )
    for key, v in rows.items():
        base = rows[key.rsplit("_", 1)[0] + "_raw"]
        if any(v[k] != base[k] for k in ("drive_sha256", "posture_sha256")):
            raise ValueError(f"Changed hold {key}")
        if not key.endswith("_all") and any(
            v[k] != base[k] for k in ("release_pose_sha256", "release_drive_sha256")
        ):
            raise ValueError(f"Changed withdrawal {key}")
    write_json(out / "metrics.json", dict(sorted(rows.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("tune", "test"))
    p.add_argument("--jobs", type=int, default=3)
    main(p.parse_args())
