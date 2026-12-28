"""Bumpless release after a powered grip. No contact or object feedback."""

import argparse
import hashlib
from dataclasses import asdict, replace
from multiprocessing import get_context

import numpy as np
from glove_accuracy import STEP, minimum_jerk, reference_model
from glove_contact import CUT, simulate
from glove_cycles import Monitor, block
from glove_isolation import OUT
from glove_model import write_json
from glove_phase import DIGIT
from glove_support import Support
from glove_thumb import Sample, summarize
from spin import SPEED


class Relax(Support):
    step_clearance = False
    edge_only = False
    guard_extra = False
    allow_rebound = False

    def __init__(self, c, policy, method):
        super().__init__(round(1000 * c.duration), timing=c, policy=policy)
        self.method = method
        self.travel = reference_model(True)[0].jnt_range[:22].copy()
        self.correction = np.zeros(22)
        self.advance = np.zeros(22)

    def opening(self, measured):
        q, v, a = super().opening(measured)
        if self.method not in ("advance", "early", "short"):
            return q, v, a
        return self.advance_from_limits(measured, q, v, a)

    def reserve_clearance(self, path, delta, near, edge, width):
        """Veto only extra travel that consumes the planned finger clearance.

        Use the same nominal model and time grid as the initial planner.
        The only options for an eligible axis are the edge of the unloaded
        stop or up to one more stop width along its own requested motion.
        """
        distance = edge.copy()
        distance[near] += np.sign(delta[near]) * np.minimum(
            width, abs(delta[near] - edge[near])
        )
        ticks = np.arange(0, len(path), 40)
        # The path is already stationary for much of the tail.
        ticks = ticks[np.any(path[ticks] != path[-1], axis=1)]
        scale = np.zeros((len(ticks), len(delta)))
        scale[:, near] = (
            minimum_jerk(ticks[:, None], 280.0)[0]
            - (path[ticks][:, near] - path[0, near]) / delta[near]
        )
        while np.any(distance != edge):
            veto = np.zeros(len(delta), dtype=bool)
            for q, row in zip(path[ticks], scale, strict=True):
                point = q + row * distance
                addition = row * (distance - edge)
                # The extrapolated pose is checked in the replica only.
                # It is never sent as a command or used as a joint reading.
                probes = (point, point + addition) if self.allow_rebound else (point,)
                for probe in probes:
                    for (a, b), (gap, normal) in self.model.rows(probe, 1.3).items():
                        if self.model.palm[a] or self.model.palm[b]:
                            continue
                        margin = (
                            1.3
                            if self.model.thumb[a] != self.model.thumb[b]
                            else 0.55 * 1.3
                        )
                        if gap < margin:
                            veto |= normal * addition < -1e-10
            if not np.any(veto):
                break
            distance[veto] = edge[veto]
        return distance

    def advance_from_limits(self, measured, q, v, a):
        self.advance.fill(0.0)
        # Restore motion away from an end stop early, during unloading, using
        # only the measured position and the same joint's requested travel.
        # The remainder of its original curve stays synchronized.
        m = np.deg2rad(2.0)
        step_distance = SPEED * (0.001 * STEP)
        if self.step_clearance:
            m = np.maximum(m, step_distance)
        delta = q[-1] - q[0]
        near = ((measured < self.travel[:, 0] + m) & (delta > 0.0)) | (
            (measured > self.travel[:, 1] - m) & (delta < 0.0)
        )
        distance = delta.clip(-np.deg2rad(4.0), np.deg2rad(4.0))
        if self.edge_only:
            # Retreat only as far as the nominal compression zone extends.
            # Axes without a stop retain their original timing.
            from glove_hysteresis import StopBuffer
            from glove_preload import ASSISTED

            lo, hi = self.travel.T
            width = StopBuffer.travel
            cap = np.where(delta > 0, lo + width - q[0], q[0] - hi + width)
            distance = np.sign(delta) * np.minimum(abs(distance), np.maximum(0.0, cap))
            near &= np.isin(np.arange(len(delta)), np.r_[ASSISTED, StopBuffer.axis])
            near &= abs(distance) > 1e-10
            if self.guard_extra:
                distance = self.reserve_clearance(q, delta, near, distance, width)
        self.advance[near] = distance[near]
        frac = distance[near] / delta[near]
        time = np.arange(len(q))[:, None]
        span = 280.0
        if self.step_clearance:
            # One nominal command period at this axis' own speed limit. Leave
            # the timing on the lower-speed axes exactly as it was.
            span = np.where(step_distance[near] > np.deg2rad(2.0), 160.0, 280.0)
        s, d, dd = minimum_jerk(time, span)
        q[:, near] = (
            q[0, near] + (q[:, near] - q[0, near]) * (1 - frac) + s * distance[near]
        )
        v[:, near] = v[:, near] * (1 - frac) + d * distance[near]
        a[:, near] = a[:, near] * (1 - frac) + dd * distance[near]
        return q, v, a

    def on_release(self, ctl, angle, j, previous, bias, target, torque):
        if self.method in ("step", "early"):
            return target, torque
        if j == 0:
            self.before = previous.copy()
            self.offset = bias.copy()
        # Blend the old equilibrium and new reference independently.
        # Avoid sudden loss of load-induced motor torque on the first tick.
        blend = {"advance": 140, "ramp": 140, "short": 40, "quick": 40}.get(
            self.method, 320
        )
        if j < blend:
            t = minimum_jerk(j, blend)[0]
            target = self.before * (1 - t) + target * t
            torque = self.offset * (1 - t) + torque * t
        if self.method == "margin" and j < 800:
            # Near a physical stop, use only this encoder's filtered distance.
            # The margin decays before the fingers approach full extension.
            if j == 0:
                self.measured = angle.copy()
            self.measured += 0.20 * (angle - self.measured)
            gap = np.deg2rad(1.25)
            low = self.travel[:, 0] + gap
            high = self.travel[:, 1] - gap
            error = self.measured.clip(low, high) - self.measured
            correction = (2.0 * ctl.kp * error).clip(
                -0.08 * ctl.limit, 0.08 * ctl.limit
            )
            fraction = 1.0 - minimum_jerk(max(j - 400, 0), 400)[0]
            if j < 64:
                fraction *= minimum_jerk(j, 64)[0]
            self.correction = np.maximum(self.correction, abs(fraction * correction))
            torque = torque + fraction * correction
        return target, torque.clip(-ctl.limit, ctl.limit)


def trial(c, p, method):
    seq = Relax(c, p, method)
    x, r = simulate(c, sequence=seq, record=Monitor)
    a = CUT + 1500
    detail = summarize(
        {
            "static_cost_Nm2": float(
                np.sum(r["tau"][a : r["stop"]] ** 2, axis=1).mean()
            ),
            "motor_rms_Nm": np.sqrt(
                np.mean(r["tau"][a : r["stop"]] ** 2, axis=0)
            ).tolist(),
        },
        r,
    )
    b = int(r["stop"])
    q = r["q"][:, :22]
    low, high = seq.travel.T
    excess = np.rad2deg(np.maximum(low - q, q - high)).clip(min=0)
    effort = np.diff(r["tau"][b - 1 : b + 800], axis=0)
    f = r["inter"][b:].sum(1)
    costs = (r["tau"][a:b] ** 2).sum(1)

    def signature(data):
        return hashlib.sha256(np.ascontiguousarray(data)).hexdigest()

    out = {
        "start_sha256": signature(r["q"][: b + 1]),
        "angle_command_sha256": [
            signature(r["command"][b:, DIGIT == i]) for i in range(5)
        ],
        "method": method,
        "policy": p,
        "test": x["test"],
        "static_cost_Nm2": float(np.mean(costs)),
        "pre_excess_deg": float(excess[: b + 1].max()),
        "release_excess_deg": float(excess[b + 1 :].max()),
        "first_excess_ms": int(np.argmax(excess[b:].max(1) > 0.0))
        if excess[b + 1 :].max() > 0.0
        else None,
        "release_axis": int(np.argmax(excess[b + 1 :].max(0)))
        if excess[b + 1 :].max() > 0.0
        else -1,
        "release_stop_Nm": float(r["stops"][b:].max()),
        "jump_Nm": float(np.max(np.abs(effort[0]))),
        "peak_step_Nm": float(np.max(np.abs(effort))),
        "release_angle_change_peak_deg": float(
            np.rad2deg(np.max(np.abs(q[b : b + 400] - q[b])))
        ),
        "inter_peak_N": float(f.max()),
        "inter_after_400ms_N": float(f[400:].max()),
        "inter_impulse_Ns": float(0.001 * np.sum(f)),
        "release_speed_ratio": float((abs(r["vel"][b:]) / SPEED).max()),
        "correction_Nm": seq.correction.tolist(),
        "advance_deg": np.rad2deg(seq.advance).tolist(),
        **detail,
        **{
            k: x[k]
            for k in (
                "retained",
                "aligned",
                "opened",
                "depth_after_release_mm",
                "rotation_deg",
                "drift_mm",
                "clear_ms",
                "firmware_violations",
                "actuator_replay_error_Nm",
                "external",
                "saturated",
            )
        },
    }
    return out, r


def run(args):
    root, i, seed, percent, seconds, method, policy = args
    spec = dict(block("cylinder", i + 1, seed))[i]
    c = Sample(
        **asdict(
            replace(
                spec,
                control="balanced",
                duration=seconds,
                system="spiral",
                close="guard",
                release="recover",
                damper=1.0,
                feedback_ms=230,
                blend_ms=150,
                mode="powered",
                fade_ms=0,
            )
        ),
        thumb=percent / 100,
    )
    x, r = trial(c, policy, method)
    name = f"{i:03}_{policy}{percent:03}_{method}"
    write_json(root / (name + ".json"), x)
    if i == 0:
        b = int(r["stop"])
        w = slice(b - 200, b + 1700)
        np.savez_compressed(
            root / (name + ".npz"),
            q=r["q"][w, :22],
            tau=r["tau"][w],
            u=r["command"][w],
            ff=r["feed"][w],
            stops=r["stops"][w],
            normal=r["contacts"][w, :6].sum(1),
            inter=r["inter"][w].sum(1),
        )
    return name, x


def main(o):
    root = OUT / o.run / "release"
    root.mkdir(parents=True, exist_ok=True)
    tasks = [
        (root, i, o.seed, percent, o.seconds, method, p)
        for i in range(o.n)
        for percent in o.thumb
        for method in o.methods
        for p in o.policies
    ]
    results = {}
    with get_context("spawn").Pool(o.jobs) as pool:
        for name, x in pool.imap_unordered(run, tasks):
            results[name] = x
            print(
                len(results),
                len(tasks),
                name,
                *[
                    round(x[k], 4)
                    for k in (
                        "pre_excess_deg",
                        "release_excess_deg",
                        "jump_Nm",
                        "peak_step_Nm",
                        "inter_peak_N",
                        "clear_ms",
                        "reopen_max_abs_deg",
                    )
                ],
                flush=True,
            )
    write_json(root / "metrics.json", dict(sorted(results.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=8717308)
    p.add_argument("--run", default="approach")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--thumb", type=int, nargs="+", default=(50,))
    p.add_argument(
        "--methods",
        choices=(
            "step",
            "smooth",
            "margin",
            "advance",
            "early",
            "ramp",
            "short",
            "quick",
        ),
        nargs="+",
        default=("step", "smooth", "margin"),
    )
    p.add_argument(
        "--policies", choices=("transfer", "brace"), nargs="+", default=("transfer",)
    )
    options = p.parse_args()
    if (
        options.n < 1
        or options.seconds < 3
        or not all(0 <= x <= 100 for x in options.thumb)
    ):
        p.error(
            "Expected positive sample count, duration >= 3 and percentage within 0..100."
        )
    main(options)
