"""One servo-controlled pick and place. The block and both sticks are free bodies."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from chop_camera import estimate
from chop_design import GRIP, TAIL_GRIP
from chop_model import EDGE, LENGTH, RADIUS, WEIGHT, model
from chop_plan import BASE, DELTA, DURATION, Planner, angles, retarget, smooth
from hand import axis
from scipy.spatial.transform import Rotation
from t800_model import build
from t800_trial import AR, HAND, check_commands, initial, limits, simulate

# These gains were selected on the full coupled model with three surface
# coefficients. The same motor trace is used regardless of the test surface.
PROFILE = (1.0, 0.13, 0.085, 0.009)
LANDING = {"slow": True, "lower": 0.0015, "drop": (0.0040, 0.0036)}
BALANCED = dict(
    **LANDING, elevation=0.00175, cross=0.00110, profile=(1.0, 0.13, 0.15, 0.009)
)
TAIL = dict(
    **LANDING,
    tail=True,
    elevation=0.00280,
    cross=0.00215,
    profile=(0.96, 0.13, 0.15, 0.009),
    trim=(-0.020, 0.015, 0.010),
)


def motion(ctrl, profile=PROFILE, slow=False, trim=None):
    scale, carry, settle, side = profile
    t = np.arange(0, DURATION, 2)
    w = (
        smooth((t - 725.0) / 465) - smooth((t - 3560.0) / 255)
        if slow
        else smooth((t - 860.0) / 340) - smooth((t - 3460.0) / 260)
    )
    h = np.clip(
        ctrl["u"][None] + w[:, None] * ctrl["du"] * scale, ctrl["lo"], ctrl["hi"]
    )
    near = smooth((t - 2100.0) / 940)
    release = 1.0 - (smooth((t - 3560.0) / 255) if slow else smooth((t - 3450.0) / 260))
    pressure = (carry * smooth((t - 1170.0) / 590) + settle * near) * release
    drive = h + pressure[:, None] * ctrl["du"]
    drive[:, 6] += side * near * release
    if trim is not None:
        # Additional thumb CMC flexion/extension, thumb MCP ab/adduction,
        # and middle PIP flexion. Fade all three out as the sticks open.
        drive[:, [0, 3, 11]] += (smooth((t - 1380.0) / 620.0) * release)[
            :, None
        ] * np.asarray(trim)
    return np.clip(drive, ctrl["lo"], ctrl["hi"]).repeat(4, axis=0)


def reference(path=GRIP, *, reverse=False):
    with np.load(path) as z:
        R = z["R"]
        origin = BASE
        approach = None
        if "work_tip" in z:
            origin = BASE + z["Z"] @ (z["work_tip"] - z["tip"][0]) * 0.001
            approach = z["approach"]
    a = Rotation.from_matrix(R).as_euler("ZYX")
    a[1] -= np.pi / 2
    return angles(
        build("empty", False, dual=False),
        orientation=a,
        origin=origin + DELTA if reverse else origin,
        travel=-DELTA if reverse else DELTA,
        approach=approach,
    )[0]


class Observe:
    def __init__(self, m, n, *, indent=False):
        self.m = m
        self.force = np.zeros((n, 5))
        self.depth = np.zeros((n, 5))
        self.other = set()
        self.ids = np.full(m.ngeom, -1)
        self.ids[
            [m.geom(j).id for j in ["bamboo_near", "bamboo_far", "morsel", "table"]]
        ] = np.arange(4)
        # A shaft may have an additional rounded-square collision hull.
        for j, name in enumerate(("near", "far")):
            self.ids[m.geom_bodyid == m.body(name).id] = j
        self.indent = indent
        self.pad = np.zeros(m.ngeom, bool)
        self.distal = np.full(m.ngeom, -1)
        if indent:
            self.pad_load = np.zeros((n, 4))
        for j in range(m.ngeom):
            if indent:
                self.pad[j] = m.geom(j).name.startswith("pad_")
                body = m.body(m.geom_bodyid[j]).name
                for k, digit in enumerate(("index", "middle", "ring", "pinky")):
                    if body == "right_" + digit + "_DP":
                        self.distal[j] = k
            if m.geom(j).name.startswith("pad_") or m.geom(j).name in (
                "base",
                "table2",
            ):
                self.ids[j] = 3
        self.forcebuf = np.zeros(6)
        self.hand = (m.body("right_hand_C_MC").id, m.body("LINK_HEAD_PITCH").id)

    def __call__(self, i, d):
        for j, c in enumerate(d.contact):
            a, b = c.geom
            u, v = self.ids[a], self.ids[b]
            if v < u:
                a, b, u, v = b, a, v, u
            if v == -1:
                if all(
                    self.hand[0] <= self.m.geom_bodyid[k] < self.hand[1] for k in [a, b]
                ):
                    continue
                self.other.add(tuple(c.geom))
                continue
            if v < 2 and u == -1:
                continue
            if self.indent and self.pad[b] and self.distal[a] >= 0:
                # Only the four distal links may push into the soft strip.
                if c.efc_address >= 0:
                    mj.mj_contactForce(self.m, d, j, self.forcebuf)
                    self.pad_load[i, self.distal[a]] += self.forcebuf[0]
                continue
            if u < 0 or (v == 1 and u == 0):
                self.other.add(tuple(c.geom))
                continue
            k = u if v == 2 else u + 2
            if c.efc_address >= 0:
                mj.mj_contactForce(self.m, d, j, self.forcebuf)
                self.force[i, k] += self.forcebuf[0]
            self.depth[i, k] = max(self.depth[i, k], -c.dist)


class Station:
    def __init__(
        self,
        plan=None,
        path=GRIP,
        weight=WEIGHT,
        visual=False,
        profile=PROFILE,
        drop=(0.0019, 0.0022),
        aim=(0.0, 17.35, 4.75),
        slow=False,
        lower=0.0,
        elevation=0.0,
        cross=0.0,
        tail=False,
        trim=None,
    ):
        if tail:
            path = TAIL_GRIP
        with np.load(path) as data:
            self.ctrl = dict(data)
        self.fingers = motion(self.ctrl, profile, slow, trim)
        self.plan = reference(path) if plan is None else plan
        self.drop = drop
        self.lower = lower
        self.elevation = elevation
        self.cube_yaw_deg = 0.0
        # The placement grid is aligned with the opposition direction of the
        # two tips. The true translation on this grid is unknown to the agent.
        self.Z = self.ctrl["Z"]
        # Shift the reach, not the table or the camera, in the paired experiment.
        self.reach = -(self.Z[:2, 1] * 0.00215) if slow else np.zeros(2)
        self.reach += cross * self.Z[:2, 0]
        work_tip = self.ctrl.get("work_tip", self.ctrl["tip"][0])
        self.prior = BASE + self.Z @ (work_tip + np.array(aim)) * 0.001
        self.goal = self.prior + DELTA
        self.table = self.prior + DELTA * 0.5 - [0.0, 0.0, EDGE * 0.5]
        self.m = model(True, visual, table=self.table, target=self.prior, weight=weight)
        P = Planner(self.m, "walk")
        self.pt, self.U = P.fk(self.plan[0, 0, AR])

    def opening(self, offset):
        at = self.prior + np.r_[offset, 0.0] * 0.001
        pose = self.Z
        if self.cube_yaw_deg:
            pose = (
                self.Z
                @ Rotation.from_euler("z", self.cube_yaw_deg, degrees=True).as_matrix()
            )
        return np.r_[
            self.ctrl["q"],
            self.U.T @ (at - self.pt),
            Rotation.from_matrix(self.U.T @ pose).as_quat(scalar_first=True),
        ]

    def locate(self, offset, cam):
        state = initial(self.m, self.opening(offset), self.plan)
        rgb, R, org = cam.image(state.qpos)
        read = estimate(rgb, R, org, self.prior, self.Z)
        photo = {"rgb": rgb, "rotation": R, "camera": org}
        if read is not None:
            photo.update(read)
        return read, photo

    def run(self, offset=(0, 0), shift=(0, 0), yaw=0.0):
        if not (np.linalg.norm(shift) <= 0.019 and abs(yaw) <= 13.0):
            raise ValueError("Target outside verified working area")
        plan = retarget(
            self.m,
            self.plan,
            shift + self.reach,
            self.drop + self.reach,
            self.lower,
            self.elevation,
            yaw=yaw,
            pickup=self.prior,
            block_shift=shift,
        )
        d = advance(self.m, plan, self.fingers, opening=self.opening(offset))
        d.update(
            center=self.prior,
            offset=offset,
            shift=shift,
            goal=self.goal,
            table=self.table,
        )
        return d


def advance(m, plan, fingers, opening=None, state=None, *, indent=False, guard=None):
    obs = Observe(m, len(fingers), indent=indent)
    d = simulate(
        m, "chop", opening, fingers, plan, monitor=obs, state=state, guard=guard
    )
    qp = d["qpos"]
    obj = qp[:, 58:79].reshape(-1, 3, 7)
    tips = obj[:, :2, :3] + axis(obj[:, :2, 3:]) * (LENGTH / 2 - RADIUS)
    if indent:
        d["pad_load"] = obs.pad_load
    d.update(
        contact_force=obs.force,
        contact_depth=obs.depth,
        tips=tips,
        unexpected=len(obs.other),
    )
    return d


def evaluate(m, d, *, continuation=False):
    u = d["ctrl"]
    q = d["qpos"][:, :79]
    force = d["contact_force"]
    v = d["qvel"][:, :58]
    obj = q[:, -7:]
    step = round(0.001 / d["dt"])
    pos = obj[:, :3]
    height = (pos[:, 2] - pos[0, 2]) * 1e3
    # The cube may already touch the table on one corner before its center
    # reaches nominal rest height. Check the lowest of the eight actual corners.
    orient = Rotation.from_quat(obj[:, 3:], scalar_first=True)
    support_size = np.abs(orient.as_matrix()[:, 2, :]).sum(1) * EDGE * 0.5
    clearance = (pos[:, 2] - support_size - d["table"][2]) * 1e3
    carry = np.flatnonzero(clearance[:-1] > 1.0)
    load = force[:, :2]
    grasp = (load > 0.001).all(1)
    touch = np.flatnonzero(grasp)
    table = np.flatnonzero((force[:, 4] > 0.001) & (np.arange(len(u)) > step * 2600))
    carried = (
        len(carry) and np.all(grasp[carry]) and not np.any(force[carry, 4] > 0.001)
    )
    open_end = bool(not np.any(force[-400 * step :, :2] > 0.001))
    area = np.linalg.norm(pos[-1, :2] - d["goal"][:2]) * 1e3
    landing = float(np.linalg.norm(np.ptp(pos[-300 * step :], axis=0)) * 1e3)
    pocket = np.linalg.norm(np.diff(d["tips"], axis=1)[:, 0], axis=1) * 1e3
    held = d["normal_n"][:, 0:2].sum(2) > 0.005
    errors = check_commands([m.joint(j).name for j in HAND], u[:, :22], d["local"])
    speed = abs(v).max(0) / limits(m)
    excess = np.maximum(
        q[:, :58] - m.jnt_range[:58, 1], m.jnt_range[:58, 0] - q[:, :58]
    )
    depth = d["penetration_m"].max(0) * 1e3
    sat = int(d["clip_count"].sum())
    physical = bool(
        not errors
        and not sat
        and speed.max() < 1.0
        and excess.max() < 1e-5
        and depth[0] < 0.5
        and depth[1] < 0.6
        and depth[2] < 0.2
        and depth[3] < 0.4
        and (continuation or d["penetration_m"][0].max() < 1.0e-7)
        and not d["unexpected"]
        and np.all(held[0 if continuation else 100 * step :])
        and force[:, 2:4].max() < 1.0e-5
        and d["normal_n"][:, 2].max() == 0.0
    )
    ok = bool(
        physical
        and carried
        and len(carry) >= 1500 * step
        and clearance.max() >= 65.0
        and area < 6.0
        and open_end
        and landing < 0.1
        and len(table)
        and touch[-1] >= table[0]
        and abs(clearance[-1]) < 0.1
        and pocket[-1] > 38.0
    )
    d.update(clearance_mm=clearance, gap_mm=pocket, height_mm=height)
    # Audit the distribution of control and support relative to the hand.
    rods = d["local"][:, 22:].reshape(-1, 3, 7)[:, :2]
    ax = axis(rods[:, :, 3:])
    ends = rods[:, :, :3] + ax * (LENGTH * 0.5 - RADIUS)
    disp = np.linalg.norm(ends - ends[800 * step], axis=2) * 1e3
    theta = np.degrees(
        np.arccos(np.clip(np.sum(ax * ax[800 * step], axis=2), -1.0, 1.0))
    )
    roles = np.array([[1, 1, 0, 0, 1, 0], [0, 1, 1, 1, 0, 0]], bool)
    d.update(tip_motion_mm=disp, axis_swing_deg=theta)
    take = slice(800 * step, 3300 * step)
    reach = disp[take].max(0)
    swing = theta[take].max(0)
    participation = (
        (d["normal_n"][carry, :2] > 0.005).mean(0)
        if len(carry)
        else np.zeros_like(roles, float)
    )
    human = bool(
        participation[roles].min() > 0.85
        and participation[~roles].max() < 0.05
        and reach[1] > 4.0 * reach[0]
        and swing[1] > 3.0 * swing[0]
        and swing[0] < 2.0
    )
    ok = ok and human
    twist = orient * orient[0].inv()
    return {
        "passed": ok,
        "human_grip_criteria": human,
        "carry_contact_fraction": participation.tolist(),
        "finger_groups": ["palm", "thumb", "index", "middle", "ring", "pinky"],
        "stick_order": ["lower", "upper"],
        "shaft_swing_deg": swing.tolist(),
        "tip_motion_mm": reach.tolist(),
        "physical_limits_ok": physical,
        "rise_mm": float(height.max()),
        "clearance_mm": float(clearance.max()),
        "horizontal_travel_mm": float(1e3 * np.linalg.norm(pos[-1, :2] - pos[0, :2])),
        "goal_error_mm": float(area),
        "rest_excursion_mm": landing,
        "start_offset_mm": np.asarray(d["offset"]).tolist(),
        "reach_compensation_mm": (np.asarray(d["shift"]) * 1000).tolist(),
        "position_estimate_error_mm": float(
            np.linalg.norm(np.asarray(d["shift"]) * 1000 - d["offset"])
        ),
        "first_grip_ms": float(touch[0] / step) if len(touch) else None,
        "above_1mm_ms": len(carry) / step,
        "continuous_grip_above_1mm": bool(carried),
        "above_1mm_interval_ms": (np.array([carry[0], carry[-1]]) / step).tolist()
        if len(carry)
        else None,
        "contact_range_while_clear_n": [
            float(load[carry].min()),
            float(load[carry].max()),
        ]
        if len(carry)
        else None,
        "peak_on_block_n": load.max(0).tolist(),
        "peak_on_sticks_by_finger_n": d["normal_n"][:, :2, 1:].max(0).tolist(),
        "last_grip_ms": float(touch[-1] / step) if len(touch) else None,
        "destination_table_ms": float(table[0] / step) if len(table) else None,
        "yaw_change_deg": float(twist[-1].as_euler("xyz", degrees=True)[2]),
        "max_rotation_deg": float(np.degrees(twist.magnitude().max())),
        "sticks_at_open_grip_end_mm": pocket[
            np.array([800 * step, 2100 * step, len(u)])
        ].tolist(),
        "stick_hand_contact_fraction": held.mean(0).tolist(),
        "withdraw_mm": float(
            1000 * (d["tips"][-1, :, 2] - d["tips"][3600 * step, :, 2]).mean()
        ),
        "unexpected_contacts": int(d["unexpected"]),
        "direct_hand_on_cube_n": float(d["normal_n"][:, 2].max()),
        "sticks_on_table_n": float(force[:, 2:4].max()),
        "arm_speed_peak_rad_s": abs(v[:, AR]).max(0).tolist(),
        "arm_torque_peak_nm": abs(d["torque_nm"][:, AR]).max(0).tolist(),
        "penetration_mm": depth.tolist(),
        "initial_overlap_mm": float(d["penetration_m"][0].max() * 1e3),
        "limit_errors": int(errors),
        "torque_clipping": sat,
        "peak_speed_fraction": float(speed.max()),
        "joint_limit_violation_rad": float(max(0.0, excess.max())),
    }
