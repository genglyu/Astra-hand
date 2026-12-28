"""1 kHz simulated motor transport with a separate, write-only physical audit."""

from functools import lru_cache

import mujoco as mj
import numpy as np
from demo import WAVE, constants
from dual_trial import velocity_limits
from hand_stack import Feedback, LocalGate
from pen_judge import joints
from pick_shape import FIRMWARE
from pick_world import NQ, Camera, Drive, build, parked, reset
from spin import SPEED
from t800_dual import LH, NATIVE, RH
from table_vision import patches

ORDER = np.r_[RH, LH]
AA = np.array([1, 3, 6, 10, 14, 19])
INDEX = np.arange(6)


@lru_cache(maxsize=1)
def limits():
    names = joints()
    table = constants(WAVE / "W01_firmware_joint_limits" / "firmware_lookup_tables.py")
    data = np.stack(
        [
            table[names[j].split("_", 1)[1][:-3].upper() + "_SIDE_LOOKUP_TABLE"]
            for j in AA
        ]
    )
    assert data.shape == (6, 180, 2)
    return data


def firmware(target, actual, sides):
    """Project a two-hand target into the original, flexion-dependent Wave box."""
    a = target.reshape(2, 22).clip(*FIRMWARE)
    grid = np.clip(
        np.rad2deg(actual.reshape(2, 22)[:, AA - 1]) + 49.0, 0.0, 178.9999999
    )
    tail = grid.astype(int)
    f = (grid - tail)[..., None]
    box = sides[INDEX, tail] * (1 - f) + sides[INDEX, tail + 1] * f
    a[:, AA] = np.clip(a[:, AA], box[:, :, 0], box[:, :, 1])
    return a.ravel()


class Audit:
    """This is sampled after physics. The skill has no reference to this data."""

    def __init__(self, m):
        self.table = m.geom("table").id
        self.prop = m.geom("barrel").id
        self.pad = np.full(m.ngeom, -1)
        self.side = np.full(m.ngeom, -1)
        for i, b in enumerate(m.geom_bodyid):
            name = m.body(b).name
            for hand, prefix in enumerate(["right_", "left_"]):
                if name.startswith(prefix):
                    self.side[i] = hand
                    for k, key in enumerate(
                        ["thumb", "index", "middle", "ring", "pinky"]
                    ):
                        if key in name:
                            self.pad[i] = k
        self.reset()

    def reset(self):
        self.q = []
        self.v = []
        self.u = []
        self.depth = []
        self.hits = []
        self.support = []
        self.force = []
        self.tau = []
        self.rgb = []
        self.patches = []
        self.camera_t = []
        self.roi = []
        self.windows = []
        self.live = []
        self.servo = []
        self.edges = []
        self.close_rgb = []
        self.ends_px = []
        self.close_px = []
        self.close_t = []
        self.handoffs = []
        self.encoders = []
        self.demand = []
        self.bad = set()

    def start(self, d):
        self.reset()
        self.q.append(d.qpos.copy())

    def collect_contacts(self, m, d, dep=None):
        if dep is None:
            dep = [0.0, 0.0, 0.0, 0.0]
        return self.contacts(m, d, dep)

    def after(self, m, d, edges, dep):
        self.q.append(d.qpos.copy())
        self.u.append(d.ctrl.copy())
        self.v.append(d.qvel.copy())
        self.tau.append(d.qfrc_actuator[ORDER].copy())
        self.force.append(d.sensordata.copy())
        self.edges.append(edges)
        dep, fingers = self.contacts(m, d, dep, record=True)
        self.depth.append(dep)
        self.hits.append(fingers)

    def contacts(self, m, d, dep, record=False):
        fingers = [0, 0]
        load = [0.0, 0.0]
        for j in range(d.ncon):
            c = d.contact[j]
            a, b = int(c.geom1), int(c.geom2)
            if a == self.prop or b == self.prop:
                k = b if a == self.prop else a
                if k == self.table:
                    group = 0
                elif self.side[k] >= 0 and self.pad[k] >= 0:
                    group = 1
                    if c.efc_address >= 0 and d.efc_force[c.efc_address] > 0.002:
                        fingers[self.side[k]] |= 1 << int(self.pad[k])
                        load[self.side[k]] = max(
                            load[self.side[k]], float(d.efc_force[c.efc_address])
                        )
                else:
                    group = 3
            elif self.table in (a, b) and self.pad[b if a == self.table else a] >= 0:
                group = 2
            else:
                group = 3
            if group == 3 and c.dist < -0.00001:
                self.bad.add((m.geom(a).name, m.geom(b).name))
            dep[group] = max(dep[group], -c.dist * 1.0e3)
        if record:
            self.support.append(load)
        return dep, fingers

    def data(self):
        return {
            k: np.asarray(getattr(self, k))
            for k in (
                "q",
                "u",
                "v",
                "depth",
                "hits",
                "support",
                "force",
                "tau",
                "edges",
                "rgb",
                "patches",
                "camera_t",
                "roi",
                "windows",
                "live",
                "servo",
                "close_rgb",
                "ends_px",
                "close_px",
                "close_t",
                "handoffs",
                "encoders",
                "demand",
            )
        }


class Device:
    """Episode owner. Reset is called exactly once, before the executive starts."""

    def __init__(self, *, visual=True, moving=False):
        self.moving = moving
        self.model = m = build(visual, moving=moving)
        self.d = mj.MjData(m)
        self.speed = velocity_limits(m)
        self.side_table = limits()
        self.camera = Camera(m)
        self.audit = Audit(m)
        self.issued_speed = 0.94 * np.tile(SPEED, 2) * 0.001
        self.generation = 0
        self.trace_sensors = False

    def start(self, case, *, binary=False, raw=False):
        m, d = self.model, self.d
        self.generation += 1
        self.tick = 0
        self.binary = binary
        self.raw = raw
        self.rng = np.random.default_rng(case["noise"])
        self.bias = self.rng.normal(0.0, 0.00022, 44)
        self.perturb = case.get("perturb", "")
        self.release_at = case.get("drop", False)
        self.drop_start = None
        self.drop_hand = None
        self.shifted = False
        self.rgb_error = case.get("rgb_error", (0.0, 0.0))
        self.disturbance = case.get("disturbance", ())
        if self.disturbance and not self.moving:
            raise ValueError("Missing disturbance rig")
        self.empty = case.get("empty", False)
        self.block = case.get("block", 0)
        self.current = parked()
        self.command_projection = 0
        self.latency = 0
        self.lag = []
        if not hasattr(self, "gain0"):
            self.gain0 = m.actuator_gainprm.copy()
            self.bias0 = m.actuator_biasprm.copy()
        m.actuator_gainprm[:] = self.gain0
        m.actuator_biasprm[:] = self.bias0
        m.geom("barrel").solref[0] = 0.003
        if self.perturb == "hardware":
            f = self.rng.uniform(0.93, 1.07, 44)
            m.actuator_gainprm[:44, 0] *= f
            m.actuator_biasprm[:44, 1] *= f
            m.geom("barrel").solref[0] = 0.004
            self.latency = 6
        reset(
            m,
            d,
            case["xy"],
            case["yaw"],
            case["z"],
            height=case.get("height", 0.0063),
            roll=case.get("roll", 0.0),
        )
        self.drive = Drive(m, d)
        self.gate = LocalGate(
            m.jnt_range[:NQ, 0],
            m.jnt_range[:NQ, 1],
            self.speed,
            self.generation,
            ["arm", "hand", "rgb", "encoders"] + (["switches"] if binary else []),
        )
        self.audit.start(d)
        self.lens = None
        self.inbox = None
        self.cached = None

    def close(self):
        self.camera.close()

    def feedback(self):
        if self.cached is None:
            t = self.tick
            q = self.d.qpos[:NQ].copy()
            q[ORDER] += self.bias + self.rng.normal(0.0, 0.00036, 44)
            v = self.d.qvel[:NQ].copy()
            bits = (self.d.sensordata > 0.095).copy() if self.binary else None
            for a in (q, v, bits):
                if a is not None:
                    a.setflags(write=False)
            self.cached = Feedback(t, t, self.generation, q, v, bits)
            self.gate.frame(self.cached, t)
        return self.cached

    def snap(self):
        img = self.camera.read(self.d.qpos)
        if self.empty:
            img.fill(100)
        if self.block:
            w = img.shape[1] // 2
            img[:, w - self.block : w + self.block] = 100
        if self.perturb == "miscalibration" and not self.shifted:
            img = np.roll(img, (17, 17), axis=(0, 1))
        samples = patches(img)
        # Calibrated principal point error is independent of the true pen pose.
        samples[:, :2] += np.asarray(self.rgb_error)
        if self.raw:
            self.audit.rgb.append(img.copy())
        self.audit.patches.append(samples.copy())
        self.audit.camera_t.append(self.tick)
        samples.setflags(write=False)
        return self.tick, samples

    def observe(self, window):
        im = self.camera.read(self.d.qpos, window)
        px = patches(im, window)
        px[:, :2] += np.asarray(self.rgb_error)
        if self.raw:
            self.audit.roi.append(im.copy())
        self.audit.windows.append([self.tick, *window])
        self.audit.live.append(px.copy())
        return self.tick, px

    def station(self, q, hand, direction):
        from pick_eye import Station

        self.lens = Station(self.camera, q, hand)
        self.axis_direction = direction
        self.audit.handoffs.append([self.tick, hand, direction, *q[:NQ]])

    def expose(self):
        from spin_camera import observe, read

        frame = self.lens.image(self.d.qpos)
        points = read(frame)[:: self.axis_direction]
        fit = observe(points)
        ends = fit[1][[0, -1]].copy() if fit is not None else np.full((2, 2), np.nan)
        if self.raw:
            self.audit.close_rgb.append(frame)
        self.audit.close_t.append(self.tick)
        self.audit.close_px.append(points)
        self.audit.ends_px.append(ends)
        return self.tick, points, ends

    def watch_damping(self):
        from hand_stack import Damping

        if self.drive.filter is None:
            self.drive.filter = Damping()

    def trace_servo(self, row):
        self.audit.servo.append(row)

    def engage(self, phase, side, open_command):
        # Fault injection lives on the motor side of the interface. No pen
        # coordinates, external forces, simulated attachment or hand teleports.
        if phase == "approach":
            self.shifted = True
        if phase == "lifted" and self.release_at and self.drop_start is None:
            self.drop_start = self.tick
            self.drop_hand = side
            self.release_command = open_command.copy()

    def send(self, reference, velocity, acceleration, quality=-1.0):
        obs = self.feedback()
        m, d = self.model, self.d
        q = reference.copy()
        if self.raw or self.trace_sensors:
            self.audit.encoders.append(obs.q)
            self.audit.demand.append(reference.copy())
        motors = q[ORDER]
        if self.drop_start is not None and 0 <= self.tick - self.drop_start < 320:
            i = self.drop_hand * 22
            motors[i : i + 22] = self.release_command
        previous = self.current[ORDER]
        motors = np.clip(
            motors, previous - self.issued_speed, previous + self.issued_speed
        )
        limited = firmware(motors, obs.q[ORDER], self.side_table)
        self.command_projection += int((abs(limited - motors) > 1.0e-8).sum())
        q[ORDER] = limited
        self.gate.reference(q)
        if not (np.isfinite(velocity).all() and np.isfinite(acceleration).all()):
            self.gate.stop("invalid_derivative")
        self.current = q
        if self.latency:
            self.lag.append(limited)
            limited = self.lag.pop(0) if len(self.lag) > self.latency else self.lag[0]
        if self.disturbance:
            from hand_stack import mix

            d.ctrl[NQ:] = 0.0
            for t, ms, dx, dy in self.disturbance:
                d.ctrl[NQ:] += mix((self.tick - t) / ms) * np.array([dx, dy]) * 0.001
        self.drive.step(q[NATIVE], velocity, acceleration, limited)
        depth, _ = self.audit.collect_contacts(m, d)
        mj.mj_step(m, d)
        self.audit.after(m, d, float(quality), depth)
        self.tick += 1
        self.cached = None
        if self.tick % 200 == 0 and any(w.number for w in d.warning):
            self.gate.stop("simulation_warning")

    def verify(self):
        if (
            np.any(self.d.qfrc_applied)
            or np.any(self.d.xfrc_applied)
            or any(w.number for w in self.d.warning)
            or abs(self.d.time - self.tick * 0.001) > 1e-8
        ):
            raise RuntimeError("Invalid physics record")
