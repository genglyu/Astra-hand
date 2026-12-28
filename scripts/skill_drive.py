"""One continuous MuJoCo run. Only causally delivered RGB and robot encoders leave the plant."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from skill_camera import Camera
from skill_world import SCENE, Sample, build, initial, world
from t800_trial import HAND, RBT, gains


@dataclass(frozen=True)
class Block:
    stage: str
    path: tuple
    photos: tuple = ()  # ms before the end, newest last
    finger_target: np.ndarray | None = None  # optional index/middle position loop
    left_brake: tuple | None = None  # optional delayed left aperture loop


@dataclass(frozen=True)
class Frame:
    t: int
    q: np.ndarray
    rgb: np.ndarray


@dataclass(frozen=True)
class Reply:
    tick: int
    frames: tuple
    q: np.ndarray
    measurements: tuple = ()


class Eyes:
    """Keep the costly visual model per object geometry, separate from the live solver."""

    def __init__(self, *, dual=False):
        self.views = {}
        self.dual = dual

    def read(self, sample, q):
        key = sample.kind, sample.panels
        if key not in self.views:
            canonical = Sample(kind=sample.kind, panels=sample.panels)
            self.views[key] = Camera(build(canonical, visual=True, dual=self.dual))
        camera = self.views[key]
        # Change the virtual hardware and scenery before exposing the frame.
        camera.m.cam_pos[camera.m.camera(SCENE).id] = world(sample.eye)
        camera.m.geom_pos[camera.m.geom("surface").id] = world(
            [185, 0, sample.height - 14]
        )
        if camera.renderer._gl_context:
            camera.renderer._gl_context.make_current()
        return camera.read(q)

    def close(self):
        for cam in self.views.values():
            cam.close()


class Trace:
    """Write-only during execution. Audit all contacts, including hidden table collisions."""

    def __init__(self, m, sample, *, middle=False):
        self.parts = []
        self.views = []
        self.m = m
        self.root = m.body("ace" if sample.kind == "card" else "token").id
        table = m.geom("surface").id
        ids = np.where(m.body_rootid[m.geom_bodyid] == self.root)[0]
        pads = []
        names = ["right_thumb", "right_index"]
        channels = [0, 1, 2]
        if middle:
            names.append("right_middle")
            channels.append(4)
        if m.nu == 73:
            names.extend(["left_thumb", "left_index"])
            channels.extend([5, 6])
        self.channels = max(4, channels[-1] + 1)
        for digit in names:
            k = m.body(f"{digit}_DP").id
            candidates = [
                g
                for g in np.flatnonzero(m.geom_bodyid == k)
                if m.geom_contype[g] and m.geom(g).name.startswith("piece_")
            ]
            pads.append(candidates[-1])
        # 0 = desk, 1/2 = right thumb/index, 3 = illegal, 4 = right middle.
        # The paired rig adds 5/6 for left thumb/index. Only the pads count.
        self.lookup = np.full((m.ngeom, m.ngeom), 3, dtype=int)
        for j, g in zip(channels, [table, *pads], strict=True):
            self.lookup[g, ids] = j
            self.lookup[ids, g] = j
        assert m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC

    def start(self, n, name, tick):
        self.q = np.empty((n, self.m.nq))
        self.vel = np.empty((n, self.m.nu))
        self.ctrl = np.empty((n, self.m.nu))
        self.force = np.zeros((n, self.channels))
        self.depth = np.zeros((n, self.channels))
        self.parts.append(
            (name, tick, (self.q, self.vel, self.ctrl, self.force, self.depth))
        )

    def audit(self, d, i):
        self.vel[i] = d.qvel[: self.m.nu]
        self.ctrl[i] = d.ctrl
        if not d.ncon:
            return
        contact = d.contact
        a, b = contact.geom.T
        kind = self.lookup[a, b]
        active = contact.efc_address
        # In the elliptic cone model the first constraint entry is the normal.
        forces = np.where(active >= 0, d.efc_force[active], 0.0)
        self.force[i] = np.bincount(kind, forces, minlength=self.channels)
        np.maximum.at(self.depth[i], kind, -contact.dist * 1000.0)

    def finish(self, d):
        tape = dict(
            zip(
                ("qpos", "qvel", "ctrl", "force", "depth_mm"),
                [
                    np.concatenate(seq)
                    for seq in zip(*(piece for _, _, piece in self.parts), strict=True)
                ],
                strict=True,
            )
        )
        tape["qpos"] = np.vstack([tape["qpos"], d.qpos])
        tape["camera_ms"] = np.array([frame.t for frame in self.views], dtype=int)
        tape["rgb"] = np.array([frame.rgb for frame in self.views], dtype=np.uint8)
        tape["dt"] = self.m.opt.timestep
        return tape


class FingerLoop:
    """Bounded position correction from the preceding 2 ms encoder packet."""

    def __init__(self, robot, right=HAND, *, prepare_brake=False):
        self.joints = right[5:13]
        self.previous = robot[self.joints].copy()
        self.trim = np.zeros(8)
        self.brake = None
        if prepare_brake:
            from skill_gap import ClosingBrake

            self.brake = ClosingBrake()

    def advance(self, robot, nominal, target, left_brake=None):
        aim = 0.0
        if target is not None:
            aim = np.clip(2.2 * (target - self.previous), -0.015, 0.040)
        self.trim = 0.8 * self.trim + 0.2 * aim
        self.previous = robot[self.joints].copy()
        command = nominal.copy()
        command[5:13] += self.trim
        if left_brake is not None and self.brake is None:
            raise RuntimeError("Initialize the left brake before starting the motion")
        if self.brake is not None:
            self.brake.step(robot, command, left_brake)
        return command


class Drive:
    """Native T800 PD with robot-only gravity and inertia feedforward, Wave at 500 Hz."""

    def __init__(self, sample, robot, eyes, *, middle=False, prepare_brake=False):
        self.sample = sample
        self.rng = np.random.default_rng(sample.seed)
        # Optional early observations must not shift the paired noise sequence.
        self.probe_rng = np.random.default_rng([sample.seed, 211])
        self.eyes = eyes
        dual = len(robot) == 73
        self.m = m = build(sample, dual=dual)
        self.kp, self.kd = gains()
        if dual:
            from dual_trial import NATIVE_GAIN
            from t800_dual import NATIVE, RH, validate

            validate(m)
            self.kp, self.kd = self.kp[NATIVE_GAIN], self.kd[NATIVE_GAIN]
            self.native, self.width, right = NATIVE, 44, RH
        else:
            np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.r_[HAND, RBT])
            self.native, self.width, right = RBT, 22, HAND
        self.d = initial(m, sample, robot)
        self.N = round(0.001 / m.opt.timestep)
        if not np.isclose(self.N * m.opt.timestep, 0.001, atol=1e-12, rtol=0):
            raise ValueError("The time step must divide 1 ms")
        self.limit = m.actuator_forcerange[self.width :, 1]
        self.clips = 0
        self.tick = 0
        self.trace = Trace(m, sample, middle=middle)
        self.last = robot[self.native].copy()
        self.fingers = FingerLoop(robot, right, prepare_brake=prepare_brake)

    def execute(self, block, on_exposure=None):
        m, d, N = self.m, self.d, self.N
        native_joints = self.native
        arm, hand = block.path
        duration = len(hand) * 2
        n = duration * N
        assert arm.shape == (3, duration + 1, m.nu) and hand.shape[1] == self.width
        assert np.max(abs(arm[0, 0, native_joints] - self.last)) < 5e-4
        self.last = arm[0, -1, native_joints].copy()
        native = arm[:, :, native_joints]
        t = np.arange(n) / N
        ix = t.astype(int)
        w = (t - ix)[:, None]
        target = native[:, ix] * (1 - w) + native[:, ix + 1] * w
        shots = {(duration - s) * N for s in block.photos}
        assert all(40 <= s <= duration for s in block.photos)
        frames = []
        measurements = []
        self.trace.start(n, block.stage, self.tick)
        desired = np.zeros(m.nv)
        inertia = np.zeros(m.nv)
        for i in range(n):
            if i in shots:
                rgb = self.eyes.read(self.sample, d.qpos)
                if self.sample.rgb_sigma:
                    rng = self.probe_rng if block.stage == "probe" else self.rng
                    noise = rng.normal(0.0, self.sample.rgb_sigma, rgb.shape)
                    rgb = np.clip(np.rint(rgb + noise), 0, 255).astype(np.uint8)
                f = Frame(self.tick + i // N, d.qpos[: m.nu].copy(), rgb)
                self.trace.views.append(f)
                frames.append(f)
                if on_exposure is not None:
                    # Only synchronized RGB and robot angles leave the simulator.
                    # Each pair of wrist views can be processed as it arrives.
                    measurements.append(on_exposure(f, block.stage))
            self.trace.q[i] = d.qpos
            desired[native_joints] = target[2, i]
            mj.mj_mulM(m, d, inertia, desired)
            tau = (
                (target[0, i] - d.qpos[native_joints]) * self.kp
                + (target[1, i] - d.qvel[native_joints]) * self.kd
                + d.qfrc_bias[native_joints]
                + inertia[native_joints]
            )
            self.clips += int(np.any(abs(tau) > self.limit + 1e-9))
            d.ctrl[self.width :] = np.clip(tau, -self.limit, self.limit)
            if i % (2 * N) == 0:
                command = self.fingers.advance(
                    d.qpos[: m.nu],
                    hand[i // (2 * N)],
                    block.finger_target,
                    block.left_brake,
                )
            d.ctrl[: self.width] = command
            mj.mj_step(m, d)
            self.trace.audit(d, i)
        self.tick += duration
        if (
            np.any(d.xfrc_applied)
            or np.any(d.qfrc_applied)
            or any(w.number for w in d.warning)
            or not np.isfinite(d.qpos).all()
        ):
            raise RuntimeError("Invalid dynamics")
        # Encoder packets at a two-millisecond delay. Never expose a prop coordinate.
        return Reply(
            self.tick,
            tuple(frames),
            self.trace.q[-2 * N, : m.nu].copy(),
            tuple(measurements),
        )
