"""Raw timestamp and observation runner for delayed images and changing finger pairs."""

import mujoco as mj
import numpy as np
from pen_delay import LATE, Driver
from pen_judge import Trial, digest, evaluate
from pen_lab import configure
from pen_policy import ENC_TIMES, END, FRAME_TIMES, GATES, SETTLE, read_camera
from pen_slots import project


def schedule(mode):
    return (FRAME_TIMES, 20) if mode == "nominal" else (LATE, 60)


def replay(net, forecast, mode, pixels, enc, prior):
    controller = Driver(net, prior, mode, forecast)
    stamps, delay = schedule(mode)
    i = j = 0
    commands = []
    for gate in GATES:
        while i < len(stamps) and (not i or stamps[i] + delay <= gate):
            controller.image(stamps[i], pixels[i])
            i += 1
        while j < len(ENC_TIMES) and ENC_TIMES[j] <= gate:
            controller.joint(ENC_TIMES[j], enc[j])
            j += 1
        commands.append(controller.step(gate))
    return np.vstack(commands), controller.agent.next_memory


class Live(Trial):
    """Continuous free-body experiment. The online code receives no model handle."""

    def play(self, z, x, seed, prior=None, mode="nominal", forecast=None, frames=False):
        m, d = self.m, self.d
        configure(m, *z, d=d)
        mj.mj_resetData(m, d)
        d.qpos[:] = x[1:30]
        d.qvel[:] = x[30:58]
        rng = np.random.default_rng(seed)
        jitter = rng.normal(0.0, 0.00025, 22) + rng.normal(
            0.0, 0.00045, (len(ENC_TIMES), 22)
        )
        stamps, delay = schedule(mode)
        q = np.empty((END + 1, 29))
        q[0] = d.qpos
        v = np.empty((END, 28))
        sensors = np.empty((END, 26))
        ctrl = Driver(self.net, prior, mode, forecast)
        images = []
        commands = []
        t = i = j = 0
        for gate in GATES:
            assert t == gate
            while i < len(stamps) and (not i or stamps[i] + delay <= t):
                rgb = self.render(q, int(stamps[i]), "rgb")
                if frames:
                    images.append(rgb)
                if not i:
                    appearance = digest(rgb)
                ctrl.image(stamps[i], read_camera(rgb))
                i += 1
            while j < len(ENC_TIMES) and ENC_TIMES[j] <= t:
                ms = ENC_TIMES[j]
                ctrl.joint(ms, q[ms, :22] + jitter[j])
                j += 1
            block = ctrl.step(t)
            commands.append(block)
            for u in block:
                d.ctrl[:] = u
                for _ in range(2):
                    mj.mj_step(m, d)
                    q[t + 1] = d.qpos
                    v[t] = d.qvel
                    sensors[t] = d.sensordata
                    t += 1
        assert t == END and abs(d.time - END * 0.001) < 1.0e-8 and np.isfinite(q).all()
        assert not (
            np.any(d.xfrc_applied)
            or np.any(d.qfrc_applied)
            or any(w.number for w in d.warning)
        )
        assert len(stamps) == i and j == len(ENC_TIMES)
        cmd = np.vstack(commands)
        data = {
            "qpos": q,
            "qvel": v,
            "audit": sensors,
            "commands": cmd,
            "pixels": np.stack(list(ctrl.exposures.values())),
            "encoders": np.stack(list(ctrl.readings.values())),
            "z": z,
            "seed": seed,
            "start": x,
            "prior": np.nan if prior is None else prior,
            "stamps": stamps,
        }
        if frames:
            data["rgb"] = np.stack(images)
        result = evaluate(data, z)
        result.update(
            memory_in=prior,
            memory_out=ctrl.agent.next_memory,
            initial_frame=appearance,
            initial_command=digest(cmd[: SETTLE // 2]),
            actions_sha256=digest(cmd),
            upper=bool(ctrl.upper),
            forecast_error_px=[
                float(np.linalg.norm(est - project(q[ms]), axis=-1).mean())
                if np.isfinite(est).all()
                else None
                for ms, est in ctrl.estimates.items()
            ],
        )
        return result, data
