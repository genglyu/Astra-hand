"""Offline export for learning local feedback, only after closing the episode.

Encoders and requests are sampled before issuing each tick. Camera frames carry
the original exposure timestamp. Truth arrays are separate training labels.
"""

import numpy as np
from pass_judge import views
from pass_policy import END
from pick_world import MOTORS

HISTORY = 160
STEP = 4
TIMES = np.arange(-HISTORY, END, STEP)
PHOTOS = np.arange(-HISTORY + 20, END, 40)


def export(io, row, folder):
    q = np.array(io.audit.q)
    enc = np.array(io.audit.encoders)
    u = np.array(io.audit.demand)
    velocity = np.array(io.audit.v)
    frames = dict(zip(io.audit.close_t, io.audit.ends_px))
    load = np.array(io.audit.support)
    depth = np.array(io.audit.depth)
    for index, event in enumerate(e for e in row["events"] if e["state"] == "spin"):
        t = event["t"] + event["probe_ms"]
        if t + END > len(u):
            continue
        side = event["side"]
        sign = event["direction"]
        h = MOTORS[side]
        tick = TIMES + t
        px = np.stack([frames.get(t + int(s), np.full((2, 2), np.nan)) for s in PHOTOS])
        # Only data above and the policy descriptor are available on device.
        # The following labels and future measurements are for training.
        p, a, r, w = views(io.model, q[t : t + END + 1], side, sign)
        z = np.array(row["case"]["z"]) * [1, sign, 1]
        label = row["spin"][index]
        np.savez_compressed(
            folder / f"{row['id']:05d}_{index}.npz",
            q=enc[tick][:, h].astype("f"),
            u=u[tick][:, h].astype("f"),
            dq=velocity[tick - 1][:, h].astype("f"),
            px=px.astype("f"),
            estimates=np.array([event["before"], event["after"]]),
            probe_ms=event["probe_ms"],
            sign=sign,
            side=side,
            truth_pose=np.column_stack([p, a, r, w]).astype("f"),
            truth_support=load[t : t + END, side].astype("f"),
            truth_z=z,
            truth_depth=depth[t : t + END].astype("f"),
            truth_pass=label["success"],
            truth_five=label["five"],
            sensor_retained=event["retained"],
        )
