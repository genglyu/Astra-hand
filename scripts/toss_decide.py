"""A pre-launch selector. Only RGB band fits and joint angles in the 340 ms settle."""

import numpy as np
from pen_policy import run_net
from toss_policy import FINGERS, PRE, READY, from_image

CAM = np.arange(0, PRE, 40)
ENC = np.arange(0, PRE + 1, 10)
OPTIONS = ("chain", "sweep")


def vector(p, q):
    p = p.reshape(len(p), len(CAM), 4)
    ok = np.isfinite(p).all(2)
    a = q - READY
    # Retain relative angles during loading but do not read torque.
    h = a[:, ::2, np.r_[FINGERS, FINGERS + 1, FINGERS + 2]]
    j = a[:, :, FINGERS]
    return np.column_stack(
        (
            p.reshape(len(q), -1),
            (p[:, 1:] - p[:, :1]).reshape(len(q), -1),
            np.diff(p, axis=1).reshape(len(q), -1),
            ok,
            h.reshape(len(q), -1),
            np.diff(j, axis=1).reshape(len(q), -1),
        )
    )


def predict(net, p, q):
    x = vector(p, q)
    x = np.nan_to_num(np.clip((x - net["mean"]) / net["scale"], -5.0, 5.0))
    pred = []
    for i in range(int(net["ensemble"])):
        y = run_net(net, f"choice{i}", x)
        y[:, :4] = 1.0 / (1.0 + np.exp(-np.clip(y[:, :4], -28, 28)))
        pred.append(y)
    return np.mean(pred, axis=0)


def choice(out):
    # Reward confidence first. A lower predicted risk of repeated failure
    # takes precedence over a wide sweep. These scores are not guarantees.
    score = 0.25 * out[:, :2] + 0.75 * out[:, 2:4]
    return np.argmax(score, 1), np.max(score, 1)


def select(net, images, q, *, extracted=False):
    if len(q) != len(ENC) or len(images) != len(CAM):
        raise ValueError("340 ms of synchronized measurements required")
    p = (
        np.asarray(images)
        if extracted
        else np.stack(
            [
                from_image(a) if a is not None else np.full((2, 2), np.nan)
                for a in images
            ]
        )
    )
    q = np.asarray(q, float)
    if (
        q.shape != (len(ENC), 22)
        or not np.isfinite(q).all()
        or p.shape != (len(CAM), 2, 2)
    ):
        raise ValueError("Bad preflight measurements")
    y = predict(net, p[None], q[None])
    k, score = choice(y)
    return OPTIONS[k[0]], float(score[0]), float(y[0, 4] * 12.0)
