"""Low-toss controller and optional forecast. Standalone NumPy implementation."""

import numpy as np
from toss_anchor import compensate, shift
from toss_policy import PRE, READY, from_image, policy


class Catch:
    """Keep just the first image as a positional reference across throws.

    Call reset() on every new placement, lift() when a throw starts and
    receive() 80 ms later. Times on image samples denote exposure, not delivery.
    """

    def __init__(self, net):
        self.net = net
        self.reset()

    def reset(self):
        self.first = None
        self.before = None
        self.count = 0
        return np.tile(READY, (PRE // 2, 1))

    def lift(self, image, joints, *, extracted=False):
        if self.before is not None:
            raise ValueError("Receive before launching again")
        p = self.points(image, extracted)
        q = self.joints(joints)
        self.before = p
        self.start = q
        if self.first is None:
            self.first = p.copy()
        block = policy(self.net, p[None, None], q[None], "lift")
        if "anchor_layers" in self.net:
            self.offset = shift(self.net, self.first[None], p[None], q[None])
            block = compensate(self.net, block, self.offset, "lift")
        return block[0]

    def receive(
        self, frame20, frame60, joints, *, extracted=False, blind=False, forecast=None
    ):
        if self.before is None:
            raise ValueError("Lift before receiving")
        px = np.stack(
            [
                self.before,
                self.points(frame20, extracted),
                self.points(frame60, extracted),
            ]
        )
        q = self.joints(joints)
        self.before = None
        self.count += 1
        if blind:
            px[1:] = np.nan
            q = READY
        prediction = None
        if forecast is not None:
            from toss_predict import predict

            if np.isfinite(px).all((1, 2)).sum() >= 2:
                prediction = predict(
                    forecast, px[None], np.stack([self.start, q])[None]
                )[0]
        block = policy(self.net, px[None], q[None], "receive")
        if "anchor_layers" in self.net:
            block = compensate(self.net, block, self.offset, "receive")
        return block[0], prediction

    @staticmethod
    def points(image, extracted):
        if image is None:
            return np.full((2, 2), np.nan)
        if not extracted:
            return from_image(image)
        p = np.asarray(image, dtype=float)
        if p.shape != (2, 2):
            raise ValueError("Two image points per observation")
        return p.copy()

    @staticmethod
    def joints(q):
        v = np.asarray(q, dtype=np.float64)
        if v.shape != (22,) or not np.isfinite(v).all():
            raise ValueError("22 finite joint angles expected")
        return v.copy()


def replay(net, rgb, encoders, mode="adaptive", *, extracted=False, forecast=None):
    agent = Catch(net)
    cmd = [agent.reset()]
    estimates = []
    for p, q in zip(rgb, encoders, strict=True):
        cmd.append(agent.lift(p[0], q[0], extracted=extracted))
        block, future = agent.receive(
            p[1],
            p[2],
            q[1],
            extracted=extracted,
            blind=mode == "blind_return",
            forecast=forecast,
        )
        cmd.append(block)
        estimates.append(future)
    issued = np.vstack(cmd)
    if mode in ("delay6", "motor", "combined"):
        issued = np.concatenate([np.tile(issued[0], (3, 1)), issued[:-3]], 0)
    return issued, estimates
