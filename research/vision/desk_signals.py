"""Extract captured sensor packets in chronological order, with no state labels.

An archived RGB stream can independently reproduce both exposure processing
and the policy at its native 1 ms clock. On other placements, the software
renderer exported endpoint fits, 4 ms encoder and demand streams, and the two
causal estimates. The latter only changes 720 ms after the probe.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from desk_segments import ACTOR, END, SENSE, Spin, split
from observer import STEP, STEPS, TIME
from spin_camera import observe, read
from turn_sense import CAMERA, LAG, REVISE

CLOCK = TIME * STEP
PHOTOS = CLOCK[::2] - LAG
TICKS = (CLOCK + 160) // 4
assert np.array_equal(np.arange(-140, END, 40)[3:87], PHOTOS)


def capture_name(case):
    return f"{case['group']}_{case['pair']}_{case['sign']:+d}.npz"


def sample_path(folder, serial, spin):
    return folder / "samples" / f"{serial:05d}_{spin.index}.npz"


@dataclass
class Packet:
    serial: int
    spin: Spin
    enc: np.ndarray
    prior: np.ndarray
    images: np.ndarray
    d: np.ndarray

    def __post_init__(self):
        assert self.spin.complete
        assert self.enc.shape == self.prior.shape == (STEPS, 22)
        assert self.images.shape == (STEPS // 2, 4)
        assert np.isfinite(self.enc).all() and np.isfinite(self.prior).all()
        assert np.array_equal(self.enc[0], self.prior[0])
        assert self.d.shape == (2, 4) and np.isfinite(self.d).all()
        e = self.spin.event
        np.testing.assert_array_equal(self.d, [e["before"], e["after"]])
        readable = np.isfinite(self.images).all(1)
        assert (readable | np.isnan(self.images).all(1)).all()
        assert readable.sum() == e["forecast"]["readable"]

    @property
    def repeat(self):
        return not self.spin.first

    @property
    def order(self):
        return self.spin.event["direction"]

    @property
    def actor(self):
        return self.d[(TIME >= REVISE).astype(int)]


def compact(file, serial, spin):
    with np.load(file) as z:
        for key in ("side", "probe_ms"):
            assert z[key].item() == spin.event[key]
        assert z["sign"].item() == spin.event["direction"]
        photos = z["px"]
        if spin.first:
            # Probe exposures arrive at -80, -40 and 0 ms. The last photo
            # is also used by the actor as its frame-zero estimate.
            assert (
                np.isfinite(photos[1:4]).all((1, 2)).sum() == spin.event["probe_valid"]
            )
        x = z["q"][TICKS]
        u = z["u"][TICKS - 1]
        u[0] = x[0]
        return Packet(serial, spin, x, u, photos[3:87].reshape(-1, 4), z["estimates"])


@cache
def controllers():
    with np.load(ACTOR) as model, np.load(SENSE) as prior:
        return dict(model), dict(prior)


def raw_turn(z, serial, spin, memory):
    """Rebuild every exposure used by the actor and verify its commands."""
    from pass_policy import PROBE, Stream
    from pick_world import MOTORS

    e = spin.event
    assert spin.first == (memory is None)
    label = MOTORS[e["side"]]
    anchor = spin.start - PROBE
    skip = PROBE - e["probe_ms"]
    clock = np.arange(skip, PROBE + END, CAMERA)
    idx = np.searchsorted(z["close_t"], anchor + clock - LAG)
    np.testing.assert_array_equal(z["close_t"][idx], anchor + clock - LAG)
    ord_rgb = z["close_rgb"][idx]
    colors = np.stack([read(rgb)[:: e["direction"]] for rgb in ord_rgb])
    np.testing.assert_allclose(colors, z["close_px"][idx], atol=1e-10, rtol=0)
    photos = np.full((len(idx), 2, 2), np.nan)
    for i, bands in enumerate(colors):
        result = observe(bands)
        if result is not None:
            photos[i] = result[1][[0, -1]]
    np.testing.assert_allclose(photos, z["ends_px"][idx], atol=1e-9, rtol=0)
    assert np.isfinite(photos).all((1, 2)).sum() == e["readable"]
    assert np.isfinite(photos[clock <= PROBE]).all((1, 2)).sum() == e["probe_valid"]

    net, prior = controllers()
    ctrl = Stream(net, memory, prior)
    actions = np.empty((END, 22))
    for ms in range(skip, PROBE + END):
        if ms % CAMERA == 0:
            ctrl.image(ms - LAG, ms, photos[(ms - skip) // CAMERA])
        a = ctrl.update(ms, z["encoders"][anchor + ms, label])
        if ms >= PROBE:
            actions[ms - PROBE] = a
    demand = z["demand"][spin.start : spin.end][:, label]
    np.testing.assert_allclose(actions, demand, atol=1e-11, rtol=0)
    d = np.stack([ctrl.start, ctrl.estimate])
    np.testing.assert_allclose(d, [e["before"], e["after"]], atol=1e-11, rtol=0)
    audit = ctrl.horizon.report()
    assert audit.keys() == e["forecast"].keys()
    np.testing.assert_allclose(
        list(audit.values()), [e["forecast"][k] for k in audit], atol=1e-10, rtol=0
    )
    x = z["encoders"][spin.start + CLOCK][:, label]
    u = demand[CLOCK - 4]
    u[0] = x[0]
    active = clock >= PROBE
    np.testing.assert_array_equal(clock[active] - PROBE - LAG, PHOTOS)
    packet = Packet(
        serial,
        spin,
        x,
        u,
        photos[active].reshape(-1, 4),
        np.array([e["before"], e["after"]]),
    )
    checks = {
        "frames": len(clock),
        "commands": len(actions),
        "max_command_error": float(abs(actions - demand).max()),
        "max_estimate_error": float(abs(packet.d - d).max()),
    }
    return packet, ctrl.estimate.copy(), ord_rgb[active], checks


def paired_check(sample, raw):
    for key in ("enc", "prior", "images", "d"):
        vector = getattr(sample, key)
        np.testing.assert_array_equal(vector, getattr(raw, key).astype(vector.dtype))


def recorded(folder, row, verify=None):
    """Retain blank and incomplete placements and check repeat chains locally."""
    serial = row["id"]
    spins = split(row["events"], row["elapsed_ms"])
    complete = [s for s in spins if s.complete]
    assert complete == spins[: len(complete)]
    archive = folder / capture_name(row["case"])
    use_raw = archive.exists()
    use_sample = (folder / "samples").is_dir()
    if not (use_raw or use_sample):
        return spins, [], []
    if use_raw:
        with np.load(archive) as zipped:
            z = {
                k: zipped[k]
                for k in (
                    "close_t",
                    "close_rgb",
                    "close_px",
                    "ends_px",
                    "encoders",
                    "demand",
                )
            }
        assert np.all(np.diff(z["close_t"]) > 0)
    packets = []
    checks = []
    memory = None
    for s in complete:
        if use_sample:
            item = compact(sample_path(folder, serial, s), serial, s)
        if use_raw:
            raw, memory, photos, stats = raw_turn(
                z, serial, s, None if s.first else memory
            )
            if use_sample:
                paired_check(item, raw)
            else:
                item = raw
            if verify is not None:
                verify(raw, photos)
            checks.append(stats)
        packets.append(item)
    return spins, packets, checks
