"""Counterfactual camera delivery on frozen RGB and joint records, without a renderer."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from clock_load import ROOT, digest
from clock_report import TIMING, read

sys.path.insert(0, str(ROOT / "research/pen"))
from relief_replay import EDGE, FRAME, LAG, WINDOW, check_inputs, correction, runtime

NANO = 1_000_000
BANK = TIMING / "sensors"


def extract(folder):
    """Persist only the measured channels and a separate reference for numerical checks."""
    proto = read(ROOT / "reports/pen/response_edge.json")
    manifest = read(folder / "manifest.json")
    assert digest(folder / "manifest.json") == proto["manifest_sha256"]
    BANK.mkdir(exist_ok=True)
    for i, info in enumerate(manifest["archives"]):
        source = folder / f"sensors_{i}.npz"
        reference = folder / f"expected_{i}.npz"
        assert (
            digest(source) == info["sensors_sha256"]
            and digest(reference) == info["expected_sha256"]
        )
        x = runtime.load(folder, source.name)
        check_inputs(x)
        optical = np.stack(
            [
                runtime.frame(image, int(x["direction"]))[1]
                for image in x.pop("near_rgb")
            ]
        )
        np.savez_compressed(
            BANK / f"{i}.npz", **x, endpoints=optical, episode=info["id"]
        )
        target = runtime.load(folder, reference.name)
        np.savez_compressed(BANK / f"reference_{i}.npz", **target)


def schedule(done, transport_us, recover):
    """Earliest eligible whole ms. Discard an out-of-order or obsolete image."""
    lag = (np.asarray(done, dtype=np.int64) + transport_us * 1000).clip(min=0)
    due = np.arange(len(lag)) * FRAME
    delivered = due + (lag + NANO - 1) // NANO
    previous = -1
    events = {}
    for i in np.argsort(delivered, kind="stable"):
        now = int(delivered[i])
        if not recover and now > due[i]:
            continue
        if i <= previous or now - due[i] + LAG > 2 * FRAME or now >= WINDOW:
            continue
        previous = int(i)
        events.setdefault(now, []).append(int(i))
    return events


def replay(sensor, net, events):
    _, lag = correction.opening_delay(
        sensor["opening_request"], sensor["opening_angles"]
    )
    ctl = correction.CalibratedStream(
        net["actor"], None, net["observer"], "relieve", lag
    )
    commands = np.empty_like(sensor["angles"])
    for t, q in enumerate(sensor["angles"]):
        for idx in events.get(t, ()):
            exposure = int(sensor["exposure_ms"][idx])
            if not LAG <= t - exposure <= 2 * FRAME:
                raise ValueError("Unexpected exposure time")
            ctl.image(exposure, t, sensor["endpoints"][idx])
        target = ctl.update(t, q)
        commands[t] = net["cal"]["probe"] if target is None else target
    forecast = ctl.horizon.report()
    state = np.array([ctl.start, ctl.estimate])
    result = np.array([forecast[k] for k in (*runtime.FORECAST, "approved")])
    if not all(np.all(np.isfinite(x)) for x in (commands, state, result)):
        raise ValueError("Non-finite control after missing image")
    return commands, state, result


def verify_queue():
    assert schedule([0, 0], 0, False) == {0: [0], 40: [1]}
    assert schedule([0, -500000], 250, True) == {1: [0], 40: [1]}
    assert schedule([1, 0], 0, False) == {40: [1]}
    assert schedule([1, 0], 0, True) == {1: [0], 40: [1]}
    assert schedule([60 * NANO], 0, True) == {60: [0]}
    assert not schedule([60 * NANO + 1], 0, True)
    assert schedule([59 * NANO, 0], 0, True) == {40: [1]}
    assert schedule([40 * NANO, 0], 0, True) == {40: [0, 1]}


def probe_offsets(sensor, net, u0, d0, v0):
    # Shift the third exposure alone by one and by 31 ms. Also test the two
    # earlier frames, which can still be available before the initial probe.
    for frame, delay in ((0, 31), (1, 31), (2, 1), (2, 31)):
        done = np.zeros(86, dtype=int)
        done[frame] = delay * NANO
        u, d, v = replay(sensor, net, schedule(done, 0, True))
        delta = np.rad2deg(abs(u - u0))
        diff = np.flatnonzero(delta.max(axis=1) > 1e-8)
        if frame < 2:
            np.testing.assert_array_equal(u, u0)
        elif delay == 1:
            one_tick = u
        else:
            np.testing.assert_array_equal(one_tick, u)
        tick, axis = np.unravel_index(np.argmax(delta), delta.shape)
        yield {
            "episode": int(sensor["episode"]),
            "frame": frame,
            "delay_ms": delay,
            "exposure_ms": int(sensor["exposure_ms"][frame]),
            "valid_before_shift": int(np.isfinite(sensor["endpoints"][frame]).all()),
            "first_change_ms": int(diff[0]) if len(diff) else None,
            "peak_change_ms": int(tick) if len(diff) else None,
            "axis": int(axis) if len(diff) else None,
            "peak_delta_deg": float(delta.max()),
            "probe_reference_mm": float(d0[0, 1]),
            "probe_after_mm": float(d[0, 1]),
            "revised_reference_mm": float(d0[1, 1]),
            "revised_after_mm": float(d[1, 1]),
            "reference_vote": int(v0[-1]),
            "replay_vote": int(v[-1]),
        }


def records(batches, short=False, probe=None):
    verify_queue()
    meta = read(ROOT / "reports/pen/response_edge.json")
    for key, value in meta["deployed_sha256"].items():
        assert digest(EDGE / key) == value
    assert digest(Path(correction.__file__)) == meta["pass_delay_sha256"]
    net = {k: runtime.load(EDGE, k + ".npz") for k in ("actor", "observer", "cal")}
    for i in range(1 if short else 10):
        sensor = runtime.load(BANK, f"{i}.npz")
        assert set(sensor) == {
            "opening_request",
            "opening_angles",
            "angles",
            "exposure_ms",
            "direction",
            "episode",
            "endpoints",
        }
        assert sensor["endpoints"].shape == (86, 2, 2)
        np.testing.assert_array_equal(
            sensor["exposure_ms"], np.arange(0, WINDOW, FRAME) - LAG
        )
        baseline = schedule(np.zeros(86), 0, False)
        u0, d0, v0 = replay(sensor, net, baseline)
        expected = runtime.load(BANK, f"reference_{i}.npz")
        for key, arr in (("commands", u0), ("state", d0), ("forecast", v0)):
            np.testing.assert_allclose(arr, expected[key], rtol=0, atol=1e-10)
        if probe is not None:
            probe.extend(probe_offsets(sensor, net, u0, d0, v0))
        for block in batches:
            for j in range(1 if short else 6):
                sub = TIMING / block / str(j)
                host = read(sub / "clock.json")
                assert host["manifest_sha256"] == meta["manifest_sha256"]
                assert host["camera_processes"][i]["id"] == int(sensor["episode"])
                with np.load(sub / "clock.npz", allow_pickle=False) as z:
                    done = z[f"parallel_{i}_camera"][:, 1]
                for extra in (0, 250):
                    late = np.flatnonzero(done + extra * 1000 > 0)
                    for recover in (False, True):
                        events = schedule(done, extra, recover)
                        u, d, v = (
                            replay(sensor, net, events) if len(late) else (u0, d0, v0)
                        )
                        delta = np.rad2deg(abs(u - u0))
                        diff = np.flatnonzero(delta.max(1) > 1e-8)
                        first = int(diff[0]) if len(diff) else None
                        if first is not None and first < int(late[0]) * FRAME:
                            raise ValueError("Noncausal control difference")
                        yield {
                            "block": block,
                            "repeat": j,
                            "nice": host["nice"],
                            "episode": int(sensor["episode"]),
                            "transport_us": extra,
                            "method": "recover" if recover else "discard",
                            "late_frames": len(late),
                            "skipped_frames": len(done)
                            - sum(map(len, events.values())),
                            "changed_ticks": len(diff),
                            "first_change_ms": first,
                            "peak_delta_deg": float(delta.max()),
                            "rms_delta_deg": float(np.sqrt(np.mean(delta**2))),
                            "initial_delta_mm": float(d[0, 1] - d0[0, 1]),
                            "revised_delta_mm": float(d[1, 1] - d0[1, 1]),
                            "reference_vote": int(v0[-1]),
                            "replay_vote": int(v[-1]),
                        }


def main(o):
    if o.extract:
        extract(o.extract)
    probe = []
    table = list(records(o.blocks, o.quick, probe))
    if o.quick:
        print("Camera queue tests and one frozen input replay passed")
        return
    for name in ["probe", *o.blocks]:
        output = (
            TIMING / "probe_lag.csv"
            if name == "probe"
            else TIMING / name / "delivery.csv"
        )
        group = probe if name == "probe" else [v for v in table if v["block"] == name]
        if o.write:
            with output.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(group[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(group)
        else:
            with output.open() as f:
                for a, b in zip(csv.DictReader(f), group, strict=True):
                    assert a.keys() == b.keys()
                    for k, x in b.items():
                        if isinstance(x, float):
                            assert np.isclose(float(a[k]), x, rtol=1e-9, atol=1e-9)
                        else:
                            assert a[k] == ("" if x is None else str(x))
        if name == "probe":
            continue
        for extra in (0, 250):
            for method in ("discard", "recover"):
                sub = [
                    v
                    for v in group
                    if v["transport_us"] == extra and v["method"] == method
                ]
                print(
                    name,
                    extra,
                    method,
                    len(sub),
                    sum(v["late_frames"] for v in sub),
                    sum(v["skipped_frames"] for v in sub),
                    sum(v["changed_ticks"] > 0 for v in sub),
                    sum(v["reference_vote"] != v["replay_vote"] for v in sub),
                    np.round(
                        np.percentile(
                            [v["peak_delta_deg"] for v in sub], [50, 95, 100]
                        ),
                        4,
                    ),
                )
    assert {"torch", "mujoco", "scipy"}.isdisjoint(sys.modules)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable replay checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--blocks",
        choices=("concurrent", "lighter"),
        nargs="+",
        default=["concurrent", "lighter"],
    )
    p.add_argument(
        "--extract",
        type=Path,
        help="Optional directory of original large RGB recordings",
    )
    p.add_argument("--quick", action="store_true")
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
