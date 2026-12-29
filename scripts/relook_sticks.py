"""Transfer the look-or-go decision to T800 chopstick pickup on a soft mat."""

import argparse
import atexit
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from pathlib import Path

import numpy as np
from chop_mat import REGRASP, measure
from chop_mat_model import surface
from chop_mat_trials import MatTrial, cases
from chop_pickup import phase
from chop_pickup_vision import WINDOW, adjust, correction, estimate
from chop_trial import advance
from t800_trial import HAND

SPLITS = {"train": (160, 6411000), "cal": (64, 6412000), "test": (128, 6413000)}


@lru_cache
def bench():
    calibration = (
        Path(__file__).resolve().parents[1] / "controls/relook_sticks_reference.npy"
    )
    exp = MatTrial(reference_pose=np.load(calibration))
    atexit.register(exp.camera.close)
    return exp


def local(pinch, seed):
    # Residuals while closing, carrying, putting back and letting go. Only
    # encoder readings and commanded finger targets from the first grasp.
    t = np.array([640, 800, 970, 1510, 2400, 2590, 2720, 2900]) * 2
    q = pinch["qpos"][t][:, HAND]
    noisy = np.round(q + np.random.default_rng(seed).normal(0, 0.0001, q.shape), 4)
    delta = (noisy - pinch["ctrl"][t, :22]) * 1000
    idx = [5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 19, 20]
    return np.r_[delta[:, idx].ravel(), np.linalg.norm(delta[:, idx], axis=1)]


def execute(e, legs, st, case, look, *, offset=None):
    b = e.b
    cmd = offset
    if look:
        if offset is not None:
            raise ValueError("choose one source for the offset")
        # Camera capture during the last 40 ms of the same repositioning
        # trajectory. No image or camera output enters the unregistered path.
        rgb, R, o = e.camera.image(legs["reposition"]["qpos"][-81])
        hit = estimate(b, e.ref, rgb[WINDOW], R, o)
        if hit is None:
            return {"passed": False, "stop": "stick_view", "seen": False}
        cmd = correction(hit[0])
    app = adjust(b, e.app, cmd + REGRASP) if cmd is not None else e.seq["pickup"]
    legs["pickup"] = d = advance(b.m, *app, state=st)
    row = {"step_mm_deg": None if cmd is None else cmd.tolist(), "seen": look}
    if (
        not phase(b.m, d)["physical_limits_ok"]
        or min(st.qpos[[60, 67]] - b.c0[2]) < 0.080
    ):
        return {**row, "passed": False, "stop": "pickup"}
    return {**row, **e.carry(st, legs, True, case["block_mm_deg"])}


def prefix(case, seed):
    e = bench()
    b = e.b
    b.m = surface(b, k=case["stiffness"], mu=case["friction"])
    e.q, e.seq, e.plan, e.cmd = e.steps[1]
    st = b.initial(e.seq["pinch"][0], e.q, case["block_mm_deg"], case["sticks_mm_deg"])
    legs = {}
    for k in ("pinch", "reposition"):
        legs[k] = advance(b.m, *e.seq[k], state=st, indent=k == "pinch")
    x = local(legs["pinch"], seed)
    # The independent judge can end a failed case, never repair it.
    check = measure(b, legs["pinch"])
    status = "eligible"
    if not (check["first_grasp_ok"] and check["both_supported_before_release"]):
        status = "first_grasp"
    elif not all(phase(b.m, d)["physical_limits_ok"] for d in legs.values()):
        status = "initial_contact"
    return e, legs, st, x, status


def run(job):
    split, case, policy = job
    e, legs, st, x, status = prefix(case, SPLITS[split][1] + case["id"])
    if policy is None:
        choices = (0, 1)
    else:
        from relook_policy import ask

        choices = (int(ask(policy, x)),)
    if status != "eligible" and policy is not None:
        choices = (0,)
    results = {}
    for look in choices:
        results[str(look)] = (
            execute(e, legs.copy(), copy(st), case, bool(look))
            if status == "eligible"
            else {"passed": False, "stop": status, "seen": False}
        )
    return {
        "split": split,
        "id": case["id"],
        "status": status,
        "local": x.tolist(),
        "branches": results,
    }


def data(folder, splits, jobs, policy=None):
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for split in splits:
            tag = split if policy is None else "live"
            dest = folder / f"sticks_{tag}.jsonl"
            items = list(cases(*SPLITS[split]))
            done = 0
            if dest.exists():
                with dest.open() as f:
                    for i, line in enumerate(f):
                        assert json.loads(line)["id"] == i
                        done += 1
            with dest.open("a") as f:
                for row in pool.map(run, [(split, c, policy) for c in items[done:]]):
                    print(
                        json.dumps(row, separators=(",", ":"), allow_nan=False),
                        file=f,
                        flush=True,
                    )
                    if row["id"] % 10 == 0:
                        print(split, row["id"], row["status"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    model = (
        json.loads((a.folder / "sticks_policy.json").read_text()) if a.live else None
    )
    data(a.folder, ["test"] if a.live else SPLITS, a.jobs, model)
