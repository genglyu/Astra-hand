"""A complete perturbed trial with RGB correction at both the rim and the block."""

import argparse

import numpy as np
from chop_camera import Camera, free_pose
from chop_model import OUT
from chop_pickup import audit, calibration, camera_frame, collect, finish, script
from chop_pickup_plan import Bench
from chop_pickup_trials import SEED, cases
from chop_pickup_vision import WINDOW, adjust, correction, estimate, templates
from chop_trial import advance

NAME = "registered"


def views(b, ref, q, saved=None):
    """Reference is a prior nominal run, independent of the test placement."""
    result = {}
    if saved is None:
        cam = Camera(b.visual())
        try:
            for label, pose in (("reference", ref), ("rim", q)):
                rgb, R, o = cam.image(pose)
                result.update(
                    {label: rgb[WINDOW].copy(), label + "_R": R, label + "_org": o}
                )
        finally:
            cam.close()
    else:
        with np.load(saved) as z:
            for label, pose in (("reference", ref), ("rim", q)):
                R, o = calibration(b.m, pose)
                np.testing.assert_array_equal(z[label + "_R"], R)
                np.testing.assert_array_equal(z[label + "_org"], o)
                result.update({label: z[label], label + "_R": R, label + "_org": o})
    return result


def read_pair(b, images):
    ref = templates(
        b, images["reference"], images["reference_R"], images["reference_org"]
    )
    fit = estimate(b, ref, images["rim"], images["rim_R"], images["rim_org"])
    if fit is None:
        raise ValueError("Two handles not confirmed. The reach was not issued.")
    delta, err = fit
    cmd = correction(delta)
    return cmd, {
        "delta_mm_deg": delta.tolist(),
        "residual": err.tolist(),
        "command_mm_deg": cmd.tolist(),
    }


def record(*, check=False, saved=False):
    case = next(cases(1, SEED))
    path = OUT / (NAME + ".npz") if saved or check else None
    b = Bench(mu=case["friction"])
    q, seq, plan, cmd = script(b, True)
    offset = case["block_mm_deg"]
    st = b.initial(seq["slide"][0], q, offset, case["sticks_mm_deg"])
    assert not st.qvel.any()
    legs = {}
    for key in ("slide", "reposition"):
        legs[key] = advance(b.m, *seq[key], state=st)
    with np.load(OUT / "selfserve.npz") as z:
        ref = z["qpos"][8000]
    images = views(b, ref, st.qpos, path)
    command, note = read_pair(b, images)
    legs["pickup"] = advance(b.m, *adjust(b, seq["pickup"], command), state=st)
    for key in ("flick", "turn"):
        legs[key] = advance(b.m, *seq[key], state=st)
    photo, R, org = camera_frame(b, st, path)
    read = free_pose(photo, R, org, b.food, b.Z)
    if read is None:
        raise ValueError("No reliable block silhouette")
    legs["transfer"], result = finish(b, st, plan, cmd, read, offset)
    trial, data = collect(b, legs, st, offset, photo, R, org, read, result)
    data.update(images)
    trial["registration"] = dict(note, source=case, time_ms=4000)
    return audit(b, NAME, trial, data, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--saved", action="store_true")
    args = p.parse_args()
    record(check=args.check, saved=args.saved)
