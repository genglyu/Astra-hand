"""A single ball/apple test, preserving the reference recordings and control files."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from demo import OUT, profile, save
from fruit import FINGER_DOF, PROPS, initial_pose, motion_args, play, specimen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=tuple(PROPS))
    p.add_argument("--yaw-deg", type=float, default=0)
    p.add_argument(
        "--delta-mm",
        nargs=3,
        type=float,
        metavar=("UP", "LATERAL", "DISTAL"),
        default=[0.0, 0.0, 0.0],
    )
    p.add_argument("--mass-g", type=float)
    p.add_argument("--friction", type=float, default=0.78)
    p.add_argument("--camera", action="store_true")
    p.add_argument("--seed", type=int, default=777)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--variant", type=Path)
    group.add_argument("--economy", action="store_true")
    group.add_argument("--simple", action="store_true")
    group.add_argument("--five", action="store_true")
    p.add_argument("--freeze", nargs="+", choices=tuple(FINGER_DOF), default=())
    p.add_argument(
        "--before-grip",
        action="store_true",
        help="Keep the specified drives at the initial open targets",
    )
    opt = p.parse_args()
    if opt.camera and opt.freeze:
        p.error("Freeze tests use fixed commands")
    if opt.before_grip and not opt.freeze:
        p.error("--before-grip requires --freeze")
    if opt.five and opt.kind != "apple":
        p.error("Use --five with apple and no other control profile")
    if opt.camera and opt.kind != "apple":
        p.error("The tag-based camera is calibrated for the apple")
    nominal = 1000 * PROPS[opt.kind][1]
    mass = nominal if opt.mass_g is None else opt.mass_g
    if (
        not np.isfinite([mass, opt.friction, opt.yaw_deg, *opt.delta_mm]).all()
        or min(mass, opt.friction) <= 0
    ):
        p.error("Use a finite pose, positive mass and positive friction")
    m = specimen(opt.kind)
    m.body("item").mass[:] *= mass / nominal
    m.body("item").inertia[:] *= mass / nominal
    m.geom("skin").friction[0] = opt.friction
    if mass != nominal:
        mj.mj_setConst(m, mj.MjData(m))
    angle = [np.deg2rad(opt.yaw_deg), 0, 0] if opt.yaw_deg else None
    delta = np.array(opt.delta_mm) * 0.001
    d = initial_pose(m, delta, angle)
    mj.mj_fwdPosition(m, d)
    if any(m.geom("skin").id in c.geom and c.dist < 0 for c in d.contact):
        p.error("Object intersects the hand at reset. Use a higher initial position.")
    config = json.loads(opt.variant.read_text()) if opt.variant else None
    if opt.economy:
        config = profile(opt.kind + "_economy")
    if opt.simple:
        config = profile(opt.kind + "_simple")
    if opt.five:
        config = profile("apple_five")
    r, data = play(
        opt.kind,
        m=m,
        rotation=angle,
        delta=delta,
        **motion_args(config),
        freeze=opt.freeze,
        before_grip=opt.before_grip,
        camera_seed=opt.seed if opt.camera else None,
    )
    r.update(
        friction=opt.friction,
        delta_mm=opt.delta_mm,
        yaw_deg=opt.yaw_deg,
        variant=opt.variant.name
        if opt.variant
        else next((v for v in ("economy", "simple", "five") if getattr(opt, v)), None),
    )
    save(opt.kind, r, data, OUT / "trial")
    print(json.dumps(r, indent=2))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
