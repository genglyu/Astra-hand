"""Export render-only USD animation from measured MuJoCo states, in metres."""

import os

import mujoco as mj
import numpy as np
from demo import OUT, model
from hand import MODEL, ROOT
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
from scipy.spatial.transform import Rotation


def samples(name, m, states=None):
    if states is None:
        with np.load(OUT / f"{name}.npz") as data:
            states = {"qpos": data["qpos"]}
    q = states["qpos"]
    d = mj.MjData(m)
    indices = np.arange(0, len(q), 5)
    poses = np.empty((len(indices), m.nbody, 7))
    for i, j in enumerate(indices):
        d.qpos[:] = q[j]
        mj.mj_kinematics(m, d)
        poses[i, :, :3] = d.xpos
        poses[i, :, 3:] = d.xquat
    names = [m.body(j).name for j in range(m.nbody)]
    (ROOT / ".cache").mkdir(exist_ok=True)
    np.savez_compressed(
        ROOT / ".cache" / f"{name}_poses.npz", poses=poses, names=names, indices=indices
    )
    return poses, indices


def animate(prim, poses):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    pos = xf.AddTranslateOp(opSuffix="sample")
    ori = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, opSuffix="sample")
    prev = poses[0, 3:]
    for t, row in enumerate(poses):
        quat = row[3:] if prev @ row[3:] >= 0 else -row[3:]
        pos.Set(Gf.Vec3d(*row[:3]), t)
        ori.Set(Gf.Quatd(*quat), t)
        if not t:
            pos.Set(Gf.Vec3d(*row[:3]))
            ori.Set(Gf.Quatd(*quat))
        prev = quat


def add_surface(stage, group, kind):
    from pxr import Vt
    from shape import branch, leaf, shell

    def mesh(label, values):
        points, faces, colors = values
        obj = UsdGeom.Mesh.Define(stage, group.GetPath().AppendChild(label))
        obj.CreateSubdivisionSchemeAttr("none")
        obj.CreatePointsAttr(
            Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32))
        )
        obj.CreateFaceVertexCountsAttr([len(f) for f in faces])
        obj.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        obj.CreateDoubleSidedAttr(True)
        primvar = obj.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        primvar.Set(Vt.Vec3fArray.FromNumpy(np.asarray(colors, dtype=np.float32)))
        obj.CreateExtentAttr([Gf.Vec3f(*points.min(0)), Gf.Vec3f(*points.max(0))])

    mesh("Skin", shell(kind, 81, 160))
    if kind == "apple":
        stem = UsdGeom.BasisCurves.Define(stage, group.GetPath().AppendChild("Stem"))
        stem.CreateTypeAttr("linear")
        stem.CreateCurveVertexCountsAttr([len(branch())])
        stem.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(branch().astype(np.float32)))
        stem.CreateWidthsAttr([0.0027])
        stem.SetWidthsInterpolation("constant")
        stem.CreateDisplayColorAttr([(0.134, 0.032, 0.005)])
        mesh("Leaf", leaf())


def export(name, m, out=OUT, *, cache_key=None):
    with np.load(out / f"{name}.npz") as source:
        poses, indices = samples(cache_key or name, m, source)
    path = out / f"{name}_replay.usdc"
    prop = name in ("ball", "apple")
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(indices) - 1)
    stage.SetTimeCodesPerSecond(200)
    stage.SetFramesPerSecond(200)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    motion = UsdGeom.Xform.Define(stage, "/World/Replay")
    if name == "flip" or prop:
        motion.AddRotateYOp().Set(-90)
    root = UsdGeom.Xform.Define(stage, "/World/Replay/Hand").GetPrim()
    root.GetReferences().AddReference(os.path.relpath(MODEL.with_suffix(".usda"), out))
    for p in list(root.GetChildren()):
        link = p.GetName()
        if link in (
            "root_joint",
            "joints",
            "physicsScene",
            "PhysicsMaterials",
        ) or link.endswith("_fingertip"):
            p.SetActive(False)
            continue
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        p.RemoveAPI(UsdPhysics.RigidBodyAPI)
        p.RemoveAPI(UsdPhysics.MassAPI)
        p.GetChild("collisions").SetActive(False)
        b = m.body(link.replace("_elastomer", "_DP")).id
        track = poses[:, b].copy()
        if link.endswith("_elastomer"):
            # Vendor separates the tactile pad as a fixed link in USD.
            def rest(pr):
                return np.array(UsdGeom.Xformable(pr).GetLocalTransformation()).T

            src = Usd.Stage.Open(str(MODEL.with_suffix(".usda")))
            parent = src.GetDefaultPrim()
            local = np.linalg.inv(rest(parent.GetChild(m.body(b).name))) @ rest(
                parent.GetChild(link)
            )
            rot = Rotation.from_quat(track[:, 3:], scalar_first=True)
            track[:, :3] += rot.apply(local[:3, 3])
            track[:, 3:] = (rot * Rotation.from_matrix(local[:3, :3])).as_quat(
                scalar_first=True
            )
        animate(p, track)
    if prop:
        group = UsdGeom.Xform.Define(stage, "/World/Replay/Item")
        animate(group.GetPrim(), poses[:, m.body("item").id])
        add_surface(stage, group, name)
    else:
        pen = UsdGeom.Xform.Define(stage, "/World/Replay/Pen")
        animate(pen.GetPrim(), poses[:, m.body("pen").id])

        def section(label, z, radius, length, color, kind=UsdGeom.Cylinder):
            g = kind.Define(stage, pen.GetPath().AppendChild(label))
            g.CreateRadiusAttr(radius)
            g.CreateHeightAttr(length)
            g.CreateDisplayColorAttr([color])
            g.AddTranslateOp().Set((0.0, 0.0, z))

        section("Core", 0, 0.006, 0.130, (0.94, 0.235, 0.021), UsdGeom.Capsule)
        for sign, label in [(-1, "A"), (1, "B")]:
            section("Grip" + label, sign * 0.050, 0.00605, 0.021, (0.042, 0.059, 0.074))
            for n in range(3):
                section(
                    f"Band{label}{n}",
                    sign * (0.044 + 0.0025 * n),
                    0.00609,
                    0.00075,
                    (0.8, 0.85, 0.87),
                )
        section("Marker", 0, 0.00605, 0.004, (1.0, 0.9, 0.7))
        section("BlueEnd", -0.063, 0.00606, 0.004, (0.01, 0.24, 0.92))
        if name == "weighted":
            section("Weight", 0.049, 0.00612, 0.016, (0.92, 0.51, 0.057))
            section("Balance", 0.014, 0.0061, 0.0034, (0.97, 0.94, 0.9))
            section("EndB", 0.063, 0.0061, 0.004, (0.92, 0.51, 0.057))
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(700)
    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    eye, target = (
        ((0.27, 0.31, 0.25), (0.01, 0, 0.104))
        if name in ("charge", "weighted")
        else ((-0.47, 0.13, 0.2), (-0.13, 0, 0.07))
    )
    if prop:
        eye, target = (-0.172, -0.151, 0.265), (-0.067, 0, 0.042)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    cam.AddTransformOp().Set(view.GetInverse())
    cam.CreateClippingRangeAttr((0.005, 10))
    cam.CreateFocalLengthAttr(22)
    stage.GetRootLayer().Save()
    for i in range(1, m.nbody - 1):
        link = root.GetChild(m.body(i).name)
        assert any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(link)), link
    assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse())
    print(path, len(indices), "frames")


if __name__ == "__main__":
    m = model()
    for name in ("charge", "flip"):
        export(name, m)
