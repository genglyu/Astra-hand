"""Isaac Sim / PhysX. No asset server or ROS runtime required."""

import json
import os
import traceback
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "width": 640,
        "height": 480,
        "multi_gpu": False,
        "disable_viewport_updates": True,
        "limit_cpu_threads": 4,
    }
)
import numpy as np
import omni.timeline
import omni.usd
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics

OUT = Path("/out")
MODEL = "/wave_01/sharpa_wave_high_fidelity/right_sharpa_wave_high_fidelity/right_sharpa_wave.usda"
HZ = 1000
TRANSFER = os.environ.get("TRANSFER") == "charge"


def build(stage):
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, "/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    px.CreateTimeStepsPerSecondAttr(HZ)
    px.CreateEnableGPUDynamicsAttr(False)
    hand = UsdGeom.Xform.Define(stage, "/World/Hand")
    hand.GetPrim().GetReferences().AddReference(MODEL)
    if not TRANSFER:
        hand.AddRotateYOp(opSuffix="palmUp").Set(-90)
    stage.GetPrimAtPath("/World/Hand/physicsScene").SetActive(False)
    pen = UsdGeom.Capsule.Define(stage, "/World/Pen")
    pen.CreateAxisAttr("Z" if TRANSFER else "Y")
    pen.CreateHeightAttr(0.13)
    pen.CreateRadiusAttr(0.006)
    pen.AddTranslateOp().Set(
        Gf.Vec3d(0.0, 0.0, 0.32) if TRANSFER else Gf.Vec3d(-0.154, 0, 0.036)
    )
    pen.CreateDisplayColorAttr([(0.99, 0.25, 0.04)])
    UsdPhysics.CollisionAPI.Apply(pen.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(pen.GetPrim())
    UsdPhysics.MassAPI.Apply(pen.GetPrim()).CreateMassAttr(0.014)
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            col = PhysxSchema.PhysxCollisionAPI.Apply(p)
            col.CreateContactOffsetAttr(0.0005)
            col.CreateRestOffsetAttr(0.0)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(700)
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    view = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(-0.32, -0.32, 0.34), Gf.Vec3d(-0.1, 0.01, 0.015), Gf.Vec3d(0, 0, 1)
    )
    camera.AddTransformOp().Set(view.GetInverse())
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10))
    camera.CreateFocalLengthAttr(31.0)
    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(scenes) != 1 or len(roots) != 1:
        raise RuntimeError("Expected one scene and one articulation")
    if not TRANSFER:
        # Persist only the simulation, removing Kit's transient viewport prim.
        from pxr import Sdf

        layer = Sdf.Layer.CreateAnonymous()
        layer.TransferContent(stage.GetRootLayer())
        if layer.GetPrimAtPath("/Render"):
            del layer.rootPrims["Render"]
        text = layer.ExportToString().replace(
            "@/wave_01/", "@../../assets/sharpa/wave_01/"
        )
        (OUT / "scene.usda").write_text(text)


def probe(robot, pen, names):
    joint = names.index("right_index_MCP_FE")
    target = np.zeros((1, 22), dtype=np.float32)
    rows = []
    t0 = SimulationManager.get_simulation_time()
    for i in range(60):
        if i == 20:
            target[0, joint] = 0.32
        robot.set_dof_position_targets(target)
        SimulationManager.step(steps=10)
        time = SimulationManager.get_simulation_time() - t0
        xyz = pen.get_world_poses()[0].numpy()[0]
        pos = robot.get_dof_positions().numpy()[0, joint]
        rows.append([time, *xyz, pos])
    r = np.array(rows, dtype=float)
    np.savetxt(
        OUT / "probe.csv",
        r,
        delimiter=",",
        header="t_s,x_m,y_m,z_m,index_mcp_fe_rad",
        comments="",
    )
    lift = float(r[35:, 3].max() - r[19, 3])
    passed = bool(
        np.isfinite(r).all()
        and abs(r[-1, 0] - 0.6) < 1e-5
        and 0.01 < r[19, 3] < 0.022
        and 0.004 < lift < 0.025
        and abs(r[-1, 4] - 0.32) < 0.04
        and 0.01 < r[-1, 3] < 0.04
    )
    return {
        "test": "probe",
        "simulation_s": r[-1, 0],
        "settled_z_mm": r[19, 3] * 1000,
        "lift_mm": lift * 1000,
        "index_mcp_fe_rad": r[-1, 4],
        "passed": passed,
    }


def transfer(robot, pen, names):
    """Apply the MuJoCo targets to PhysX once. No state updates after reset."""
    trace = np.load("/reference/charge.npz")
    source = list(trace["joints"])
    order = [source.index(n) for n in names]
    q = trace["qpos"][0]
    robot.set_dof_positions(q[order].astype(np.float32))
    robot.set_dof_velocities(np.zeros(22, dtype=np.float32))
    pen.set_world_poses(q[22:25].astype(np.float32), q[25:29].astype(np.float32))
    pen.set_velocities([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    trajectory = []
    for step, target in enumerate(trace["ctrl"], 1):
        robot.set_dof_position_targets(target[order].astype(np.float32))
        SimulationManager.step()
        if step % 5 == 0:
            pos, quat = pen.get_world_poses()
            trajectory.append([step / HZ, *pos.numpy()[0], *quat.numpy()[0]])
            if pos.numpy()[0, 2] < 0:
                break
    r = np.asarray(trajectory, dtype=float)
    np.savetxt(
        OUT / "transfer.csv",
        r,
        delimiter=",",
        header="t_s,x_m,y_m,z_m,qw,qx,qy,qz",
        comments="",
    )
    w, x, y, z = r[:, 4:].T
    a = np.stack(
        [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1
    )
    proj = a @ [np.sin(0.42), 0, np.cos(0.42)]
    theta = np.unwrap(np.arctan2(-a[:, 1], proj))
    turns = float((theta[-1] - theta[min(35, len(r) - 1)]) / (2 * np.pi))
    depth = float(np.hypot(a[:, 1], proj).min())
    return {
        "test": "transfer",
        "simulation_s": r[-1, 0],
        "turns": turns,
        "min_projection": depth,
        "end_z_mm": r[-1, 3] * 1000,
        "completed_two_turns": bool(
            abs(turns - 2) < 0.06 and depth > 0.08 and r[-1, 3] > 0.1
        ),
    }


def main():
    stage = omni.usd.get_context().get_stage()
    build(stage)
    robot = Articulation("/World/Hand")
    pen = RigidPrim("/World/Pen")
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    app.update()
    names = list(robot.dof_names)
    if len(set(names)) != 22 or abs(SimulationManager.get_physics_dt() - 1 / HZ) > 1e-7:
        raise RuntimeError("Incorrect Wave 01 DOF count or integration step")
    report = (transfer if TRANSFER else probe)(robot, pen, names)
    report.update(engine="Isaac Sim 6.3.0 / PhysX", joint_names=names, hz=HZ)
    (OUT / (report["test"] + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print("WAVE01", json.dumps(report), flush=True)
    timeline.stop()
    if not TRANSFER and not report["passed"]:
        raise RuntimeError("PhysX probe failed")


try:
    main()
except Exception:
    traceback.print_exc()
    app.close(exit_code=1, skip_cleanup=True)
    raise
else:
    app.close(skip_cleanup=True)
