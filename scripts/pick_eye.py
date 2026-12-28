"""A calibrated external handover camera. It sees the entire physical scene.

The extrinsic is frozen for an attempt. For a left-handed skill the output
is reflected into the canonical right-hand image coordinates before use.
"""

import mujoco as mj
import numpy as np
from optics import RIG, H, W, paint
from spin_camera import VIEW, observe, read
from t800_dual import NQ, PALMS


class Station:
    def __init__(self, rig, q, side=0):
        self.side = side
        self.rig = rig
        d = rig.d
        d.qpos[:NQ] = q[:NQ]
        mj.mj_kinematics(rig.m, d)
        h = d.body(PALMS["left" if side else "right"])
        self.base = h.xpos.copy()
        self.axes = h.xmat.reshape(3, 3) @ np.diag([1.0, 1.0 - 2 * side, 1.0])
        cam = RIG[VIEW]
        self.pos = self.base + self.axes @ cam.pos
        self.view = cam.basis @ self.axes.T
        self.focal = cam.focal

    def image(self, q):
        rig = self.rig
        rig.d.qpos[:] = q
        mj.mj_fwdPosition(rig.m, rig.d)
        r = rig.r
        r.update_scene(rig.d, camera="table_rgb", scene_option=rig.opt)
        sc = r.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        paint(sc, q[NQ - 22 : NQ + 7], dense=True)
        for eye in sc.camera:
            eye.pos[:] = self.pos
            eye.forward[:] = self.view[2]
            eye.up[:] = -self.view[1]
            eye.frustum_near = 0.02
            eye.frustum_far = 5.0
            eye.frustum_bottom = -0.01 * H / self.focal
            eye.frustum_top = 0.01 * H / self.focal
            eye.frustum_width = 0.0
            eye.frustum_center = 0.0
        if r._gl_context:
            r._gl_context.make_current()
        viewport = mj.MjrRect(0, 0, W, H)
        mj.mjr_render(viewport, sc, r._mjr_context)
        pixels = np.empty((H, W, 3), dtype=np.uint8)
        mj.mjr_readPixels(pixels, None, viewport, r._mjr_context)
        return pixels[::-1, :: -1 if self.side else 1].copy()

    def sample(self, q, direction):
        frame = self.image(q)
        fit = observe(read(frame)[::direction])
        return frame, fit[1][[0, -1]].copy() if fit is not None else np.full(
            (2, 2), np.nan
        )
