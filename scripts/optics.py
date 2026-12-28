"""Calibrated RGB(D) views of a marked pen. Only the scene renderer receives qpos."""

from dataclasses import dataclass

import numpy as np

W, H = 480, 360
AIM = np.array([0.0, 0.020, 0.152])


@dataclass
class Lens:
    name: str
    pos: tuple
    focal: float

    @property
    def basis(self):
        v = np.array(self.pos) - AIM
        z = -v / np.linalg.norm(v)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z])

    def project(self, pts):
        ray = (pts - self.pos) @ self.basis.T
        return ray[..., :2] * self.focal / np.maximum(ray[..., 2, None], 0.005) + [
            W / 2,
            H / 2,
        ]

    def unit(self, uv):
        v = (uv - [W / 2, H / 2]) / self.focal
        u = np.concatenate([v, np.ones_like(v[..., :1])], axis=-1) @ self.basis
        return u / np.linalg.norm(u, axis=-1, keepdims=True)


RIG = (
    Lens("wrist_A", (0.12, 0.12, 0.05), 355.0),
    Lens("wrist_B", (-0.12, -0.11, 0.045), 390.0),
    Lens("head", (0.21, 0.340, 0.505), 955.0),
    Lens("side", (0.37, -0.28, 0.295), 940.0),
)
COLORS = np.array(
    [
        [0.008, 0.038, 0.98],
        [0.96, 0.95, 0.012],
        [0.99, 0.012, 0.015],
        [0.014, 0.97, 0.025],
        [0.96, 0.016, 0.93],
        [0.018, 0.95, 0.96],
    ]
)
TINT = np.array(
    [[0, 0, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.uint8
)


def paint(scene, pose, striped=True, dense=False):
    import mujoco as mj
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_quat(pose[25:], scalar_first=True).as_matrix()
    c = pose[22:25]

    def element(shape, size, local, attitude, color):
        g = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(
            g,
            shape,
            np.asarray(size, dtype=float),
            c + rot @ local,
            (rot @ attitude).ravel(),
            np.array([*color, 1.0], np.float32),
        )
        g.specular = 0.0
        g.shininess = 0.0
        g.emission = 0.16

    if dense:
        from spin_camera import BAND_WIDTH_MM, BANDS_MM, RAILS, TINTS

        for shift, tint in zip(BANDS_MM, TINTS):
            element(
                mj.mjtGeom.mjGEOM_CYLINDER,
                [0.006045, BAND_WIDTH_MM * 0.0005, 0],
                [0.0, 0.0, shift * 0.001],
                np.eye(3),
                tint,
            )
        if striped:
            for j, tint in enumerate(RAILS):
                ortho = Rotation.from_euler("z", j * np.pi / 2).as_matrix()
                for shift in (-51.5, -35.0, 35.0, 51.5):
                    element(
                        mj.mjtGeom.mjGEOM_BOX,
                        [0.000055, 0.00092, 0.004],
                        ortho @ [0.006, 0.0, shift * 0.001],
                        ortho,
                        tint,
                    )
        return
    for sign, tint in zip((-1, 1), COLORS[:2]):
        element(
            mj.mjtGeom.mjGEOM_CYLINDER,
            [0.006045, 0.003, 0],
            [0.0, 0.0, sign * 0.060],
            np.eye(3),
            tint,
        )
    if not striped:
        return
    # Four distinct axial stripes, split into two windows by the grip. All are visual only.
    for j, tint in enumerate(COLORS[2:]):
        a = j * np.pi / 2
        ortho = Rotation.from_euler("z", a).as_matrix()
        for sign in (-1, 1):
            element(
                mj.mjtGeom.mjGEOM_BOX,
                [0.000055, 0.00092, 0.009],
                ortho @ [0.006, 0.0, sign * 0.044],
                ortho,
                tint,
            )


class Renderer:
    def __init__(self):
        import mujoco as mj
        from weighted import build

        self.m = m = build()
        self.d = mj.MjData(m)
        m.vis.global_.offwidth = W
        m.vis.global_.offheight = H
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = 0.54
        m.vis.headlight.diffuse[:] = 0.54
        m.vis.headlight.specular[:] = 0.18
        m.geom("barrel").rgba[:] = [0.18, 0.18, 0.18, 1.0]
        # Neutral coatings separate the hand from the brightly painted cylinder.
        for a in (m.mat_rgba, m.geom_rgba):
            a[:, :3] = a[:, :3].mean(1)[:, None]
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.opt.sitegroup[:] = 0
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = AIM
        self.render = mj.Renderer(m, height=H, width=W)
        self.dq = np.zeros(m.nv)

    def close(self):
        self.render.close()

    def image(self, qpos, view, depth=False, striped=True, shift=None, dense=False):
        import mujoco as mj

        cam = RIG[view]
        self.cam.lookat[:] = AIM if shift is None else AIM + shift
        v = np.array(cam.pos) - AIM
        self.m.vis.global_.fovy = np.rad2deg(2 * np.arctan(0.5 * H / cam.focal))
        self.cam.distance = np.linalg.norm(v)
        self.cam.elevation = -np.rad2deg(np.arcsin(v[2] / self.cam.distance))
        self.cam.azimuth = 180 + np.rad2deg(np.arctan2(v[1], v[0]))
        self.d.qpos[:] = qpos
        mj.mj_fwdPosition(self.m, self.d)
        self.render.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        self.render.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        paint(self.render.scene, qpos, striped, dense=dense)
        image = self.render.render()
        if not depth:
            return image, None
        self.render.enable_depth_rendering()
        z = self.render.render()
        self.render.disable_depth_rendering()
        return image, z


def classify(image):
    # Saturation and hue only. Background: grey and black. No segmentation IDs.
    c = image.reshape(-1, 3)
    r, g, b = c.T
    lo = np.minimum(np.minimum(r, g), b)
    hi = np.maximum(np.maximum(r, g), b)
    ix = np.flatnonzero((hi - lo) > 42)
    v = c[ix].astype(np.int16)
    flags = v * 2 > (hi[ix].astype(np.int16) + lo[ix])[:, None]
    bits = flags[:, 0] * 4 + flags[:, 1] * 2 + flags[:, 2]
    label = np.array([-1, 0, 3, 5, 2, 4, 1, -1])[bits]
    return ix, label


def measure(image, depth=None):
    # [u,v,pixel count,median depth, xx,xy,yy] for each color class.
    ix, cls = classify(image)
    y, x = np.divmod(ix, W)
    result = np.zeros((6, 7), dtype=np.float32)
    for j in range(6):
        keep = cls == j
        n = int(keep.sum())
        if n < (12 if j < 2 else 4):
            continue
        a = x[keep] + 0.5
        b = y[keep] + 0.5
        ua, ub = a.mean(), b.mean()
        ax = a - ua
        by = b - ub
        result[j] = [ua, ub, n, 0, np.mean(ax * ax), np.mean(ax * by), np.mean(by * by)]
        if depth is not None:
            result[j, 3] = np.median(depth.ravel()[ix[keep]])
    # Coarse silhouette, thresholded directly from RGB pixels.
    grey = np.ascontiguousarray(image[:, :, 0] > 18)
    grey.ravel()[ix] = False
    mask = grey.reshape(15, 24, 20, 24).sum(axis=(1, 3), dtype=np.uint16) / 576.0
    return result, mask
