"""Shared apple surface in metres, for physics and both renderers."""

import numpy as np


def apple_xyz(lat, lon):
    """Mildly five-lobed shell with broader shoulders and narrower base."""
    s, c = np.sin(lat), np.cos(lat)
    rib = np.cos(5 * lon + 0.36 * s)
    r = (
        0.036
        * c
        * (1.0 + 0.163 * s + 0.155 * s * s)
        * (1.0 + 0.022 * rib + 0.012 * np.sin(2 * lon + 0.45))
    )
    z = (
        0.032 * s
        + 0.0013 * rib * s * c
        - 0.0058 * np.exp(-((r / 0.010) ** 2)) * (s > 0)
        + 0.0031 * np.exp(-((r / 0.011) ** 2)) * (s < 0)
    )
    return np.stack((r * np.cos(lon), r * np.sin(lon), z), axis=-1)


def apple_points(nlat=17, nlon=32):
    aa, bb = np.meshgrid(
        np.linspace(-np.pi / 2, np.pi / 2, nlat),
        np.arange(nlon) * 2 * np.pi / nlon,
        indexing="ij",
    )
    return apple_xyz(aa, bb)


def shell(kind, latitudes=121, longitudes=240):
    """Watertight latitude bands in metres. Winding points outwards."""
    n = longitudes
    s = np.linspace(-np.pi / 2, np.pi / 2, latitudes)
    lat, lon = np.meshgrid(s[1:-1], np.arange(n) * 2 * np.pi / n, indexing="ij")
    lat = np.r_[-np.pi / 2, lat.ravel(), np.pi / 2]
    lon = np.r_[0, lon.ravel(), 0]
    unit = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )
    xyz = apple_xyz(lat, lon) if kind == "apple" else 0.034 * unit
    faces = []
    for j in range(n):
        k = (j + 1) % n
        faces.append((0, 1 + k, 1 + j))
        prev = len(xyz) - 1 - n
        faces.append((prev + j, prev + k, len(xyz) - 1))
    for row in range(latitudes - 3):
        base = 1 + n * row
        for j in range(n):
            i = base + j
            k = base + (j + 1) % n
            faces.append((i, k, k + n, i + n))
    if kind == "ball":
        x, y, z = unit.T
        lines = 0.83 * x + 0.35 * z + 0.28 * np.sin(4 * y + z)
        rgb = np.tile([0.004, 0.41, 0.55], (len(x), 1))

        def band(a, b, width, color):
            mask = np.clip(0.5 + (a - b) / width, 0.0, 1.0)[:, None]
            rgb[:] = rgb * (1.0 - mask) + mask * color

        band(-lines, 0.28, 0.035, [0.003, 0.062, 0.24])
        band(lines, 0.28, 0.035, [0.003, 0.18, 0.42])
        band(-abs(lines + 0.205), -0.071, 0.031, [0.91, 0.97, 1.0])
        band(-abs(lines - 0.207), -0.019, 0.03, [0.68, 1.0, 0.84])
        band(-abs(lines + 0.394), -0.023, 0.03, [0.012, 0.63, 0.61])
        # An off-axis orange dot follows a single material direction.
        dot = unit @ np.array([0.0, 0.60, 0.80])
        band(dot, 0.899, 0.009, [0.006, 0.038, 0.113])
        band(dot, 0.917, 0.009, [0.96, 0.985, 1.0])
        band(dot, 0.942, 0.009, [1.0, 0.16, 0.013])
        other = unit @ np.array([0.0, -0.8, 0.6])
        band(other, 0.961, 0.006, [0.004, 0.035, 0.078])
        band(other, 0.974, 0.006, [0.98, 0.96, 0.77])
    else:
        rng = np.random.default_rng(72245)
        x, y, z = unit.T
        wave = lon + 0.04 * np.sin(2.2 * lat + np.sin(lon * 7)) + 0.04 * lat
        lines = (
            np.sin(19 * wave)
            + np.sin(35 * wave + 0.6)
            + np.sin(53 * wave - 2)
            + np.sin(91 * wave + lat * 2.6)
        ) * 0.16
        # Dark blush, pale lenticels and a warm patch below the stem.
        sun = np.clip(
            0.35
            + 0.29 * y
            + 0.19 * x
            + 0.12 * z
            + 0.21 * lines
            + 0.05 * np.sin(5 * lon + lat),
            0,
            1,
        )
        yellow = (
            np.clip(((z - 0.785) * 2.1 + 0.25 * x + 0.20 * sun + 0.22 * lines), 0, 1)
            ** 1.55
        )
        speck = rng.random(len(lat))
        rgb = np.stack(
            [
                0.31 + 0.40 * sun + 0.13 * lines,
                0.007 + 0.014 * sun + 0.003 * lines,
                0.008 + 0.007 * sun,
            ],
            1,
        )
        rgb = (1 - yellow[:, None]) * rgb + yellow[:, None] * [0.87, 0.38, 0.028]
        rgb *= rng.uniform(0.93, 1.08, (len(lat), 1))
        rgb[speck > 0.993] = [0.91, 0.49, 0.125]
        rgb[speck < 0.012] *= 0.64
    return xyz, faces, rgb


def branch(n=12):
    t = np.linspace(0.0, 1.0, n)
    return np.stack(
        [0.003 * t**1.4, -0.0025 * np.sin(t * 2), 0.025 + 0.018 * t], axis=1
    )


def leaf():
    t, h = np.meshgrid(np.linspace(0, 1, 33), np.linspace(-1, 1, 13), indexing="ij")
    width = 0.0072 * np.sin(t * np.pi) ** 0.8
    xyz = np.stack(
        [
            0.002 + 0.021 * t + 0.001 * h * width * 30,
            -0.002 - 0.007 * t + width * h,
            0.037
            + 0.0065 * np.sin(t * np.pi * 0.91)
            - 0.004 * t
            - 0.0025 * abs(h) * np.sin(np.pi * t)
            + 0.001 * h,
        ],
        -1,
    )
    rgb = np.stack([0.034 + 0.046 * t, 0.136 + 0.22 * t, 0.009 + 0.009 * t], -1)
    rgb[:, 6] = [0.24, 0.37, 0.045]
    faces = [(i, i + 13, i + 14, i + 1) for i in range(32 * 13) if i % 13 < 12]
    return xyz.reshape(-1, 3), faces, rgb.reshape(-1, 3)


# Optical variant only. Local positions and normals of two colored fiducials.
LON = np.array([-np.pi / 2, np.pi / 2])
LAT = np.full(2, 1.20)
MARKS = apple_xyz(LAT, LON)
TAN = apple_xyz(LAT, LON + 0.001) - MARKS
RISE = apple_xyz(LAT + 0.001, LON) - MARKS
NORM = np.cross(TAN, RISE)
NORM /= np.linalg.norm(NORM, axis=1, keepdims=True)
