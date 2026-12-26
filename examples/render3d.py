# SPDX-License-Identifier: MIT
"""Pictures of 3D point clouds for the examples: one small ball per point, on a white floor, with soft shadows.

The pictures need Mitsuba 3 (``pip install mitsuba``). Without it, the same view is drawn with matplotlib. The style follows
BeautifulPointCloud (https://github.com/hasancaslan/BeautifulPointCloud, MIT license).
"""

import importlib.util

import numpy as np

CAMERA, TARGET, FIELD = np.array([1.3, -4.4, 3.6]), np.array([0, 0, 0.62]), 23


def place(clouds, size=1.3, turn=0.0):
    """One map for all the ``clouds``, which puts them on the floor in front of the camera and keeps their proportions.

    ``size`` is the largest side of the box around all of them, and ``turn`` an angle around the vertical axis.
    """
    c, s = np.cos(turn), np.sin(turn)
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    points = np.concatenate([np.asarray(P, float) for P in clouds]) @ rotation
    low, high = points.min(0), points.max(0)
    scale = size / (high - low).max()
    origin = np.array([*(low + high)[:2] / 2, low[2]])
    return lambda P: (np.asarray(P, float) @ rotation - origin) * scale


def _ball():
    """Corners and triangles of a ball of radius 1: an octahedron whose triangles are cut in four, twice."""
    corners = np.concatenate([np.eye(3), -np.eye(3)])
    triangles = np.array([[0, 1, 2], [1, 3, 2], [3, 4, 2], [4, 0, 2], [1, 0, 5], [3, 1, 5], [4, 3, 5], [0, 4, 5]])
    for _ in range(2):
        a, b, c = np.moveaxis(corners[triangles], 1, 0)
        parts = [(a, a + b, c + a), (a + b, b, b + c), (c + a, b + c, c), (a + b, b + c, c + a)]
        points = np.concatenate([np.stack(part, 1) for part in parts]).reshape(-1, 3)
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        corners, triangles = np.unique(points.round(12), axis=0, return_inverse=True)
        triangles = triangles.reshape(-1, 3)
    return corners, triangles


def _balls(mi, P, colors, radius):
    """All the balls as one mesh, which is much faster than one object per point."""
    corners, triangles = _ball()
    n, k = len(P), len(corners)
    properties = mi.Properties()
    properties["bsdf"] = mi.load_dict({"type": "diffuse",
                                       "reflectance": {"type": "mesh_attribute", "name": "vertex_color"}})
    mesh = mi.Mesh("balls", n * k, n * len(triangles), has_vertex_normals=True, props=properties)
    mesh.add_attribute("vertex_color", 3, np.repeat(colors, k, 0).ravel().astype(np.float32))
    values = mi.traverse(mesh)
    values["vertex_positions"] = (P[:, None] + radius * corners).ravel().astype(np.float32)
    values["vertex_normals"] = np.tile(corners, (n, 1)).ravel().astype(np.float32)
    values["faces"] = (k * np.arange(n)[:, None, None] + triangles).ravel().astype(np.uint32)
    values.update()
    return mesh


def render(P, colors, size=640, spp=256, radius=0.02, globe=None):
    """Image of the cloud: one small ball per point, on a white floor, under one large lamp.

    ``colors`` are linear RGB values, shape (n, 3). ``globe=(center, radius)`` adds one large light gray ball.
    """
    import mitsuba as mi

    if mi.variant() is None:
        try:
            mi.set_variant("cuda_ad_rgb")
            mi.load_dict({"type": "sphere"})
        except Exception:
            mi.set_variant("scalar_rgb")
    T = mi.ScalarTransform4f
    scene = {
        "type": "scene",
        "integrator": {"type": "path"},
        "sensor": {"type": "perspective", "fov": FIELD,
                   "to_world": T().look_at(origin=CAMERA.tolist(), target=TARGET.tolist(), up=[0, 0, 1]),
                   "sampler": {"type": "independent", "sample_count": spp},
                   "film": {"type": "hdrfilm", "width": size, "height": size, "rfilter": {"type": "gaussian"}}},
        "floor": {"type": "rectangle", "to_world": T().translate([0, 0, -radius]).scale([20, 20, 1]),
                  "bsdf": {"type": "roughplastic", "distribution": "ggx", "alpha": 0.05, "int_ior": 1.46,
                           "diffuse_reflectance": {"type": "rgb", "value": [1.0, 1.0, 1.0]}}},
        "lamp": {"type": "rectangle",
                 "to_world": T().look_at(origin=[-4, -4, 20], target=[0, 0, 0], up=[0, 0, 1]).scale([10, 10, 1]),
                 "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [6.0, 6.0, 6.0]}}},
        "balls": _balls(mi, np.asarray(P, float), np.asarray(colors, float), radius),
    }
    if globe is not None:
        scene["globe"] = {"type": "sphere", "center": np.asarray(globe[0], float).tolist(), "radius": float(globe[1]),
                          "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.72, 0.74, 0.77]}}}
    return np.asarray(mi.util.convert_to_bitmap(mi.render(mi.load_dict(scene))))[..., :3]


def draw(ax, P, color, *, radius=0.025, size=480, spp=256, globe=None, window=(0.06, 0.94, 0.02, 0.9), plain=False):
    """Draw the cloud, already in its place, on a normal axis. ``color``: one color, or an array (n, 3) or (n, 4).

    ``window`` is the part of the view that is shown: left, right, bottom and top, between 0 and 1.
    ``plain=True`` draws with matplotlib even when Mitsuba is installed.
    """
    from matplotlib.colors import to_rgba_array
    from matplotlib.patches import Circle

    P = np.asarray(P, float)
    colors = np.broadcast_to(to_rgba_array(color)[:, :3], (len(P), 3))
    ax.set_axis_off()
    if not plain and importlib.util.find_spec("mitsuba") is not None:
        left, right, bottom, top = (round(size * v) for v in window)
        image = render(P, colors**2.2, size, spp, radius, globe)[size - top:size - bottom, left:right]
        ax.imshow(image, interpolation="lanczos")
        return
    forward = (TARGET - CAMERA) / np.linalg.norm(TARGET - CAMERA)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(right, forward), forward], 1)
    if globe is not None:
        center, large = np.asarray(globe[0], float), globe[1]
        x, y, depth = (center - CAMERA) @ axes
        ax.add_patch(Circle((x / depth, y / depth), large / depth, color="0.9", lw=0))
        front = np.sum((P - center) * (CAMERA - P), 1) > 0
        P, colors = P[front], colors[front]
    x, y, depth = ((P - CAMERA) @ axes).T
    far = np.argsort(-depth)
    light = 1 - 0.45 * (depth - depth.min()) / max(np.ptp(depth), 1e-12)
    ax.scatter((x / depth)[far], (y / depth)[far], s=(170 * radius) ** 2, color=(colors * light[:, None])[far], lw=0)
    limits = np.tan(np.radians(FIELD / 2)) * (2 * np.array(window) - 1)
    ax.set(xlim=limits[:2], ylim=limits[2:], aspect="equal")
