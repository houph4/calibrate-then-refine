"""Perspective-correct triangle z-buffer in camera millimeters, integer pixel centers."""

import numpy as np
from numba import njit


@njit(cache=False)
def rasterize(vertices, faces, fx, fy, cx, cy, width, height):
    depth = np.zeros((height, width), np.float64)
    for face in faces:
        p0, p1, p2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        z0, z1, z2 = p0[2], p1[2], p2[2]
        if min(z0, z1, z2) <= 1e-6:
            continue
        x0, y0 = fx * p0[0] / z0 + cx, fy * p0[1] / z0 + cy
        x1, y1 = fx * p1[0] / z1 + cx, fy * p1[1] / z1 + cy
        x2, y2 = fx * p2[0] / z2 + cx, fy * p2[1] / z2 + cy
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-12:
            continue
        lo_x = max(0, int(np.ceil(min(x0, x1, x2))))
        hi_x = min(width - 1, int(np.floor(max(x0, x1, x2))))
        lo_y = max(0, int(np.ceil(min(y0, y1, y2))))
        hi_y = min(height - 1, int(np.floor(max(y0, y1, y2))))
        for iy in range(lo_y, hi_y + 1):
            for ix in range(lo_x, hi_x + 1):
                a = ((y1 - y2) * (ix - x2) + (x2 - x1) * (iy - y2)) / denominator
                b = ((y2 - y0) * (ix - x2) + (x0 - x2) * (iy - y2)) / denominator
                c = 1 - a - b
                if min(a, b, c) < -1e-8:
                    continue
                z = 1 / (a / z0 + b / z1 + c / z2)
                if depth[iy, ix] == 0 or z < depth[iy, ix]:
                    depth[iy, ix] = z
    return depth


class CPURenderer:
    def __init__(self, vertices, faces, width=640, height=480):
        self.vertices = np.asarray(vertices, np.float64)
        self.faces = np.asarray(faces, np.int64)
        self.width = width
        self.height = height
        self.cache = {}

    def render_object(self, obj_id, R, t, fx, fy, cx, cy):
        key = np.r_[np.asarray(R).ravel(), np.asarray(t).ravel(), fx, fy, cx, cy].tobytes()
        if key not in self.cache:
            transformed = self.vertices @ R.T + np.asarray(t).reshape(1, 3)
            if transformed[:, 2].min() <= 0:
                raise ValueError("Near-plane clipping outside supported local protocol")
            value = rasterize(transformed, self.faces, fx, fy, cx, cy, self.width, self.height)
            if len(self.cache) >= 6:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = value
        return {"depth": self.cache[key]}
