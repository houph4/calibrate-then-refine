"""Exact convex-hull diameter using bounding-box pruning of point blocks."""

import numpy as np
from scipy.spatial.distance import cdist


def exact_mesh_diameter(mesh):
    points = np.asarray(mesh.convex_hull.vertices, dtype=np.float64)
    if len(points) < 512:
        diameter = max(
            float(cdist(points[i : i + 512], points).max()) for i in range(0, len(points), 512)
        )
    else:
        points = points[np.argsort(points[:, 0])]
        groups = [points[i : i + 256] for i in range(0, len(points), 256)]
        lows = np.asarray([g.min(axis=0) for g in groups])
        highs = np.asarray([g.max(axis=0) for g in groups])
        extreme = points[np.unique(np.r_[points.argmin(axis=0), points.argmax(axis=0)])]
        diameter = float(cdist(extreme, extreme).max())
        for i, group in enumerate(groups):
            upper = np.maximum(np.abs(lows[i] - highs[i:]), np.abs(highs[i] - lows[i:]))
            # A conservative margin avoids pruning on floating-point roundoff.
            margin = max(1e-15, abs(diameter) * 1e-12)
            possible = np.flatnonzero(
                np.sum(upper * upper, axis=1) >= max(0.0, diameter - margin) ** 2
            )
            for offset in possible:
                diameter = max(diameter, float(cdist(group, groups[i + offset]).max()))
    if not 0 < diameter < float("inf"):
        raise ValueError("Calibrated mesh has invalid diameter")
    return diameter
