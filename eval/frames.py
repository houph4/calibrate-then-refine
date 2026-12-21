"""Evaluation-only similarity fit from a generated object to the CAD frame."""

import itertools
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def sample(mesh, n, seed):
    return trimesh.sample.sample_surface(mesh, n, seed=seed)[0]


def umeyama(x, y):
    a = x.mean(0)
    b = y.mean(0)
    X = x - a
    Y = y - b
    u, s, vt = np.linalg.svd(X.T @ Y)
    D = np.eye(3)
    D[-1, -1] = np.linalg.det(vt.T @ u.T)
    R = vt.T @ D @ u.T
    scale = np.sum(s * np.diag(D)) / np.sum(X * X)
    return float(scale), R, b - scale * R @ a


def axes(p):
    val, V = np.linalg.eigh(np.cov((p - p.mean(0)).T))
    V = V[:, np.argsort(val)[::-1]]
    if np.linalg.det(V) < 0:
        V[:, -1] *= -1
    return V


def fixed_frame(src, gt):
    x = sample(src, 2500, 41)
    y = sample(gt, 2500, 42)
    tree = cKDTree(y)
    ex = axes(x)
    ey = axes(y)
    cx = x.mean(0)
    cy = y.mean(0)
    base = np.sqrt(((y - cy) ** 2).sum() / ((x - cx) ** 2).sum())
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            P = np.eye(3)[:, perm] @ np.diag(signs)
            if np.linalg.det(P) < 0:
                continue
            R = ey @ P @ ex.T
            scale = base
            t = cy - scale * R @ cx
            for _ in range(24):
                z = scale * x @ R.T + t
                d, idx = tree.query(z, workers=1)
                keep = d <= np.quantile(d, 0.85)
                newscale, newR, newt = umeyama(x[keep], y[idx[keep]])
                if not 0.2 * base < newscale < 5 * base:
                    break
                scale, R, t = newscale, newR, newt
            z = scale * x @ R.T + t
            err = (
                tree.query(z, workers=1)[0].mean() + cKDTree(z).query(y, workers=1)[0].mean()
            ) / 2
            if best is None or err < best[0]:
                best = (err, scale, R, t)
    err, s, R, t = best
    return {
        "fitness_symmetric_mean_mm": float(err),
        "scale": float(s),
        "R": R.tolist(),
        "t_mm": t.tolist(),
        "note": "evaluation-only source CAD to true CAD similarity; no target image or target GT pose used in registration",
    }
