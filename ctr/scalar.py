"""Robust isotropic point registration."""

import numpy as np
from scipy.spatial import cKDTree
from .icp import select_correspondences, state_components, apply_step


def radial_huber(residual, threshold):
    length = np.linalg.norm(residual.reshape(-1, 3), axis=1)
    return float(
        np.mean(
            np.where(length <= threshold, 0.5 * length**2, threshold * (length - 0.5 * threshold))
        )
    )


def solve(X, N, Y, R0, t0, d, mode, fixed, config, extra, scale_prior=0.0):
    if mode != "point":
        raise ValueError("The calibration solver uses point residuals")
    R = np.asarray(R0).copy()
    t = np.asarray(t0).copy()
    s = 1.0
    center = X.mean(0)
    tree = cKDTree(X)
    active = np.array([3, 4, 5, 6] if fixed else range(7))
    trace = []
    status = "MAX_ITERATIONS"
    threshold = extra["huber_m"] / d
    for iteration in range(config["iterations"]):
        pairs = select_correspondences(tree, X, N, Y, R, t, s, d, config)
        if pairs is None:
            status = "INSUFFICIENT_GEOMETRIC_SUPPORT"
            break
        x, n, y, stats = pairs
        residual, J = state_components(x, n, y, center, R, t, s, d, "point")
        length = np.linalg.norm(residual.reshape(-1, 3), axis=1)
        weight = np.repeat(np.minimum(1.0, threshold / np.maximum(length, 1e-15)), 3)
        A = J[:, active]
        count = len(x)
        H = (A.T * weight) @ A / count + extra["dimensionless_damping"] * np.eye(len(active))
        g = A.T @ (weight * residual) / count
        if scale_prior:
            at = int(np.flatnonzero(active == 6)[0])
            H[at, at] += scale_prior
            g[at] += scale_prior * np.log(s)
        delta = np.zeros(7)
        delta[active] = -np.linalg.solve(H, g)
        rot = np.linalg.norm(delta[:3])
        limit = np.deg2rad(config["max_rotation_step_deg"])
        if rot > limit:
            delta[:3] *= limit / rot
        trans = np.linalg.norm(delta[3:6])
        limit = config["max_translation_step_diameter"]
        if trans > limit:
            delta[3:6] *= limit / trans
        delta[6] = np.clip(
            delta[6],
            -np.log(config["max_scale_step_ratio"]),
            np.log(config["max_scale_step_ratio"]),
        )
        before = radial_huber(residual, threshold) + 0.5 * scale_prior * np.log(s) ** 2
        accepted = False
        for fraction in config["line_search_fractions"]:
            Rp, tp, sp = apply_step(R, t, s, center, delta, d, fraction, [0.5, 2.0])
            rr, _ = state_components(x, n, y, center, Rp, tp, sp, d, "point")
            after = radial_huber(rr, threshold) + 0.5 * scale_prior * np.log(sp) ** 2
            if after < before - 1e-15:
                accepted = True
                break
        row = dict(
            iteration=iteration, cost_before=before, accepted=accepted, scale_before=s, **stats
        )
        if accepted:
            row.update(cost_after=after, scale_after=sp)
            R, t, s = Rp, tp, sp
        trace.append(row)
        if not accepted:
            status = "NO_DECREASING_STEP"
            break
        if np.linalg.norm(fraction * delta) < config["stop_step_norm"]:
            status = "CONVERGED"
            break
    if fixed:
        assert np.array_equal(R, np.asarray(R0))
    return dict(
        R=R.tolist(),
        t_mm=(1000 * t).tolist(),
        cad_scale_correction=s,
        status=status,
        trace=trace,
        accepted_steps=sum(r["accepted"] for r in trace),
    )
