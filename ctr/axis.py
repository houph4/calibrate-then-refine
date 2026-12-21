"""Ordinary diagonal-scale ICP control; all coordinates and distances are metres.

The transform is q = (X * axis_scales) @ R.T + t.  Its positive scales act in
the ORIGINAL supplied CAD axes, about the ORIGINAL CAD origin.  There is no
sample-centroid recentering, shear, access to deformation metadata, or GT input.
This is a stronger-capacity control/candidate extension of scalar ICP, not a
novel registration method.  It intentionally uses point-to-point geometry only.

Nearest-neighbour queries run in camera space, which preserves Euclidean
distance under unequal scales.  Normal transformation is inverse transpose.
Back-face rejection and trimming follow the scalar control's order: query all
model samples, reject a back-facing nearest sample, then trim eligible pairs.
This is not a renderer: it does not remove every self-occluded surface.

The optimizer uses left rotation increments, additive origin translations, and
three log-scale increments.  Translation increments are diameter normalized;
Jacobian columns are additionally RMS conditioned before damped least squares.
The reported damping therefore acts in that conditioned parameter basis.
Line search holds the current trimmed correspondences fixed, as in stage 6.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


DEFAULT_CONFIGURATION = dict(
    front_facing_only=True,
    distance_gate_diameter=0.2,
    minimum_distance_gate_m=0.002,
    minimum_correspondences=30,
    trim_fraction=0.7,
    max_rotation_step_deg=10.0,
    max_translation_step_diameter=0.1,
    max_scale_step_ratio=1.1,
    line_search_fractions=[1.0, 0.5, 0.25, 0.125, 0.0625],
    stop_step_norm=1e-6,
)


def transform_points(X, R, t, axis_scales):
    """Map ORIGINAL object-frame row points into the camera frame."""
    return (np.asarray(X) * np.asarray(axis_scales)) @ np.asarray(R).T + t


def transform_normals(N, R, axis_scales):
    """Correct row-normal transform for R @ diag(axis_scales)."""
    normals = (np.asarray(N) / np.asarray(axis_scales)) @ np.asarray(R).T
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)


def state_components(X, Y, R, t, axis_scales, diameter):
    """Residual/J for delta=(dw, dt/diameter, dlog(sx,sy,sz)).

    R_new=Exp(dw)@R, t_new=t+diameter*delta[3:6].  The rotation derivative
    contains R D X, not q, since t is an independently additive translation.
    No normals are needed for this point-to-point residual.
    """
    X = np.asarray(X, dtype=float)
    v = (X * np.asarray(axis_scales)) @ np.asarray(R).T
    residual = ((v + t - Y) / diameter).reshape(-1)
    rotation = np.zeros((len(X), 3, 3))
    rotation[:, 0, 1], rotation[:, 0, 2] = v[:, 2], -v[:, 1]
    rotation[:, 1, 0], rotation[:, 1, 2] = -v[:, 2], v[:, 0]
    rotation[:, 2, 0], rotation[:, 2, 1] = v[:, 1], -v[:, 0]
    scale = np.asarray(R)[None, :, :] * (X * axis_scales)[:, None, :]
    J = np.concatenate(
        [
            rotation / diameter,
            np.broadcast_to(np.eye(3), (len(X), 3, 3)),
            scale / diameter,
        ],
        axis=2,
    ).reshape(-1, 9)
    return residual, J


def apply_step(R, t, axis_scales, delta, diameter, fraction, bounds=(0.5, 2.0)):
    """Apply a step without changing the definition of the CAD origin."""
    new_R = Rotation.from_rotvec(fraction * delta[:3]).as_matrix() @ R
    new_t = t + fraction * diameter * delta[3:6]
    new_log_scales = np.clip(
        np.log(axis_scales) + fraction * delta[6:9],
        np.log(bounds[0]),
        np.log(bounds[1]),
    )
    return new_R, new_t, np.exp(new_log_scales)


def radial_huber(residual, threshold):
    lengths = np.linalg.norm(residual.reshape(-1, 3), axis=1)
    return float(
        np.mean(
            np.where(
                lengths <= threshold,
                0.5 * lengths**2,
                threshold * (lengths - 0.5 * threshold),
            )
        )
    )


def select_correspondences(X, N, Y, R, t, axis_scales, diameter, config):
    """Observed -> transformed CAD nearest neighbours, with scalar-control gates."""
    transformed = transform_points(X, R, t, axis_scales)
    tree = cKDTree(transformed)
    distances, indices = tree.query(Y, k=1, workers=1)
    q = transformed[indices]
    if config["front_facing_only"]:
        camera_normals = transform_normals(N[indices], R, axis_scales)
        facing = np.einsum("ij,ij->i", camera_normals, q) < 0.0
    else:
        facing = np.ones(len(Y), dtype=bool)
    gate = max(config["distance_gate_diameter"] * diameter, config["minimum_distance_gate_m"])
    eligible = np.flatnonzero(np.isfinite(distances) & facing & (distances <= gate))
    if len(eligible) < config["minimum_correspondences"]:
        return None
    keep = max(
        config["minimum_correspondences"], int(np.ceil(config["trim_fraction"] * len(eligible)))
    )
    chosen = eligible[np.argsort(distances[eligible], kind="stable")[:keep]]
    stats = dict(
        eligible=int(len(eligible)),
        retained=int(len(chosen)),
        observed_points=int(len(Y)),
        distance_gate_m=float(gate),
        mean_point_distance_m=float(np.mean(distances[chosen])),
    )
    return X[indices[chosen]], Y[chosen], stats


def _settings(configuration, extra, iterations):
    config = dict(DEFAULT_CONFIGURATION)
    config.update(configuration or {})
    extra = dict(extra or {})
    bounds = np.asarray(extra.get("axis_scale_bounds", [0.5, 2.0]), dtype=float)
    initial = np.asarray(extra.get("initial_axis_scales", [1.0, 1.0, 1.0]), dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or not 0 < bounds[0] <= bounds[1]:
        raise ValueError("axis_scale_bounds must be two ordered positive finite values")
    if (
        initial.shape != (3,)
        or not np.all(np.isfinite(initial))
        or np.any(initial < bounds[0])
        or np.any(initial > bounds[1])
    ):
        raise ValueError("initial_axis_scales must be three positive values within bounds")
    if int(iterations) != iterations or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if not 0 < config["trim_fraction"] <= 1 or config["minimum_correspondences"] < 1:
        raise ValueError("invalid trim fraction or correspondence count")
    if config["max_scale_step_ratio"] <= 1:
        raise ValueError("max_scale_step_ratio must exceed one")
    fractions = np.asarray(config["line_search_fractions"], dtype=float)
    if fractions.ndim != 1 or len(fractions) == 0 or not np.all((fractions > 0) & (fractions <= 1)):
        raise ValueError("line search fractions must lie in (0, 1]")
    huber = float(extra.get("huber_m", 0.002))
    damping = float(extra.get("dimensionless_damping", 1e-3))
    if not np.isfinite(huber) or huber <= 0 or not np.isfinite(damping) or damping < 0:
        raise ValueError("Huber threshold must be positive and damping nonnegative")
    return config, bounds, initial.copy(), huber, damping


def solve_anisotropic(
    X, N, Y, R0, t0, diameter, configuration, extra, iterations=20, fixed_pose=False
):
    """Fit a supplied inexact CAD to partial depth, without new dependencies.

    X,N: corresponding sampled original CAD coordinates and object-frame normals.
    Y: observed camera-frame points.  X,Y,t0,diameter use metres.  Scales start at
    one unless extra['initial_axis_scales'] is explicitly supplied.  The normal
    experimental control uses bounds [.5,2], Huber .002m, damping .001, 20 steps.
    Existing scalar configuration keys are accepted.  fixed_pose=True freezes
    BOTH R and t; it is not merely a fixed-rotation control.

    Returned values are JSON serializable.  The scale vector is essential for
    evaluation: a geometric-mean scalar cannot represent the fitted transform.
    Local ICP, partial views, symmetry, and near-planar support can leave scales
    or pose poorly constrained; convergence is not a guarantee of identification.
    """
    config, bounds, scales, huber, damping = _settings(configuration, extra, iterations)
    X, N, Y = (np.asarray(v, dtype=float) for v in (X, N, Y))
    R = np.asarray(R0, dtype=float).copy()
    t = np.asarray(t0, dtype=float).reshape(3).copy()
    if X.ndim != 2 or X.shape[1:] != (3,) or N.shape != X.shape or len(X) == 0:
        raise ValueError("X and N must be nonempty matching Nx3 arrays")
    if Y.ndim != 2 or Y.shape[1:] != (3,):
        raise ValueError("Y must be Mx3")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(N)) or not np.all(np.isfinite(t)):
        raise ValueError("model, normals and pose must be finite")
    if (
        R.shape != (3, 3)
        or not np.all(np.isfinite(R))
        or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
    ):
        raise ValueError("R0 must be a proper 3x3 rotation")
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("diameter must be positive and finite")
    Y = Y[np.all(np.isfinite(Y), axis=1)]
    initial_R, initial_t = R.copy(), t.copy()
    active = np.arange(6, 9) if fixed_pose else np.arange(9)
    threshold = huber / diameter
    trace, status = [], "MAX_ITERATIONS"
    for iteration in range(int(iterations)):
        pairs = select_correspondences(X, N, Y, R, t, scales, diameter, config)
        if pairs is None:
            status = "INSUFFICIENT_GEOMETRIC_SUPPORT"
            break
        x, y, stats = pairs
        residual, J = state_components(x, y, R, t, scales, diameter)
        length = np.linalg.norm(residual.reshape(-1, 3), axis=1)
        weight = np.repeat(np.minimum(1.0, threshold / np.maximum(length, 1e-15)), 3)
        A = J[:, active]
        # Sum three residual components, then average over matched POINTS.  This
        # prevents different parameter units/axis extents dominating damping.
        column_rms = np.maximum(np.sqrt(np.sum(A * A, axis=0) / len(x)), 1e-6)
        conditioned = A / column_rms
        H = (conditioned.T * weight) @ conditioned / len(x) + damping * np.eye(len(active))
        g = conditioned.T @ (weight * residual) / len(x)
        delta = np.zeros(9)
        try:
            delta[active] = -np.linalg.solve(H, g) / column_rms
        except np.linalg.LinAlgError:
            status = "SINGULAR_NORMAL_EQUATIONS"
            break
        if not np.all(np.isfinite(delta)):
            status = "NONFINITE_STEP"
            break
        rot_norm = np.linalg.norm(delta[:3])
        rot_limit = np.deg2rad(config["max_rotation_step_deg"])
        if rot_norm > rot_limit:
            delta[:3] *= rot_limit / rot_norm
        trans_norm = np.linalg.norm(delta[3:6])
        if trans_norm > config["max_translation_step_diameter"]:
            delta[3:6] *= config["max_translation_step_diameter"] / trans_norm
        log_limit = np.log(config["max_scale_step_ratio"])
        delta[6:9] = np.clip(delta[6:9], -log_limit, log_limit)
        before = radial_huber(residual, threshold)
        accepted, after, fraction = False, before, 0.0
        for trial_fraction in config["line_search_fractions"]:
            Rp, tp, sp = apply_step(R, t, scales, delta, diameter, trial_fraction, bounds)
            rr, _ = state_components(x, y, Rp, tp, sp, diameter)
            trial_cost = radial_huber(rr, threshold)
            # Relative tolerance permits true near-zero synthetic fits; a fixed
            # 1e-15 normalized-cost floor prematurely stops their final steps.
            if trial_cost < before - max(1e-24, abs(before) * 1e-12):
                accepted, after, fraction = True, trial_cost, float(trial_fraction)
                break
        row = dict(
            iteration=iteration,
            cost_before=before,
            cost_after=after,
            accepted=accepted,
            line_search_fraction=fraction,
            axis_scales_before=scales.tolist(),
            column_rms=column_rms.tolist(),
            **stats,
        )
        if accepted:
            R, t, scales = Rp, tp, sp
            row["axis_scales_after"] = scales.tolist()
        trace.append(row)
        if not accepted:
            status = (
                "CONVERGED"
                if np.linalg.norm(delta[active]) < config["stop_step_norm"]
                else "NO_DECREASING_STEP"
            )
            break
        if np.linalg.norm(fraction * delta[active]) < config["stop_step_norm"]:
            status = "CONVERGED"
            break
    if fixed_pose:
        # apply_step with exactly zero pose increments preserves both arrays.
        assert np.array_equal(R, initial_R) and np.array_equal(t, initial_t)
    final_geometry = None
    pairs = select_correspondences(X, N, Y, R, t, scales, diameter, config)
    if pairs is not None:
        x, y, stats = pairs
        residual, _ = state_components(x, y, R, t, scales, diameter)
        final_geometry = dict(
            radial_huber_normalized=radial_huber(residual, threshold),
            root_mean_square_distance_m=float(
                diameter * np.sqrt(np.mean(np.sum(residual.reshape(-1, 3) ** 2, axis=1)))
            ),
            **stats,
        )
    return dict(
        R=R.tolist(),
        t=t.tolist(),
        t_mm=(1000.0 * t).tolist(),
        cad_axis_scale_correction=scales.tolist(),
        cad_scale_correction_xyz=scales.tolist(),
        geometric_mean_scale_diagnostic=float(np.prod(scales) ** (1.0 / 3.0)),
        scale_parameterization="object_frame_diagonal_original_origin",
        axis_scale_bounds=bounds.tolist(),
        fixed_pose=bool(fixed_pose),
        status=status,
        accepted_steps=int(sum(row["accepted"] for row in trace)),
        final_geometry=final_geometry,
        trace=trace,
    )
