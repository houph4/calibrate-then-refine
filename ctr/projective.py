"""Robust fixed-projective-pair calibration, using NumPy on the CPU.

All coordinates are metres. The original supplied CAD coordinates are X and
Y are observed camera coordinates at the SAME raster pixels. The fitted map is
    Y = (X * cad_axis_scale_correction) @ R.T + t.
The scales act about the original CAD origin, with no mesh recentering.

This module does not render, find nearest neighbours, use CAD-deformation labels,
or read ground truth. Correspondences must be refreshed by the caller after
rerendering if doing more than one projective update. Accurate optimization is
not evidence that arbitrary same-pixel pairs are true surface correspondences.
"""

import numpy as np


DEFAULT_CONFIGURATION = dict(
    minimum_correspondences=500,
    scale_bounds=[0.5, 2.0],
    trim_fraction=0.8,
    huber_m=0.002,
    huber_diameter=0.01,
    robust_iterations=10,
    axis_inner_iterations=100,
    minimum_second_span_ratio=0.005,
    minimum_third_span_ratio=0.001,
    minimum_axis_jacobian_ratio=1e-4,
    stop_scale_change=1e-7,
)


def transform_points(X, R, t, scales):
    return (np.asarray(X) * np.asarray(scales)) @ np.asarray(R).T + t


def _centred(X, Y, w):
    w = w / np.sum(w)
    mx, my = w @ X, w @ Y
    return X - mx, Y - my, mx, my, w


def _proper_rotation(cross):
    U, _, Vt = np.linalg.svd(cross, full_matrices=False)
    sign = np.ones(3)
    sign[-1] = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0 else -1.0
    return (Vt.T * sign) @ U.T


def _weighted_sim3(X, Y, w, bounds):
    x, y, mx, my, w = _centred(X, Y, w)
    R = _proper_rotation((x.T * w) @ y)
    denominator = np.sum(w * np.sum(x * x, axis=1))
    s = np.sum(w * np.sum((x @ R.T) * y, axis=1)) / max(denominator, 1e-30)
    scales = np.full(3, np.clip(s, *bounds))
    t = my - (mx * scales) @ R.T
    return R, t, scales


def _weighted_axis(X, Y, w, R, scales, bounds, inner_iterations, tolerance):
    x, y, mx, my, w = _centred(X, Y, w)
    denominator = np.maximum(np.sum(w[:, None] * x * x, axis=0), 1e-30)
    # Each step exactly minimizes its rotation or diagonal-scale subproblem.
    # Translation is eliminated by weighted centering but remains defined at
    # the ORIGINAL object origin when reconstructed below.
    for _ in range(inner_iterations):
        previous = scales.copy()
        R = _proper_rotation(((x * scales).T * w) @ y)
        scales = np.clip(np.sum(w[:, None] * x * (y @ R), axis=0) / denominator, *bounds)
        if np.max(np.abs(np.log(scales / previous))) < tolerance:
            break
    R = _proper_rotation(((x * scales).T * w) @ y)
    t = my - (mx * scales) @ R.T
    return R, t, scales


def _spans(X, w):
    mean = (w / w.sum()) @ X
    values = np.linalg.svd((X - mean) * np.sqrt(w[:, None] / w.sum()), compute_uv=False)
    return values, values / max(values[0], 1e-30)


def _axis_condition(X, R, scales, diameter, w):
    """Condition of centered rotation/axis-scale columns, without translations.

    Column normalization makes this diagnostic independent of units and gross
    object-axis extent. The unnormalized spatial span is checked separately.
    """
    mx = (w / w.sum()) @ X
    x = X - mx
    v = (x * scales) @ R.T
    rot = np.zeros((len(X), 3, 3))
    rot[:, 0, 1], rot[:, 0, 2] = v[:, 2], -v[:, 1]
    rot[:, 1, 0], rot[:, 1, 2] = -v[:, 2], v[:, 0]
    rot[:, 2, 0], rot[:, 2, 1] = v[:, 1], -v[:, 0]
    scale = R[None, :, :] * (x * scales)[:, None, :]
    J = np.concatenate([rot, scale], axis=2).reshape(-1, 6) / diameter
    J *= np.repeat(np.sqrt(w / w.sum()), 3)[:, None]
    column_norm = np.linalg.norm(J, axis=0)
    J /= np.maximum(column_norm, 1e-30)
    singular = np.linalg.svd(J, compute_uv=False)
    ratio = singular[-1] / max(singular[0], 1e-30)
    return float(ratio), singular.tolist()


def fit_projective_pairs(X_object, Y_camera, R0, t0, diameter, cfg=None, axis=False):
    """Fit Sim(3), or positive object-axis scales, to fixed raster pairs.

    Use only eroded visible-mask intersection with valid rendered/observed depth
    when preparing pairs. DO NOT impose the old initial 3-D distance gate: this
    fit is intended to escape scale/tz mismatch. Filtering silhouette, invalid
    depths and occluders belongs in the caller; residual IRLS handles remaining
    contamination. Default parameters define just two candidates, axis=False
    and axis=True. No parameter depends on a supplied deformation factor.

    A scalar estimate is the global weighted Umeyama solution, followed by
    radial Huber IRLS and trimming. Axis calibration alternates closed-form
    proper-rotation and bounded positive diagonal updates. It falls back to the
    scalar fit when 3-D support or the final parameter Jacobian is insufficient.
    R0,t0 provide the fallback for unusable pairs, not optimization constraints.
    A successful fit only certifies numerical/geometry checks, not pixel matches.
    """
    config = dict(DEFAULT_CONFIGURATION)
    if cfg:
        unknown = set(cfg) - set(config)
        if unknown:
            raise ValueError("Unknown configuration keys: " + str(sorted(unknown)))
        config.update(cfg)
    bounds = np.asarray(config["scale_bounds"], dtype=float)
    if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or not 0 < bounds[0] <= bounds[1]:
        raise ValueError("scale_bounds must be two finite ordered positive values")
    if not 0 < config["trim_fraction"] <= 1:
        raise ValueError("trim_fraction must be in (0,1]")
    if (
        int(config["minimum_correspondences"]) != config["minimum_correspondences"]
        or config["minimum_correspondences"] < 3
    ):
        raise ValueError("minimum_correspondences must be an integer >=3")
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("diameter must be finite and positive")
    for name in ["robust_iterations", "axis_inner_iterations"]:
        if int(config[name]) != config[name] or config[name] < 1:
            raise ValueError(name + " must be a positive integer")
    for name in [
        "huber_m",
        "huber_diameter",
        "minimum_second_span_ratio",
        "minimum_third_span_ratio",
        "minimum_axis_jacobian_ratio",
        "stop_scale_change",
    ]:
        if not np.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(name + " must be finite and positive")
    X, Y = np.asarray(X_object, float), np.asarray(Y_camera, float)
    R0, t0 = np.asarray(R0, float), np.asarray(t0, float).reshape(3)
    if X.ndim != 2 or X.shape[1:] != (3,) or Y.shape != X.shape:
        raise ValueError("X_object and Y_camera must be matching Nx3 arrays")
    if (
        R0.shape != (3, 3)
        or not np.all(np.isfinite(R0))
        or not np.allclose(R0.T @ R0, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(R0), 1, atol=1e-5)
    ):
        raise ValueError("R0 must be a proper rotation")
    if not np.all(np.isfinite(t0)):
        raise ValueError("t0 must be finite")
    valid = np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(Y), axis=1) & (Y[:, 2] > 0)
    X, Y = X[valid], Y[valid]
    count = len(X)
    result = dict(
        R=R0.tolist(),
        t=t0.tolist(),
        t_mm=(t0 * 1000).tolist(),
        cad_axis_scale_correction=[1.0, 1.0, 1.0],
        cad_scale_corrected=False,
        success=False,
        status="INSUFFICIENT_PAIRS",
        requested_axis=bool(axis),
        parameterization="object_frame_diagonal_original_origin",
        scale_bounds=bounds.tolist(),
        finite_pairs=count,
        input_pairs=int(len(valid)),
        trace=[],
    )
    if count < config["minimum_correspondences"]:
        return result
    spans, ratios = _spans(X, np.ones(count))
    result.update(model_spans_m=spans.tolist(), model_span_ratios=ratios.tolist())
    if spans[0] < diameter * 1e-6 or ratios[1] < config["minimum_second_span_ratio"]:
        result["status"] = "INSUFFICIENT_2D_SPAN"
        return result
    axis_supported = bool(axis and ratios[2] >= config["minimum_third_span_ratio"])
    threshold = max(float(config["huber_m"]), float(config["huber_diameter"]) * diameter)
    keep = max(
        int(config["minimum_correspondences"]), int(np.ceil(config["trim_fraction"] * count))
    )
    weights = np.ones(count)
    R, t, scales = _weighted_sim3(X, Y, weights, bounds)
    trace = []
    for iteration in range(int(config["robust_iterations"])):
        previous = scales.copy()
        if axis_supported:
            R, t, scales = _weighted_axis(
                X,
                Y,
                weights,
                R,
                scales,
                bounds,
                int(config["axis_inner_iterations"]),
                config["stop_scale_change"],
            )
        else:
            R, t, scales = _weighted_sim3(X, Y, weights, bounds)
        residual = np.linalg.norm(transform_points(X, R, t, scales) - Y, axis=1)
        selected = np.argsort(residual, kind="stable")[:keep]
        next_weights = np.zeros(count)
        next_weights[selected] = np.minimum(1.0, threshold / np.maximum(residual[selected], 1e-30))
        trace.append(
            dict(
                iteration=iteration,
                scales=scales.tolist(),
                retained=int(keep),
                median_residual_m=float(np.median(residual)),
                retained_rmse_m=float(np.sqrt(np.mean(residual[selected] ** 2))),
            )
        )
        stable_weights = np.max(np.abs(weights - next_weights)) < 1e-6
        weights = next_weights
        if (
            stable_weights
            and np.max(np.abs(np.log(scales / previous))) < config["stop_scale_change"]
        ):
            break
    # Refit the LAST selected weights so estimates and returned diagnostics refer
    # to the same support. The scalar fallback is itself robustly refitted.
    if axis_supported:
        R, t, scales = _weighted_axis(
            X,
            Y,
            weights,
            R,
            scales,
            bounds,
            int(config["axis_inner_iterations"]),
            config["stop_scale_change"],
        )
        final_spans, final_ratios = _spans(X, weights)
        condition, singular = _axis_condition(X, R, scales, diameter, weights)
        result.update(
            axis_jacobian_ratio=condition,
            axis_jacobian_singular_values=singular,
            retained_span_ratios=final_ratios.tolist(),
        )
        if (
            final_ratios[2] < config["minimum_third_span_ratio"]
            or condition < config["minimum_axis_jacobian_ratio"]
        ):
            fallback = fit_projective_pairs(X, Y, R0, t0, diameter, config, axis=False)
            fallback.update(
                requested_axis=True,
                axis_fallback="INSUFFICIENT_AXIS_OBSERVABILITY",
                axis_jacobian_ratio=condition,
                axis_jacobian_singular_values=singular,
            )
            return fallback
    else:
        R, t, scales = _weighted_sim3(X, Y, weights, bounds)
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t)) and np.all(np.isfinite(scales))):
        result["status"] = "NONFINITE_FIT"
        return result
    residual = np.linalg.norm(transform_points(X, R, t, scales) - Y, axis=1)
    retained = weights > 0
    if np.median(transform_points(X, R, t, scales)[:, 2]) <= 0:
        result["status"] = "NONPOSITIVE_FITTED_DEPTH"
        return result
    final_spans, final_ratios = _spans(X, weights)
    if final_ratios[1] < config["minimum_second_span_ratio"]:
        result["status"] = "INSUFFICIENT_RETAINED_2D_SPAN"
        return result
    result.update(
        R=R.tolist(),
        t=t.tolist(),
        t_mm=(1000.0 * t).tolist(),
        cad_axis_scale_correction=scales.tolist(),
        cad_scale_correction_xyz=scales.tolist(),
        cad_scale_correction=float(np.prod(scales) ** (1.0 / 3.0)),
        cad_scale_corrected=True,
        success=True,
        status="OK",
        fitted_axis=axis_supported,
        huber_threshold_m=threshold,
        retained_pairs=int(retained.sum()),
        retained_rmse_m=float(np.sqrt(np.mean(residual[retained] ** 2))),
        median_residual_m=float(np.median(residual)),
        residual_quantiles_m=np.quantile(residual, [0.1, 0.5, 0.8, 0.95]).tolist(),
        retained_span_ratios=final_ratios.tolist(),
        trace=trace,
    )
    if axis and not axis_supported:
        result["axis_fallback"] = "INSUFFICIENT_INITIAL_3D_SPAN"
    return result
