"""CPU-only multistart CAD-size estimation from a frozen pose and partial depth.

No deformation labels, evaluation meshes or GT are accepted.  Returns candidates,
never a winner selected by its own trimmed ICP training loss.  Use an independent
visibility-aware rendered-depth/mask score in the GPU parent to select a candidate.
All coordinates and diameters are metres; diagonal scales use original CAD axes.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


DEFAULTS = dict(
    initial_scale_grid=[0.65, 0.8, 1.0, 1.25, 1.55],
    coarse_iterations=6,
    fine_iterations=14,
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
    scale_bounds=[0.5, 2.0],
    anisotropy_prior=0.001,
)


def _arrays(X, N, Y, R, t, diameter):
    X, N, Y, R, t = [np.asarray(v, dtype=float) for v in (X, N, Y, R, t)]
    t = t.reshape(3)
    if X.ndim != 2 or X.shape[1:] != (3,) or N.shape != X.shape or not len(X):
        raise ValueError("X/N must be matching nonempty Nx3 arrays")
    if Y.ndim != 2 or Y.shape[1:] != (3,) or not len(Y):
        raise ValueError("Y must be a nonempty Mx3 array")
    if not all(np.isfinite(v).all() for v in (X, N, Y, R, t)):
        raise ValueError("inputs must be finite")
    if (
        R.shape != (3, 3)
        or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(R), 1, atol=1e-6)
    ):
        raise ValueError("R must be a proper rotation")
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("diameter must be positive")
    return X, N, Y, R, t


def _visible_anchor(X, N, R, t, diameter):
    """Approximate visible sample centroid; only an initializer, not a renderer.

    A coarse angular z-buffer removes much self-occluded geometry after back-face
    rejection.  The coordinate median reduces uneven sample/partial-mask effects.
    No observed CAD extents are used to infer absolute scale.
    """
    v = X @ R.T
    q = v + t
    eligible = (q[:, 2] > 1e-6) & (np.einsum("ij,ij->i", N @ R.T, q) < 0)
    ids = np.flatnonzero(eligible)
    if len(ids) < 30:
        return np.median(v, axis=0), "ALL_SURFACE_MEDIAN"
    uv = q[ids, :2] / q[ids, 2:3]
    lo, hi = np.quantile(uv, [0.01, 0.99], axis=0)
    pitch = max(float(np.max(hi - lo)) / 48.0, 1e-5)
    cells = np.floor((uv - lo) / pitch).astype(np.int64)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    nearest = np.full(int(inverse.max()) + 1, np.inf)
    np.minimum.at(nearest, inverse, q[ids, 2])
    visible = ids[q[ids, 2] <= nearest[inverse] + 0.025 * diameter]
    return np.median(v[visible], axis=0), "FRONT_ANGULAR_ZBUFFER_MEDIAN"


def enumerate_initial_states(X, N, Y, R0, t0, diameter, configuration=None, extra=None):
    """Five scale starts; nonunit starts align visible and observed centroids.

    The unit start preserves the frozen native translation.  Other starts fix its
    potentially size-biased depth by anchoring transformed visible model support
    at the masked observed depth cloud.  Centroid bias under occlusion is possible;
    retaining the native start and independently ranking all fits is essential.
    """
    X, N, Y, R, t = _arrays(X, N, Y, R0, t0, diameter)
    cfg = dict(DEFAULTS, **(configuration or {}))
    grid = np.asarray(cfg["initial_scale_grid"], dtype=float)
    lower, upper = cfg["scale_bounds"]
    if (
        grid.ndim != 1
        or not len(grid)
        or not np.isfinite(grid).all()
        or np.any((grid < lower) | (grid > upper))
    ):
        raise ValueError("initial_scale_grid must lie inside scale_bounds")
    visible_anchor, source = _visible_anchor(X, N, R, t, diameter)
    observed_anchor = np.median(Y, axis=0)
    rows = []
    for number, scale in enumerate(grid):
        native = bool(np.isclose(scale, 1.0, atol=1e-12, rtol=0))
        translation = t.copy() if native else observed_anchor - scale * visible_anchor
        rows.append(
            dict(
                candidate_id="scalar_start_%02d" % number,
                initial_scale=float(scale),
                R=R.tolist(),
                t=translation.tolist(),
                t_mm=(1000 * translation).tolist(),
                translation_initialization="NATIVE" if native else source,
                observation_anchor_m=observed_anchor.tolist(),
                model_visible_anchor_camera_m=visible_anchor.tolist(),
            )
        )
    return rows


def _huber(residual, threshold):
    r = np.linalg.norm(residual.reshape(-1, 3), axis=1)
    return float(np.mean(np.where(r <= threshold, 0.5 * r * r, threshold * (r - 0.5 * threshold))))


def _pairs(X, N, Y, tree, R, t, scales, diameter, cfg, isotropic):
    if isotropic:
        distances, indices = tree.query((Y - t) @ R / scales[0], workers=1)
        distances *= scales[0]
        q = (X[indices] * scales) @ R.T + t
    else:
        transformed = (X * scales) @ R.T + t
        distances, indices = cKDTree(transformed).query(Y, workers=1)
        q = transformed[indices]
    normals = (N[indices] / scales) @ R.T
    facing = (
        np.einsum("ij,ij->i", normals, q) < 0 if cfg["front_facing_only"] else np.ones(len(Y), bool)
    )
    gate = max(cfg["distance_gate_diameter"] * diameter, cfg["minimum_distance_gate_m"])
    eligible = np.flatnonzero(facing & np.isfinite(distances) & (distances <= gate))
    if len(eligible) < cfg["minimum_correspondences"]:
        return None
    count = max(cfg["minimum_correspondences"], int(np.ceil(cfg["trim_fraction"] * len(eligible))))
    keep = eligible[np.argsort(distances[eligible], kind="stable")[:count]]
    return (
        X[indices[keep]],
        Y[keep],
        dict(
            eligible=int(len(eligible)),
            retained=int(len(keep)),
            observed_points=int(len(Y)),
            distance_gate_m=float(gate),
        ),
    )


def _linearize(x, y, R, t, scales, diameter, isotropic):
    v = (x * scales) @ R.T
    residual = ((v + t - y) / diameter).reshape(-1)
    rotation = np.zeros((len(x), 3, 3))
    rotation[:, 0, 1], rotation[:, 0, 2] = v[:, 2], -v[:, 1]
    rotation[:, 1, 0], rotation[:, 1, 2] = -v[:, 2], v[:, 0]
    rotation[:, 2, 0], rotation[:, 2, 1] = v[:, 1], -v[:, 0]
    scale_J = v[:, :, None] if isotropic else R[None, :, :] * (x * scales)[:, None, :]
    J = np.concatenate(
        [rotation / diameter, np.broadcast_to(np.eye(3), (len(x), 3, 3)), scale_J / diameter],
        axis=2,
    ).reshape(-1, 7 if isotropic else 9)
    return residual, J


def fit_candidate(
    X, N, Y, R0, t0, diameter, initial_scale=1.0, configuration=None, extra=None, anisotropic=False
):
    """Coarse/fine robust ICP, optionally with isotropy regularization.

    The axis prior penalizes ONLY log-axis deviations from their mean.  Large
    uniform correction is therefore unpenalized.  Bounds constrain total scale,
    not an increment relative to a pre-scaled CAD.  This is conventional ICP.
    """
    X, N, Y, R, t = _arrays(X, N, Y, R0, t0, diameter)
    R, t = R.copy(), t.copy()
    cfg, extra = dict(DEFAULTS, **(configuration or {})), dict(extra or {})
    scales = np.broadcast_to(np.asarray(initial_scale, dtype=float), (3,)).copy()
    lower, upper = np.asarray(cfg["scale_bounds"], dtype=float)
    if np.any((scales < lower) | (scales > upper)) or not np.isfinite(scales).all():
        raise ValueError("initial scale lies outside bounds")
    isotropic = not anisotropic
    if isotropic and not np.allclose(scales, scales[0]):
        raise ValueError("scalar fit requires equal initial scales")
    tree = cKDTree(X)
    damping = float(extra.get("dimensionless_damping", 1e-3))
    prior = float(cfg["anisotropy_prior"]) if anisotropic else 0.0
    P = np.eye(3) - np.ones((3, 3)) / 3.0
    trace, status = [], "MAX_ITERATIONS"
    phases = [
        (
            int(cfg["coarse_iterations"]),
            dict(
                cfg,
                distance_gate_diameter=max(0.4, cfg["distance_gate_diameter"]),
                trim_fraction=0.85,
            ),
            max(float(extra.get("huber_m", 0.002)), 0.025 * diameter),
        ),
        (int(cfg["fine_iterations"]), cfg, float(extra.get("huber_m", 0.002))),
    ]
    for phase, (iterations, local_cfg, huber_m) in enumerate(phases):
        threshold = huber_m / diameter
        for iteration in range(iterations):
            pairs = _pairs(X, N, Y, tree, R, t, scales, diameter, local_cfg, isotropic)
            if pairs is None:
                status = "INSUFFICIENT_GEOMETRIC_SUPPORT"
                break
            x, y, stats = pairs
            residual, J = _linearize(x, y, R, t, scales, diameter, isotropic)
            lengths = np.linalg.norm(residual.reshape(-1, 3), axis=1)
            weights = np.repeat(np.minimum(1.0, threshold / np.maximum(lengths, 1e-15)), 3)
            rms = np.maximum(np.sqrt(np.sum(J * J, axis=0) / len(x)), 1e-6)
            A = J / rms
            H = (A.T * weights) @ A / len(x) + damping * np.eye(len(rms))
            g = A.T @ (weights * residual) / len(x)
            if prior:
                H[6:9, 6:9] += prior * P / rms[6:9, None] / rms[None, 6:9]
                g[6:9] += prior * (P @ np.log(scales)) / rms[6:9]
            delta = -np.linalg.solve(H, g) / rms
            if not np.isfinite(delta).all():
                raise FloatingPointError("nonfinite ICP step")
            rotation_length = np.linalg.norm(delta[:3])
            if rotation_length > np.deg2rad(cfg["max_rotation_step_deg"]):
                delta[:3] *= np.deg2rad(cfg["max_rotation_step_deg"]) / rotation_length
            translation_length = np.linalg.norm(delta[3:6])
            if translation_length > cfg["max_translation_step_diameter"]:
                delta[3:6] *= cfg["max_translation_step_diameter"] / translation_length
            delta[6:] = np.clip(
                delta[6:], -np.log(cfg["max_scale_step_ratio"]), np.log(cfg["max_scale_step_ratio"])
            )
            before = (
                _huber(residual, threshold) + 0.5 * prior * np.linalg.norm(P @ np.log(scales)) ** 2
            )
            accepted = False
            for fraction in cfg["line_search_fractions"]:
                Rp = Rotation.from_rotvec(fraction * delta[:3]).as_matrix() @ R
                tp = t + diameter * fraction * delta[3:6]
                sp = np.exp(
                    np.clip(np.log(scales) + fraction * delta[6:], np.log(lower), np.log(upper))
                )
                rr, _ = _linearize(x, y, Rp, tp, sp, diameter, isotropic)
                after = _huber(rr, threshold) + 0.5 * prior * np.linalg.norm(P @ np.log(sp)) ** 2
                if after < before - max(1e-24, abs(before) * 1e-12):
                    accepted = True
                    break
            trace.append(
                dict(
                    phase=phase,
                    iteration=iteration,
                    accepted=accepted,
                    cost_before=before,
                    cost_after=after,
                    axis_scales_before=scales.tolist(),
                    **stats,
                )
            )
            if not accepted:
                status = "NO_DECREASING_STEP"
                break
            R, t, scales = Rp, tp, sp
            trace[-1]["axis_scales_after"] = scales.tolist()
            if np.linalg.norm(fraction * delta) < cfg["stop_step_norm"]:
                status = "CONVERGED"
                break
    row = dict(
        R=R.tolist(),
        t=t.tolist(),
        t_mm=(1000 * t).tolist(),
        cad_axis_scale_correction=scales.tolist(),
        cad_scale_correction_xyz=scales.tolist(),
        scale_parameterization="object_frame_diagonal_original_origin",
        status=status,
        accepted_steps=sum(r["accepted"] for r in trace),
        trace=trace,
        anisotropy_prior=prior,
        selection_required="INDEPENDENT_VISIBILITY_AWARE_RENDER_SCORE",
    )
    if isotropic:
        row["cad_scale_correction"] = float(scales[0])
    else:
        # Profile pose AND uniform scale out before reporting shape information.
        # A low eigenvalue means partial geometry cannot independently constrain
        # that log-axis contrast.  It is a diagnostic, not acceptance evidence.
        pairs = _pairs(X, N, Y, tree, R, t, scales, diameter, cfg, False)
        if pairs is not None:
            x, y, _ = pairs
            _, J = _linearize(x, y, R, t, scales, diameter, False)
            contrasts = np.array(
                [
                    [1 / np.sqrt(2), 1 / np.sqrt(6)],
                    [-1 / np.sqrt(2), 1 / np.sqrt(6)],
                    [0, -2 / np.sqrt(6)],
                ]
            )
            nuisance = np.column_stack([J[:, :6], J[:, 6:].sum(axis=1)])
            shape = J[:, 6:] @ contrasts
            profiled = shape - nuisance @ np.linalg.lstsq(nuisance, shape, rcond=1e-6)[0]
            information = profiled.T @ profiled / len(x)
            row["conditional_anisotropy_information_eigenvalues"] = np.linalg.eigvalsh(
                information
            ).tolist()
    return row


def fit_coarse_to_fine(X, N, Y, R0, t0, diameter, configuration=None, extra=None):
    """Return all scalar fits; no in-sample nearest-neighbour selection."""
    candidates = []
    for start in enumerate_initial_states(X, N, Y, R0, t0, diameter, configuration, extra):
        fit = fit_candidate(
            X, N, Y, start["R"], start["t"], diameter, start["initial_scale"], configuration, extra
        )
        candidates.append(dict(fit, candidate_id=start["candidate_id"], initialization=start))
    return candidates


def fit_regularized_axis(X, N, Y, scalar_candidate, diameter, configuration=None, extra=None):
    """Escalate one rendered-score-selected scalar hypothesis to diagonal scale."""
    fit = fit_candidate(
        X,
        N,
        Y,
        scalar_candidate["R"],
        np.asarray(scalar_candidate["t_mm"]) / 1000.0,
        diameter,
        scalar_candidate["cad_scale_correction"],
        configuration,
        extra,
        anisotropic=True,
    )
    return dict(
        fit, candidate_id=scalar_candidate.get("candidate_id", "scalar") + "_regularized_axis"
    )
