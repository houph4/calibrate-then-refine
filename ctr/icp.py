"""Classical trimmed SE(3)/Sim(3) ICP controls, in metric camera coordinates."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def sample_surface(mesh, count, seed):
    rng = np.random.default_rng(seed)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    triangles = vertices[faces]
    area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    ids = rng.choice(len(faces), count, p=area / area.sum())
    u = np.sqrt(rng.random(count))
    v = rng.random(count)
    bary = np.stack([1 - u, u * (1 - v), u * v], axis=1)
    points = (triangles[ids] * bary[:, :, None]).sum(1)
    normals = (np.asarray(mesh.vertex_normals)[faces[ids]] * bary[:, :, None]).sum(1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    return points, normals


def depth_cloud(observation, maximum):
    depth, mask, K = (observation[k] for k in ("depth_m", "mask", "K"))
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(x) > maximum:
        chosen = np.linspace(0, len(x) - 1, maximum).astype(int)
        x, y = x[chosen], y[chosen]
    z = depth[y, x].astype(float)
    return np.stack([(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z], axis=1)


def state_components(X, N, Y, center, R, t, s, diameter, mode):
    """Residual and exact local Jacobian for rotation about camera-space CAD center.

    Parameters: camera rotation (rad), center translation / nominal diameter,
    and log(scale). Model normals rotate with the model in point-to-plane mode.
    """
    v = s * (X - center) @ R.T
    C = t + s * R @ center
    q = C + v
    if mode == "plane":
        n = N @ R.T
        residual = np.sum(n * (q - Y), axis=1) / diameter
        rotation = np.cross(Y - C, n) / diameter
        scale = np.sum(n * v, axis=1) / diameter
        J = np.column_stack([rotation, n, scale])
    else:
        residual = ((q - Y) / diameter).ravel()
        # -[v]_x: derivative of Exp(delta_rotation) v.
        A = np.zeros((len(X), 3, 3))
        A[:, 0, 1], A[:, 0, 2] = v[:, 2], -v[:, 1]
        A[:, 1, 0], A[:, 1, 2] = -v[:, 2], v[:, 0]
        A[:, 2, 0], A[:, 2, 1] = v[:, 1], -v[:, 0]
        J = np.concatenate(
            [A / diameter, np.tile(np.eye(3), (len(X), 1, 1)), v[:, :, None] / diameter], axis=2
        ).reshape(-1, 7)
    return residual, J


def apply_step(R, t, s, center, delta, diameter, fraction, bounds):
    R_new = Rotation.from_rotvec(fraction * delta[:3]).as_matrix() @ R
    s_new = float(np.clip(s * np.exp(fraction * delta[6]), *bounds))
    C = t + s * R @ center
    C_new = C + fraction * diameter * delta[3:6]
    t_new = C_new - s_new * R_new @ center
    return R_new, t_new, s_new


def select_correspondences(tree, model, normals, observed, R, t, s, diameter, config):
    local = (observed - t) @ R / s
    distances, indices = tree.query(local, k=1, workers=1)
    distances = distances * s
    X, N = model[indices], normals[indices]
    q = s * X @ R.T + t
    facing = (
        np.sum((N @ R.T) * q, axis=1) < 0
        if config["front_facing_only"]
        else np.ones(len(q), dtype=bool)
    )
    valid = (
        np.isfinite(distances)
        & facing
        & (
            distances
            <= max(config["distance_gate_diameter"] * diameter, config["minimum_distance_gate_m"])
        )
    )
    eligible = np.flatnonzero(valid)
    if len(eligible) < config["minimum_correspondences"]:
        return None
    keep = max(
        config["minimum_correspondences"], int(np.ceil(config["trim_fraction"] * len(eligible)))
    )
    chosen = eligible[np.argsort(distances[eligible], kind="stable")[:keep]]
    return (
        X[chosen],
        N[chosen],
        observed[chosen],
        dict(
            eligible=len(eligible),
            retained=len(chosen),
            observed_points=len(observed),
            mean_point_distance_m=float(distances[chosen].mean()),
        ),
    )


def profile_scale_information(J):
    pose_J, scale_J = J[:, :6], J[:, 6]
    unexplained = scale_J - pose_J @ np.linalg.lstsq(pose_J, scale_J, rcond=1e-6)[0]
    return float(np.mean(unexplained**2))


def refine(model, normals, observed, initial_R, initial_t, diameter, method, config):
    R, t, s = (
        np.asarray(initial_R, float).copy(),
        np.asarray(initial_t, float).reshape(3).copy(),
        1.0,
    )
    center = np.mean(model, axis=0)
    tree = cKDTree(model)
    estimate_scale = method["estimate_scale"]
    bounds = method["scale_bounds"] if estimate_scale else [1.0, 1.0]
    trace = []
    status = "MAX_ITERATIONS"
    for iteration in range(config["iterations"]):
        pairs = select_correspondences(tree, model, normals, observed, R, t, s, diameter, config)
        if pairs is None:
            status = "INSUFFICIENT_GEOMETRIC_SUPPORT"
            break
        X, N, Y, stats = pairs
        residual, J = state_components(X, N, Y, center, R, t, s, diameter, method["distance"])
        active_J = J if estimate_scale else J[:, :6]
        singular = np.linalg.svd(active_J / np.sqrt(len(active_J)), compute_uv=False)
        delta = np.zeros(7)
        delta[: active_J.shape[1]] = np.linalg.lstsq(
            active_J, -residual, rcond=config["lstsq_rcond"]
        )[0]
        rot_length = np.linalg.norm(delta[:3])
        if rot_length > np.deg2rad(config["max_rotation_step_deg"]):
            delta[:3] *= np.deg2rad(config["max_rotation_step_deg"]) / rot_length
        trans_length = np.linalg.norm(delta[3:6])
        if trans_length > config["max_translation_step_diameter"]:
            delta[3:6] *= config["max_translation_step_diameter"] / trans_length
        delta[6] = np.clip(
            delta[6],
            -np.log(config["max_scale_step_ratio"]),
            np.log(config["max_scale_step_ratio"]),
        )
        before = float(np.mean(residual**2))
        accepted = False
        for fraction in config["line_search_fractions"]:
            candidate_R, candidate_t, candidate_s = apply_step(
                R, t, s, center, delta, diameter, fraction, bounds
            )
            after_r, _ = state_components(
                X, N, Y, center, candidate_R, candidate_t, candidate_s, diameter, method["distance"]
            )
            after = float(np.mean(after_r**2))
            if after < before - 1e-15:
                accepted = True
                break
        row = dict(
            iteration=iteration,
            scale_before=s,
            cost_before=before,
            accepted=accepted,
            singular_values=singular.tolist(),
            conditional_scale_information=profile_scale_information(J),
            **stats,
        )
        if accepted:
            row.update(scale_after=candidate_s, cost_after=after, line_search_fraction=fraction)
            R, t, s = candidate_R, candidate_t, candidate_s
        trace.append(row)
        if not accepted:
            status = "NO_DECREASING_STEP"
            break
        if np.linalg.norm(fraction * delta) < config["stop_step_norm"]:
            status = "CONVERGED"
            break
    pairs = select_correspondences(tree, model, normals, observed, R, t, s, diameter, config)
    final = None
    if pairs is not None:
        X, N, Y, stats = pairs
        residual, J = state_components(X, N, Y, center, R, t, s, diameter, method["distance"])
        final = dict(
            mean_squared_normalized_residual=float(np.mean(residual**2)),
            conditional_scale_information=profile_scale_information(J),
            **stats,
        )
    return dict(
        R=R.tolist(),
        t_mm=(t * 1000.0).tolist(),
        cad_scale_correction=s,
        status=status,
        accepted_steps=sum(row["accepted"] for row in trace),
        final_geometry=final,
        trace=trace,
    )
