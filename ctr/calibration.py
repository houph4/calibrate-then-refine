"""Eight scale proposals, independent pose recovery, and joint refinement.
All arrays inside registration are in meters. Public poses use t_mm.
"""

import json
from pathlib import Path
import numpy as np
from .icp import sample_surface, depth_cloud
from .scalar import solve
from .axis import solve_anisotropic
from .coarse import fit_coarse_to_fine, fit_regularized_axis
from .projective import fit_projective_pairs
from .diameter import exact_mesh_diameter
from .refinement import fit_rendered_depth

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/calibration.json").read_text())
CAD_METHODS = ("wapr", "wapr_rigid", "wapr24", "scalar", "scalar_rigid", "xyz", "ours")
MESH_METHODS = ("wapr", "no_joint", "ours")


def axes(row):
    a = np.broadcast_to(
        np.asarray(
            row.get("cad_axis_scale_correction", row.get("cad_scale_correction", 1.0)), float
        ),
        (3,),
    ).copy()
    if not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError("Invalid candidate scale")
    return a


def matrix(row):
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = row["R"]
    transform[:3, 3] = np.reshape(row["t_mm"], 3) / 1000.0
    return transform


def local_proposals(X, N, Y, R, t, d):
    g = CONFIG["geometry"]
    e = CONFIG["geometry_extra"]
    scalar = solve(X, N, Y, R, t, d, "point", False, g, e)
    axis = solve_anisotropic(X, N, Y, R, t, d, g, e, iterations=g["iterations"], fixed_pose=False)
    return scalar, axis


def hypotheses(mesh, ob, native, renderer, prepared, diameter):
    """Geometry proposes dimensions. Its fitted poses are only used to rank coarse fits."""
    g = CONFIG["geometry"]
    e = CONFIG["geometry_extra"]
    X, N = sample_surface(mesh, g["model_surface_points"], g["sample_seed"])
    Y = depth_cloud(ob, g["observed_points"])
    R = np.array(native["R"], float)
    t = np.asarray(native["t_mm"], float).reshape(3) / 1000.0
    local_s, local_a = local_proposals(X, N, Y, R, t, diameter)
    proposals = {"input": native, "scalar": local_s, "xyz": local_a}
    K = ob["K"]
    h, w = ob["depth_m"].shape
    z = renderer.render(mesh, matrix(native), K, h, w)
    u, v, _ = renderer.projective_pairs(z, prepared, R, t, maximum=4096, minimum=128)
    for mode in ["scalar", "axis"]:
        proposals["projective_" + mode] = fit_projective_pairs(
            u, v, R, t, diameter, cfg={"minimum_correspondences": 128}, axis=mode == "axis"
        )
    coarse = fit_coarse_to_fine(X, N, Y, R, t, diameter, g, e)
    best = min(coarse, key=lambda r: visibility(mesh, r, ob, renderer, prepared, diameter))
    proposals["global"] = best
    for label, penalty in [("axis", 0.0001), ("regularized", 0.001)]:
        proposals["global_" + label] = fit_regularized_axis(
            X, N, Y, best, diameter, dict(g, anisotropy_prior=penalty), e
        )
    return {k: axes(v) for k, v in proposals.items()}


def visibility(mesh, row, ob, renderer, prepared, diameter):
    m = mesh.copy()
    m.metadata.pop("model_center", None)
    m.apply_scale(axes(row))
    z = renderer.render(m, matrix(row), ob["K"], *ob["depth_m"].shape)
    return float(renderer.score(z, prepared, diameter)["score"])


def predict(mesh, ob, visual, controls=False):
    """Input mesh in meters, original origin. No GT pose or true-size metadata."""
    from .scoring import RenderCalibration

    if not np.any(ob["mask"] & (ob["depth_m"] > 0)):
        return {"status": "empty_depth", "poses": {}}
    renderer = RenderCalibration(visual.estimator)
    prepared = renderer.prepare_ob(ob)
    diameter = exact_mesh_diameter(mesh)
    native = visual.estimate(mesh, ob, np.ones(3))
    poses = {"wapr": native}
    if controls:
        poses["wapr24"] = visual.estimate(mesh, ob, np.ones(3), deep=True)
    if native is None:
        return {"status": "no_initial_pose", "poses": poses}
    proposals = hypotheses(mesh, ob, native, renderer, prepared, diameter)
    pool = {
        name: (native if name == "input" else visual.estimate(mesh, ob, s))
        for name, s in proposals.items()
    }
    scores = {
        name: visibility(mesh, row, ob, renderer, prepared, diameter)
        for name, row in pool.items()
        if row is not None
    }
    scores = {k: v for k, v in scores.items() if np.isfinite(v)}
    poses.update(scalar=pool["scalar"], xyz=pool["xyz"])

    def refine(row, rigid=False):
        if row is None:
            return None
        result = fit_rendered_depth(
            np.asarray(mesh.vertices),
            np.asarray(mesh.faces),
            ob["depth_m"],
            ob["mask"],
            ob["K"],
            np.asarray(row["R"]),
            np.asarray(row["t_mm"]).reshape(3) / 1000.0,
            diameter,
            mode="axis",
            initial_scales=axes(row),
            config=dict(iterations=60, coverage_weight=2.0, fix_scale=rigid),
            prepared_observation=prepared,
        )
        return {k: result[k] for k in ["R", "t_mm", "cad_axis_scale_correction", "status"]}

    if scores:
        selected = min(scores, key=scores.get)
        poses["no_joint"] = pool[selected]
        poses["ours"] = refine(pool[selected])
    if controls:
        poses["wapr_rigid"] = refine(native, True)
        poses["scalar_rigid"] = refine(pool["scalar"], True)
    return dict(
        status="ok" if scores else "no_candidate",
        poses=poses,
        candidates=pool,
        scores=scores,
        selected=min(scores, key=scores.get) if scores else None,
    )
