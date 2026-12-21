"""Fixed-target BOP metrics, with a separate diagnostic for generated surfaces."""

from functools import lru_cache
import numpy as np
from PIL import Image
import trimesh
from bop_toolkit_lib import misc, pose_error
from .data import model, read, scene, mesh_mm, CONFIG
from .raster import CPURenderer

THRESHOLDS = np.arange(1, 11) * 0.05
PIXELS = np.arange(1, 11) * 5.0
KEYS = ("VSD", "MSSD", "MSPD", "AR")
SURFACE = "AR_VSD_actual_surface_pct"


@lru_cache(maxsize=8)
def geometry(root, ds, obj, generated):
    path = model(root, ds, obj)
    meta = path if generated else model(root, ds, obj, True)
    info = read(meta.with_name("models_info.json"))[str(obj)]
    points = trimesh.load(model(root, ds, obj, True), process=False, skip_materials=True)
    return (
        mesh_mm(path),
        np.asarray(points.vertices, float),
        float(info["diameter"]),
        misc.get_symmetry_transformations(info, 0.01),
    )


def box(vertices):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.array(vertices, dtype=float, copy=True))
    )
    return np.sort(cloud.get_minimal_oriented_bounding_box().extent)


@lru_cache(maxsize=12)
def dimensions(path, sc):
    return box(np.asarray(mesh_mm(path).vertices) * np.array(sc))


@lru_cache(maxsize=24)
def mapping(path, gtpath, key, refit):
    if not refit:
        return read(CONFIG / "generated_frames.json")[key]
    from .frames import fixed_frame

    return fixed_frame(mesh_mm(path), mesh_mm(gtpath))


def cad_pose(R, t, scale, frame):
    A = np.array(frame["R"])
    origin = -A.T @ np.asarray(frame["t_mm"]) / frame["scale"]
    return R @ A.T, t.reshape(3, 1) + (R @ (scale * origin)).reshape(3, 1)


class GPU:
    def __init__(self, mesh, w, h):
        from ctr.refinement import DepthRenderer19

        self.r = DepthRenderer19(
            np.asarray(mesh.vertices) * 0.001, np.asarray(mesh.faces), np.eye(3), h, w
        )

    def render_object(self, obj, R, t, fx, fy, cx, cy, scale=(1.0, 1.0, 1.0)):
        import torch

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device="cuda:0")

        with torch.no_grad():
            self.r.K = tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
            d, _, _ = self.r.render(
                tensor(R), tensor(np.asarray(t).reshape(3) * 0.001), tensor(scale)
            )
        return {"depth": d.cpu().numpy() * 1000.0}


@lru_cache(maxsize=4)
def renderer(path, width, height, backend):
    m = mesh_mm(path)
    if backend == "cuda":
        return GPU(m, width, height)
    return CPURenderer(m.vertices, m.faces, width, height)


class TwoDepths:
    """BOP VSD requests the predicted surface first, then the true surface."""

    def __init__(self, pred, gt):
        self.frames = iter([pred, gt])

    def render_object(self, *args):
        return next(self.frames)


def valid(row):
    try:
        R = np.asarray(row["R"], float).reshape(3, 3)
        t = np.asarray(row["t_mm"], float).reshape(3)
        s = np.asarray(row.get("cad_axis_scale_correction", [1, 1, 1]), float).reshape(3)
        return (
            np.isfinite(t).all()
            and t[2] > 0
            and np.isfinite(s).all()
            and np.all(s > 0)
            and np.linalg.norm(R.T @ R - np.eye(3)) < 1e-4
            and abs(np.linalg.det(R) - 1) < 1e-4
        )
    except (ValueError, TypeError, KeyError):
        return False


def score(root, c, source, path, poses, methods, backend, refit=False):
    ds, obj, img = c["dataset"], c["obj"], c["image"]
    folder = scene(root, c)
    generated = source != "cad"
    gtpath = model(root, ds, obj)
    _, pts, diam, syms = geometry(root, ds, obj, generated)
    cam = read(folder / "scene_camera.json")[str(img)]
    K = np.asarray(cam["cam_K"], float).reshape(3, 3)
    depth = (
        np.asarray(Image.open(folder / "depth" / f"{img:06d}.png"), dtype=float)
        * cam["depth_scale"]
    )
    h, w = depth.shape
    ann = read(folder / "scene_gt.json")[str(img)][c["index"]]
    if int(ann["obj_id"]) != obj:
        raise ValueError("Target / GT mismatch")
    rg = np.asarray(ann["cam_R_m2c"]).reshape(3, 3)
    tg = np.asarray(ann["cam_t_m2c"]).reshape(3, 1)
    rend = renderer(gtpath, w, h, backend)
    proj = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    truth = rend.render_object(obj, rg, tg, *proj)

    def vsd(R, t, pred):
        e = pose_error.vsd(
            R,
            t,
            rg,
            tg,
            depth,
            K,
            15.0,
            THRESHOLDS.tolist(),
            True,
            diam,
            TwoDepths(pred, truth),
            obj,
        )
        return float(np.mean(np.asarray(e)[:, None] < THRESHOLDS[None, :]))

    results = {}
    for method in methods:
        row = poses.get(method)
        if not valid(row):
            results[method] = {**dict.fromkeys(KEYS, 0.0), "valid": False}
            if generated:
                results[method].update({SURFACE: 0.0, "size_mae_pct": None})
            continue
        R = np.array(row["R"], float).reshape(3, 3)
        t = np.array(row["t_mm"], float).reshape(3, 1)
        metrics = {"valid": True}
        if generated:
            s = np.array(row.get("cad_axis_scale_correction", [1, 1, 1]), float)
            mesh = mesh_mm(path)
            if backend == "cuda":
                pred = renderer(path, w, h, backend).render_object(obj, R, t, *proj, scale=s)
            else:
                pred = CPURenderer(np.asarray(mesh.vertices) * s, mesh.faces, w, h).render_object(
                    obj, R, t, *proj
                )
            metrics[SURFACE] = 100.0 * vsd(R, t, pred)
            ref = dimensions(gtpath, (1.0, 1.0, 1.0))
            metrics["size_mae_pct"] = float(
                100 * np.mean(abs(dimensions(path, tuple(s)) - ref) / ref)
            )
            R, t = cad_pose(R, t, s, mapping(path, gtpath, f"{source}:{obj}", refit))
        v = vsd(R, t, rend.render_object(obj, R, t, *proj))
        m = float(np.mean(pose_error.mssd(R, t, rg, tg, pts, syms) / diam < THRESHOLDS))
        p = float(np.mean(pose_error.mspd(R, t, rg, tg, K, pts, syms) * 640.0 / w < PIXELS))
        metrics.update(VSD=100 * v, MSSD=100 * m, MSPD=100 * p, AR=100 * (v + m + p) / 3)
        results[method] = metrics
    return results
