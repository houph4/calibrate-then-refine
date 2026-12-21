"""Frozen visual pose backend. WAPR, its checkpoint files and nvdiffrast are external."""

import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
from .diameter import exact_mesh_diameter
from .residency import ensure_resident


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def verify_weights(cache):
    root = Path(cache).resolve()
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/weights.json").read_text()
    )
    for item in manifest:
        p = root / "cache" / "weights" / item["name"]
        if p.stat().st_size != item["bytes"] or digest(p) != item["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {p.name}")
    return root


class WAPR:
    def __init__(self, cache):
        import torch, cv2

        if not torch.cuda.is_available():
            raise RuntimeError("Inference requires CUDA")
        root = verify_weights(cache)
        os.environ.update(
            WAPR_BACKEND="torch", WAPR_RENDERER="nvdiffrast", WAPR_CACHE_DIR=str(root)
        )
        from wapr import recipe
        from wapr.estimator import WAPREstimator

        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        self.recipe = recipe
        self.estimator = WAPREstimator("cuda:0")

    def estimate(self, mesh, ob, scale, deep=False):
        import torch
        from torch.nn.attention import sdpa_kernel, SDPBackend

        m = mesh.copy()
        m.metadata.pop("model_center", None)
        m.vertices = np.asarray(m.vertices) * scale
        d = exact_mesh_diameter(m)
        settings = dict(
            wapr_iters=6 if deep else 3,
            sapr_iters=4 if deep else 2,
            n_view=8 if deep else 4,
            n_inplane=3,
            visualize=False,
        )
        original = {k: getattr(self.recipe, k) for k in settings}
        try:
            for k, value in settings.items():
                setattr(self.recipe, k, value)
            prepared = self.estimator.prepare_meshes([m])[0]
            ensure_resident(self.estimator, prepared)
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            with sdpa_kernel(SDPBackend.MATH), torch.inference_mode():
                p = self.estimator.estimate_one_category_one_instance(
                    ob["rgb"],
                    ob["depth_m"],
                    ob["K"],
                    prepared,
                    d,
                    mask=ob["mask"],
                    n_view=settings["n_view"],
                    n_inplane=3,
                )
        finally:
            for k, value in original.items():
                setattr(self.recipe, k, value)
        if p is None:
            return None
        R = np.asarray(p["R"], float).reshape(3, 3)
        t = np.asarray(p["t_m"], float).reshape(3) * 1000.0
        if not (np.isfinite(R).all() and np.isfinite(t).all() and t[2] > 0):
            return None
        return dict(
            R=R.tolist(),
            t_mm=t.tolist(),
            cad_axis_scale_correction=np.asarray(scale).tolist(),
            status="OK",
        )
