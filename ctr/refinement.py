"""Analysis-by-synthesis CAD calibration control; original CAD origin, metres.

No ground truth, deformation labels, RGB loss or WAPR cache is used. The CUDA
renderer reuses a per-process CUDA context. The OpenCV camera is +Z forward, image Y downward;
clip Y is upward and nvdiffrast's native bottom-up raster is flipped on output.
The two capacity variants are mode='scalar' and mode='axis'.
"""

import math
import numpy as np
from collections import OrderedDict

_CONTEXT_CACHE = {}
_GEOMETRY_CACHE = OrderedDict()
_OBSERVATION_CACHE = OrderedDict()
_CACHE_COUNTS = dict(geometry_hit=0, geometry_miss=0, observation_hit=0, observation_miss=0)


def gpu_cache_info():
    return dict(
        _CACHE_COUNTS,
        geometry_entries=len(_GEOMETRY_CACHE),
        observation_entries=len(_OBSERVATION_CACHE),
    )


DEFAULT_CONFIGURATION = dict(
    iterations=60,
    learning_rate=0.01,
    translation_lr_multiplier=3.0,
    maximum_side=256,
    crop_padding_fraction=0.20,
    scale_bounds=[0.5, 2.0],
    depth_delta_m=0.003,
    depth_delta_diameter=0.02,
    depth_weight=1.0,
    coverage_weight=2.0,
    foreground_weight=0.5,
    isotropy_prior_weight=0.02,
    rotation_prior_weight=0.005,
    rotation_prior_degrees=15.0,
    translation_prior_weight=0.001,
    maximum_rotation_degrees=25.0,
    maximum_translation_diameter=5.0,
    occlusion_aware=True,
    fix_scale=False,
    minimum_target_pixels=20,
    znear_m=0.001,
    zfar_m=100.0,
    geometry_cache_key=None,
    observation_cache_key=None,
    adaptive_stop=None,
)


def skew(v):
    """Differentiable torch skew matrix, including at v=0."""
    import torch

    zero = v[0] * 0.0
    return torch.stack((zero, -v[2], v[1], v[2], zero, -v[0], -v[1], v[0], zero)).reshape(3, 3)


def so3_exp(v):
    """Exact Rodrigues formula with sinc coefficients, including v=0.

    sin(theta)/theta = sinc(theta/pi), and
    (1-cos(theta))/theta**2 = .5*sinc(theta/(2*pi))**2.
    Avoid generic matrix-exponential degree selection and block-exp backward.
    """
    import torch

    theta = torch.linalg.vector_norm(v)
    K = skew(v)
    alpha = torch.sinc(theta / math.pi)
    beta = 0.5 * torch.sinc(theta / (2 * math.pi)).square()
    return torch.eye(3, dtype=v.dtype, device=v.device) + alpha * K + beta * (K @ K)


def camera_to_clip(camera_xyz, K, height, width, znear=0.001, zfar=100.0):
    """Independent equivalent of WAPR projection_y_down + its Y/Z flip.

    For x_cv=(x,y,z), ndc_x=2*(fx*x+skew*y+cx*z)/(W*z)-1 and
    ndc_y=1-2*(fy*y+cy*z)/(H*z). Therefore output vertical flipping is required.
    Pixel centers follow nvdiffrast's half-pixel convention. All operations,
    including perspective W, retain gradients to the camera-frame vertices.
    """
    import torch

    x, y, z = camera_xyz.unbind(-1)
    xc = 2.0 * (K[0, 0] * x + K[0, 1] * y + K[0, 2] * z) / width - z
    yc = z - 2.0 * (K[1, 1] * y + K[1, 2] * z) / height
    zc = (zfar + znear) / (zfar - znear) * z - 2.0 * zfar * znear / (zfar - znear)
    return torch.stack((xc, yc, zc, z), dim=-1)


def prepare_crop(
    depth_m, target_mask, K, vertices, R0, t0, maximum_side=256, padding_fraction=0.20
):
    """Fixed crop contains target and initially projected CAD; adjusted K returned.

    Crop bounds are full-resolution integer edges (left,top,right,bottom).
    Independent X/Y resize factors account for integer output-size rounding.
    No interpolated depth is invented: caller uses nearest-neighbour resize.
    """
    depth, mask = np.asarray(depth_m), np.asarray(target_mask).astype(bool)
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError("depth_m and target_mask must be matching HxW arrays")
    yy, xx = np.nonzero(mask)
    if not len(xx):
        raise ValueError("target_mask is empty")
    height, width = depth.shape
    left, right = float(xx.min()), float(xx.max() + 1)
    top, bottom = float(yy.min()), float(yy.max() + 1)
    camera = np.asarray(vertices) @ np.asarray(R0).T + np.asarray(t0).reshape(3)
    positive = camera[:, 2] > 0.001
    if positive.any():
        p = camera[positive] @ np.asarray(K).T
        uv = p[:, :2] / p[:, 2:]
        # Clipped projected bounds prevent a near-plane vertex producing a
        # gigantic crop, while keeping every initial in-frame mesh fragment.
        left = min(left, float(np.clip(uv[:, 0].min(), 0, width)))
        right = max(right, float(np.clip(uv[:, 0].max(), 0, width)))
        top = min(top, float(np.clip(uv[:, 1].min(), 0, height)))
        bottom = max(bottom, float(np.clip(uv[:, 1].max(), 0, height)))
    padding = max(right - left, bottom - top) * padding_fraction + 4
    left, top = max(0, int(math.floor(left - padding))), max(0, int(math.floor(top - padding)))
    right, bottom = (
        min(width, int(math.ceil(right + padding))),
        min(height, int(math.ceil(bottom + padding))),
    )
    factor = min(1.0, float(maximum_side) / max(bottom - top, right - left))
    out_h = max(8, int(round((bottom - top) * factor)))
    out_w = max(8, int(round((right - left) * factor)))
    sx, sy = out_w / (right - left), out_h / (bottom - top)
    kc = np.asarray(K, dtype=float).copy()
    kc[0, 2] -= left
    kc[1, 2] -= top
    kc[0, :] *= sx
    kc[1, :] *= sy
    return dict(
        bounds=[left, top, right, bottom], resolution=[out_h, out_w], K=kc, scale_xy=[sx, sy]
    )


class DepthRenderer19:
    """Standalone differentiable depth + antialiased silhouette rasterizer.

    Construct outside inference_mode. Reuse this instance for smoke tests if
    desired; fit_rendered_depth reuses a CUDA context within this process.
    """

    def __init__(
        self,
        vertices,
        faces,
        K,
        height,
        width,
        device="cuda:0",
        znear=0.001,
        zfar=100.0,
        geometry_cache_key=None,
    ):
        import torch
        import nvdiffrast.torch as dr

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("DepthRenderer19 requires CUDA")
        self.dr = dr
        context_key = str(self.device)
        if context_key not in _CONTEXT_CACHE:
            _CONTEXT_CACHE[context_key] = dr.RasterizeCudaContext(device=self.device)
        self.context = _CONTEXT_CACHE[context_key]
        key = (context_key, geometry_cache_key) if geometry_cache_key is not None else None
        if key is not None and key in _GEOMETRY_CACHE:
            self.vertices, self.faces, vertex_shape, face_shape = _GEOMETRY_CACHE[key]
            if tuple(vertices.shape) != vertex_shape or tuple(faces.shape) != face_shape:
                raise ValueError(
                    "Immutable geometry-cache key was reused with a different mesh shape"
                )
            _GEOMETRY_CACHE.move_to_end(key)
            _CACHE_COUNTS["geometry_hit"] += 1
        else:
            self.vertices = (
                torch.as_tensor(vertices, device=self.device, dtype=torch.float32)
                .detach()
                .clone()
                .contiguous()
            )
            self.faces = (
                torch.as_tensor(faces, device=self.device, dtype=torch.int32)
                .detach()
                .clone()
                .contiguous()
            )
            _CACHE_COUNTS["geometry_miss"] += 1
            if key is not None:
                _GEOMETRY_CACHE[key] = (
                    self.vertices,
                    self.faces,
                    tuple(vertices.shape),
                    tuple(faces.shape),
                )
                while len(_GEOMETRY_CACHE) > 8:
                    _GEOMETRY_CACHE.popitem(last=False)
        self.K = torch.as_tensor(K, device=self.device, dtype=torch.float32).detach().clone()
        self.height, self.width = int(height), int(width)
        self.znear, self.zfar = float(znear), float(zfar)

    def render(self, R, t, scales):
        import torch

        camera = (self.vertices * scales) @ R.T + t
        clip = camera_to_clip(camera, self.K, self.height, self.width, self.znear, self.zfar)[
            None
        ].contiguous()
        rast, _ = self.dr.rasterize(
            self.context, clip, self.faces, resolution=[self.height, self.width]
        )
        # Attribute z is camera depth, not clip/NDC depth; interpolate is
        # perspective-correct, including gradients through barycentrics.
        zmap, _ = self.dr.interpolate(camera[None, :, 2:3].contiguous(), rast, self.faces)
        hard = (rast[..., 3:] > 0).to(zmap.dtype)
        alpha = self.dr.antialias(hard, rast, clip, self.faces).clamp(0.0, 1.0)
        depth = zmap * hard  # background is exactly zero, with zero z gradient
        return (
            torch.flip(depth[0, ..., 0], [0]),
            torch.flip(alpha[0, ..., 0], [0]),
            torch.flip(hard[0, ..., 0], [0]),
        )


def fit_rendered_depth(
    vertices,
    faces,
    depth_m,
    target_mask,
    K,
    R0,
    t0,
    diameter,
    mode="scalar",
    config=None,
    initial_scales=None,
    fix_rotation=False,
    fix_translation=False,
    device="cuda:0",
    prepared_observation=None,
):
    """Optimize original-axis scales and pose against RGB-D depth + visible mask.

    vertices: ORIGINAL supplied CAD Nx3 metres, without recentering.
    t0: translation of that ORIGINAL CAD origin, in camera metres.
    If a coarse geometry fit supplied initial_scales, pass its pose as R0,t0
    too. Both scalar/axis scales stay within configured positive bounds.

    Depth fitting uses only target visible-mask/valid-depth/render intersection.
    Predicted pixels outside the visible mask are penalized only if they lie
    in front of valid observed scene depth; hidden predictions are allowed.
    Coverage uses every target-mask pixel, including missing-depth pixels, so
    shrinking or deleting the render cannot eliminate the objective. Occlusion
    and intersection gates are detached; silhouette alpha retains edge gradients.

    Returns JSON-ready pose, correction vector, loss trace and cap diagnostics.
    Classical differentiable rendering control: no novelty claim is implied.
    """
    import torch

    # The parent inference runner may enclose the whole call in inference_mode.
    with torch.inference_mode(False), torch.enable_grad():
        return _fit(
            vertices,
            faces,
            depth_m,
            target_mask,
            K,
            R0,
            t0,
            diameter,
            mode,
            config,
            initial_scales,
            fix_rotation,
            fix_translation,
            device,
            prepared_observation,
        )


def _fit(
    vertices,
    faces,
    depth_m,
    target_mask,
    K,
    R0,
    t0,
    diameter,
    mode,
    config,
    initial_scales,
    fix_rotation,
    fix_translation,
    device,
    prepared_observation,
):
    import torch
    import torch.nn.functional as F

    cfg = dict(DEFAULT_CONFIGURATION)
    if config:
        unknown = set(config) - set(cfg)
        if unknown:
            raise ValueError("Unknown configuration keys: " + str(sorted(unknown)))
        cfg.update(config)
    if mode not in ("scalar", "axis"):
        raise ValueError("mode must be scalar or axis")
    vertices, faces, K = np.asarray(vertices, float), np.asarray(faces), np.asarray(K, float)
    R0, t0 = np.asarray(R0, float), np.asarray(t0, float).reshape(3)
    if (
        vertices.ndim != 2
        or vertices.shape[1:] != (3,)
        or not len(vertices)
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("vertices must be finite nonempty Nx3")
    if (
        faces.ndim != 2
        or faces.shape[1:] != (3,)
        or not len(faces)
        or not np.isfinite(faces).all()
        or np.any(faces != np.floor(faces))
        or np.min(faces) < 0
        or np.max(faces) >= len(vertices)
    ):
        raise ValueError("faces must contain valid triangle vertex indices")
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("K must be finite 3x3 camera intrinsics")
    if (
        R0.shape != (3, 3)
        or not np.isfinite(R0).all()
        or not np.allclose(R0.T @ R0, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(R0), 1, atol=1e-5)
        or not np.isfinite(t0).all()
    ):
        raise ValueError("R0,t0 must be a finite proper pose")
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("diameter must be finite positive")
    bounds = np.asarray(cfg["scale_bounds"], float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] <= bounds[1]:
        raise ValueError("scale_bounds must be ordered positive finite values")
    for key in ["iterations", "maximum_side", "minimum_target_pixels"]:
        if int(cfg[key]) != cfg[key] or cfg[key] < (0 if key == "iterations" else 1):
            raise ValueError(key + " must be a valid nonnegative/positive integer")
    if not 8 <= cfg["maximum_side"] <= 320:
        raise ValueError("maximum_side must lie between 8 and 320")
    if not 0 < cfg["znear_m"] < cfg["zfar_m"]:
        raise ValueError("invalid clipping planes")
    for key in [
        "learning_rate",
        "translation_lr_multiplier",
        "depth_delta_m",
        "depth_delta_diameter",
        "rotation_prior_degrees",
        "maximum_rotation_degrees",
        "maximum_translation_diameter",
    ]:
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(key + " must be positive finite")
    for key in [
        "depth_weight",
        "coverage_weight",
        "foreground_weight",
        "isotropy_prior_weight",
        "rotation_prior_weight",
        "translation_prior_weight",
        "crop_padding_fraction",
    ]:
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(key + " must be nonnegative finite")
    scales0 = (
        np.ones(3)
        if initial_scales is None
        else np.broadcast_to(np.asarray(initial_scales, float), (3,)).copy()
    )
    if not np.isfinite(scales0).all() or np.any(scales0 < bounds[0]) or np.any(scales0 > bounds[1]):
        raise ValueError("initial_scales must lie within positive scale bounds")
    if mode == "scalar" and not np.allclose(scales0, scales0[0]):
        raise ValueError("scalar mode requires equal initial_scales")
    mask = np.asarray(target_mask).astype(bool)
    initial = dict(
        R=R0.tolist(),
        t=t0.tolist(),
        t_mm=(1000 * t0).tolist(),
        cad_axis_scale_correction=scales0.tolist(),
        cad_scale_correction=float(np.prod(scales0) ** (1 / 3)),
        success=False,
        status="INSUFFICIENT_TARGET_PIXELS",
        mode=mode,
        fix_rotation=bool(fix_rotation),
        fix_translation=bool(fix_translation),
        parameterization="object_frame_diagonal_original_origin",
        trace=[],
    )
    if int(mask.sum()) < cfg["minimum_target_pixels"]:
        return initial
    crop = prepare_crop(
        depth_m,
        mask,
        K,
        vertices * scales0,
        R0,
        t0,
        cfg["maximum_side"],
        cfg["crop_padding_fraction"],
    )
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("fit_rendered_depth requires available CUDA and nvdiffrast")
    left, top, right, bottom = crop["bounds"]
    resolution = crop["resolution"]

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=dev).detach().clone()

    observation_key = (
        (str(dev), cfg["observation_cache_key"])
        if cfg["observation_cache_key"] is not None
        else None
    )
    if prepared_observation is not None:
        sources = prepared_observation.get("_sources")
        if (
            not prepared_observation.get("_render19_prepared", False)
            or sources is None
            or sources[0] is not depth_m
            or sources[1] is not target_mask
        ):
            raise ValueError(
                "Prepared GPU observation does not refer to the supplied immutable source arrays"
            )
        full_depth, full_mask = prepared_observation["depth_m"], prepared_observation["mask"]
        if (
            full_depth.device != dev
            or full_mask.device != dev
            or tuple(full_depth.shape) != tuple(np.asarray(depth_m).shape)
        ):
            raise ValueError("Prepared GPU observation device/shape differs")
        if torch.is_inference(full_depth):
            full_depth = full_depth.clone()
        obs = full_depth[top:bottom, left:right]
        target = full_mask[top:bottom, left:right].to(torch.float32)
        _CACHE_COUNTS["observation_hit"] += 1
    elif observation_key is None:
        obs = tensor(np.asarray(depth_m)[top:bottom, left:right])
        target = tensor(mask[top:bottom, left:right])
    else:
        if observation_key not in _OBSERVATION_CACHE:
            _OBSERVATION_CACHE[observation_key] = tensor(np.asarray(depth_m)), tensor(mask)
            _CACHE_COUNTS["observation_miss"] += 1
            while len(_OBSERVATION_CACHE) > 8:
                _OBSERVATION_CACHE.popitem(last=False)
        else:
            _CACHE_COUNTS["observation_hit"] += 1
        full_depth, full_mask = _OBSERVATION_CACHE[observation_key]
        if tuple(full_depth.shape) != tuple(np.asarray(depth_m).shape) or tuple(
            full_mask.shape
        ) != tuple(mask.shape):
            raise ValueError(
                "Immutable observation-cache key was reused with a different image shape"
            )
        _OBSERVATION_CACHE.move_to_end(observation_key)
        obs, target = full_depth[top:bottom, left:right], full_mask[top:bottom, left:right]
    obs = F.interpolate(obs[None, None], size=resolution, mode="nearest")[0, 0]
    target = F.interpolate(target[None, None], size=resolution, mode="nearest")[0, 0]
    valid_depth = torch.isfinite(obs) & (obs > cfg["znear_m"]) & (obs < cfg["zfar_m"])
    obs = torch.where(valid_depth, obs, torch.zeros_like(obs))
    target_valid = (target > 0.5) & valid_depth
    if int(target_valid.sum().item()) < cfg["minimum_target_pixels"]:
        initial["status"] = "INSUFFICIENT_TARGET_DEPTH"
        return initial
    target_area = target.sum().clamp(min=1.0)
    valid_area = target_valid.sum().clamp(min=1.0)
    # Small distant objects should not prefer disappearing over correcting a
    # large tz error. This normalizer also uses observed range, never true scale.
    depth_normalizer = max(float(diameter), 0.25 * float(obs[target_valid].median().item()))
    delta = max(cfg["depth_delta_m"], cfg["depth_delta_diameter"] * diameter)
    renderer = DepthRenderer19(
        vertices,
        faces,
        crop["K"],
        *resolution,
        device=dev,
        znear=cfg["znear_m"],
        zfar=cfg["zfar_m"],
        geometry_cache_key=cfg["geometry_cache_key"],
    )
    base_R, base_t = tensor(R0), tensor(t0)
    log_scale = torch.nn.Parameter(tensor(np.log(scales0 if mode == "axis" else scales0[:1])))
    log_scale.requires_grad_(not cfg["fix_scale"])
    rotation = torch.nn.Parameter(torch.zeros(3, device=dev), requires_grad=not fix_rotation)
    translation = torch.nn.Parameter(torch.zeros(3, device=dev), requires_grad=not fix_translation)
    groups = [dict(params=[log_scale], lr=cfg["learning_rate"])]
    if not fix_rotation:
        groups.append(dict(params=[rotation], lr=cfg["learning_rate"]))
    if not fix_translation:
        groups.append(
            dict(params=[translation], lr=cfg["learning_rate"] * cfg["translation_lr_multiplier"])
        )
    optimizer = torch.optim.Adam(groups)
    caps = dict(scale=False, rotation=False, translation=False, near_plane=False)

    def state():
        scales = log_scale.exp().expand(3)
        R = base_R if fix_rotation else so3_exp(rotation) @ base_R
        t = base_t if fix_translation else base_t + diameter * translation
        return R, t, scales

    def objective():
        R, t, scales = state()
        depth, alpha, hard = renderer.render(R, t, scales)
        covered = (hard > 0.5).detach()
        intersection = (target_valid & covered).detach()
        residual = depth - obs
        abs_r = residual.abs()
        huber = (
            torch.where(abs_r <= delta, 0.5 * residual.square() / delta, abs_r - 0.5 * delta)
            / depth_normalizer
        )
        depth_loss = (huber * intersection).sum() / valid_area
        coverage_loss = ((1.0 - alpha) * target).sum() / target_area
        # Detach scene visibility. Unknown scene depth does not supply a
        # negative silhouette label; geometry behind observed occluders is legal.
        front = (
            valid_depth
            & covered
            & ((depth < obs - delta) if cfg["occlusion_aware"] else torch.ones_like(covered))
        ).detach()
        foreground_loss = (alpha * (1.0 - target) * front).sum() / target_area
        shape_prior = ((log_scale - log_scale.mean()) ** 2).mean()
        rotation_prior = (rotation / math.radians(cfg["rotation_prior_degrees"])).square().sum()
        translation_prior = translation.square().sum()
        terms = dict(
            depth=depth_loss,
            coverage=coverage_loss,
            foreground=foreground_loss,
            isotropy_prior=shape_prior,
            rotation_prior=rotation_prior,
            translation_prior=translation_prior,
        )
        loss = (
            cfg["depth_weight"] * depth_loss
            + cfg["coverage_weight"] * coverage_loss
            + cfg["foreground_weight"] * foreground_loss
            + cfg["isotropy_prior_weight"] * shape_prior
            + cfg["rotation_prior_weight"] * rotation_prior
            + cfg["translation_prior_weight"] * translation_prior
        )
        metrics = dict(
            covered_target_sum=(alpha.detach() * target).sum(),
            intersection_pixels=intersection.sum(),
        )
        return loss, terms, metrics

    # All decisions/state within the fixed iteration loop stay on the GPU.
    # Inactive rows are frozen after the same failure event as the scalar loop.
    trace, trace_tensors, trace_valid = [], [], []
    term_names = [
        "depth",
        "coverage",
        "foreground",
        "isotropy_prior",
        "rotation_prior",
        "translation_prior",
    ]
    target_area_value = float(target_area.item())
    parameters = [p for group in groups for p in group["params"] if p.requires_grad]
    alive = torch.ones((), dtype=torch.bool, device=dev)
    status_code = torch.zeros((), dtype=torch.int64, device=dev)
    best_loss_gpu = torch.full((), float("inf"), device=dev)
    best_index_gpu = torch.full((), -1, dtype=torch.int64, device=dev)
    best_R, best_t, best_scales = base_R.detach().clone(), base_t.detach().clone(), tensor(scales0)
    cap_gpu = {key: torch.zeros((), dtype=torch.bool, device=dev) for key in caps}
    adaptive = cfg["adaptive_stop"]
    if adaptive is not None:
        minimum, check_every, patience = adaptive
        if (
            any(type(value) is not int or value <= 0 for value in adaptive)
            or minimum > cfg["iterations"]
        ):
            raise ValueError("adaptive_stop requires valid (minimum, check interval, patience)")
    stopped_early = False
    for iteration in range(int(cfg["iterations"]) + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, terms, metrics = objective()
        finite_loss = torch.isfinite(loss.detach())
        status_code = torch.where(alive & ~finite_loss, torch.ones_like(status_code), status_code)
        record = alive & finite_loss
        alive = record
        R, t, scales = state()
        trace_tensors.append(
            torch.cat(
                [
                    loss.detach().reshape(1),
                    torch.stack([terms[key].detach() for key in term_names]),
                    scales.detach(),
                    metrics["covered_target_sum"].detach().reshape(1),
                    metrics["intersection_pixels"].detach().to(scales.dtype).reshape(1),
                ]
            )
        )
        trace_valid.append(record)
        improve = record & (loss.detach() < best_loss_gpu)
        best_R = torch.where(improve, R.detach(), best_R)
        best_t = torch.where(improve, t.detach(), best_t)
        best_scales = torch.where(improve, scales.detach(), best_scales)
        best_loss_gpu = torch.where(improve, loss.detach(), best_loss_gpu)
        best_index_gpu = torch.where(
            improve, torch.full_like(best_index_gpu, iteration), best_index_gpu
        )
        if iteration == int(cfg["iterations"]):
            break
        if adaptive is not None and iteration >= minimum and iteration % check_every == 0:
            if bool(alive.item()) and iteration - int(best_index_gpu.item()) >= patience:
                stopped_early = True
                break
        torch.where(record, loss, torch.zeros_like(loss)).backward()
        missing_gradient = any(p.grad is None for p in parameters)
        if missing_gradient:
            gradient_ok = torch.zeros((), dtype=torch.bool, device=dev)
            for p in parameters:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
        else:
            gradient_ok = torch.stack([torch.isfinite(p.grad).all() for p in parameters]).all()
        status_code = torch.where(
            record & ~gradient_ok, torch.full_like(status_code, 2), status_code
        )
        step_ok = record & gradient_ok
        alive = step_ok
        previous = [p.detach().clone() for p in parameters]
        optimizer.step()
        with torch.no_grad():
            for p, before in zip(parameters, previous):
                p.copy_(torch.where(step_ok, p, before))
            clipped = log_scale.clamp(math.log(bounds[0]), math.log(bounds[1]))
            cap_gpu["scale"] |= step_ok & (clipped != log_scale).any()
            log_scale.copy_(torch.where(step_ok, clipped, log_scale))
            if not fix_rotation:
                norm = rotation.norm()
                limit = math.radians(cfg["maximum_rotation_degrees"])
                limited = step_ok & (norm > limit)
                rotation.copy_(torch.where(limited, rotation * (limit / norm), rotation))
                cap_gpu["rotation"] |= limited
            if not fix_translation:
                norm = translation.norm()
                limited = step_ok & (norm > cfg["maximum_translation_diameter"])
                translation.copy_(
                    torch.where(
                        limited,
                        translation * (cfg["maximum_translation_diameter"] / norm),
                        translation,
                    )
                )
                cap_gpu["translation"] |= limited
                Rp, tp, sp = state()
                minimum_z = ((renderer.vertices * sp) @ Rp.T)[:, 2].min()
                lowest_tz = cfg["znear_m"] + 0.002 - minimum_z
                limited = step_ok & (tp[2] < lowest_tz)
                translation[2].copy_(
                    torch.where(limited, (lowest_tz - base_t[2]) / diameter, translation[2])
                )
                cap_gpu["near_plane"] |= limited
    # Read back state and diagnostics after the complete optimization loop.
    flag_values = (
        torch.stack([status_code, best_index_gpu, *[cap_gpu[key].to(torch.int64) for key in caps]])
        .cpu()
        .numpy()
    )
    status = ["MAX_ITERATIONS", "NONFINITE_LOSS", "NONFINITE_OR_MISSING_GRADIENT"][
        int(flag_values[0])
    ]
    if stopped_early:
        status = "EARLY_STOP"
    best_index = int(flag_values[1])
    caps = {key: bool(value) for key, value in zip(caps, flag_values[2:])}
    valid_rows = torch.stack(trace_valid).cpu().numpy()
    trace_tensors = [row for row, valid_row in zip(trace_tensors, valid_rows) if valid_row]
    best_loss = float(best_loss_gpu.item())
    best = (
        dict(R=best_R, t=best_t, scales=best_scales, iteration=best_index)
        if best_index >= 0
        else None
    )
    if trace_tensors:
        trace_array = torch.stack(trace_tensors).cpu().numpy()
        for idx, row in enumerate(trace_array):
            trace.append(
                dict(
                    iteration=idx,
                    total_loss=float(row[0]),
                    components={key: float(row[1 + j]) for j, key in enumerate(term_names)},
                    scales=row[7:10].tolist(),
                    covered_target_fraction=float(row[10]) / target_area_value,
                    intersection_pixels=int(row[11]),
                )
            )
    if best is None:
        initial.update(status=status, trace=trace, caps=caps)
        return initial
    best["R"] = best["R"].cpu().numpy()
    best["t"] = best["t"].cpu().numpy()
    best["scales"] = best["scales"].cpu().numpy()
    best_trace = trace[best["iteration"]]
    best["loss_components"] = best_trace["components"]
    best["metrics"] = {
        key: best_trace[key] for key in ["covered_target_fraction", "intersection_pixels"]
    }
    # Preserve exact supplied arrays for frozen-pose controls, not float32 casts.
    Rb = R0 if fix_rotation else best["R"]
    tb = t0 if fix_translation else best["t"]
    sb = scales0.copy() if cfg["fix_scale"] else best["scales"]
    result = dict(
        R=Rb.tolist(),
        t=tb.tolist(),
        t_mm=(1000 * tb).tolist(),
        cad_axis_scale_correction=sb.tolist(),
        cad_scale_correction_xyz=sb.tolist(),
        cad_scale_correction=float(np.prod(sb) ** (1 / 3)),
        success=status not in ("NONFINITE_LOSS", "NONFINITE_OR_MISSING_GRADIENT"),
        status=status,
        mode=mode,
        fix_rotation=bool(fix_rotation),
        fix_translation=bool(fix_translation),
        best_iteration=best["iteration"],
        accepted_update=bool(best["iteration"] > 0),
        initial_loss=trace[0]["total_loss"],
        final_loss=best_loss,
        final_loss_components=best["loss_components"],
        final_metrics=best["metrics"],
        caps=caps,
        trace=trace,
        crop={k: v for k, v in crop.items() if k != "K"},
        crop_K=crop["K"].tolist(),
        depth_delta_m=float(delta),
        depth_normalizer_m=float(depth_normalizer),
        configuration=cfg,
        parameterization="object_frame_diagonal_original_origin",
    )
    if adaptive is not None:
        result["evaluated_iterations"] = iteration
    return result
