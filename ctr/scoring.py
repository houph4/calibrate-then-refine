"""Native-pixel WAPR rendering and observation-only CAD-calibration scores.

Meshes must already use metres and retain their ORIGINAL CAD origin.  This file
never calls estimator.prepare_meshes, whose recentering would change that origin.
Render/depth/mask arithmetic stays on the GPU; only scalar summaries and sampled
projective pairs cross to the CPU.  Input mesh/observation arrays are immutable
while cached.  No ground truth, evaluation renderer or deformation factors enter.
"""

from collections import OrderedDict
import numpy as np


_OBSERVATIONS = OrderedDict()
_RAW_MESHES = OrderedDict()


def _torch():
    import torch

    return torch


def _remember(cache, key, value, maximum=4):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maximum:
        cache.popitem(last=False)
    return value


def prepare_ob(ob, device=None):
    """Cache immutable depth_m/mask/K input arrays as device tensors (LRU four).

    A prepared dictionary can be passed directly to methodscore/projective_pairs.
    Strong references to source arrays prevent Python-id reuse from aliasing it.
    """
    torch = _torch()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if ob.get("_render19_prepared", False):
        if ob["depth_m"].device != device:
            raise ValueError("prepared observation is on a different device")
        return ob
    depth, mask, K = ob["depth_m"], ob["mask"], ob["K"]
    key = (id(depth), id(mask), id(K), str(device))
    found = _OBSERVATIONS.get(key)
    if found is not None and all(a is b for a, b in zip(found["_sources"], (depth, mask, K))):
        _OBSERVATIONS.move_to_end(key)
        return found
    z = torch.as_tensor(depth, dtype=torch.float32, device=device)
    foreground = torch.as_tensor(mask, device=device) > 0
    intrinsics = torch.as_tensor(K, dtype=torch.float32, device=device).reshape(3, 3)
    if z.ndim != 2 or foreground.shape != z.shape:
        raise ValueError("depth_m and mask must be matching HxW arrays")
    scene_valid = torch.isfinite(z) & (z > 0)
    # Explicit zero padding makes image borders count as mask boundaries.
    import torch.nn.functional as F

    padded = F.pad(foreground[None, None].to(torch.float32), (1, 1, 1, 1), value=0)
    eroded = (-F.max_pool2d(-padded, kernel_size=3, stride=1))[0, 0] > 0.5
    return _remember(
        _OBSERVATIONS,
        key,
        dict(
            _render19_prepared=True,
            _sources=(depth, mask, K),
            depth_m=z,
            mask=foreground,
            K=intrinsics,
            scene_valid=scene_valid,
            target_valid=foreground & scene_valid,
            eroded_valid=eroded & scene_valid,
            shape=tuple(z.shape),
        ),
    )


def methodscore(depth, ob, diameter):
    """Capped target-depth error plus visible foreground outside the input mask.

    Missing rendered pixels cost one on ALL valid target pixels.  Outside the
    full supplied mask, only model surfaces in FRONT of valid observed scene
    depth are false positives.  Model surfaces behind occluders are ignored.
    """
    torch = _torch()
    if not isinstance(depth, torch.Tensor) or depth.ndim != 2:
        raise ValueError("depth must be a device HxW tensor")
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("diameter must be positive and use metres")
    prepared = prepare_ob(ob, depth.device)
    if tuple(depth.shape) != prepared["shape"]:
        raise ValueError("rendered and observed depth shapes differ")
    z, mask = prepared["depth_m"], prepared["mask"]
    target, scene_valid = prepared["target_valid"], prepared["scene_valid"]
    predicted = torch.isfinite(depth) & (depth > 0)
    delta = max(0.003, 0.02 * float(diameter))
    absolute = torch.abs(depth - z)
    cost = torch.where(predicted, torch.clamp(absolute / delta, max=1), torch.ones_like(depth))
    n_target = target.sum()
    intersection = target & predicted
    positive = cost[target].sum() / n_target.clamp_min(1)
    visible_predicted = predicted & scene_valid & (depth <= z + delta)
    false_positive = predicted & (~mask) & scene_valid & (depth < z - delta)
    n_visible, n_false = visible_predicted.sum(), false_positive.sum()
    false_fraction = n_false / (n_target + n_visible).clamp_min(1)
    summary = (
        torch.stack(
            [
                positive,
                false_fraction,
                n_target.to(depth.dtype),
                intersection.sum().to(depth.dtype),
                n_visible.to(depth.dtype),
                n_false.to(depth.dtype),
                (intersection & (absolute <= delta)).sum().to(depth.dtype),
                torch.where(intersection, absolute, torch.zeros_like(depth)).sum(),
            ]
        )
        .detach()
        .cpu()
        .tolist()
    )
    pos, fp, count, covered, visible, false, inliers, absolute_sum = summary
    count, covered = int(count), int(covered)
    return dict(
        score=float(pos + 0.5 * fp) if count else 1.5,
        positive_cost=float(pos) if count else 1.0,
        false_positive_fraction=float(fp),
        coverage_fraction=covered / max(count, 1),
        target_valid_pixels=count,
        intersection_pixels=covered,
        visible_predicted_pixels=int(visible),
        false_positive_pixels=int(false),
        depth_inlier_fraction=int(inliers) / max(count, 1),
        mean_abs_depth_error_intersection_m=float(absolute_sum / covered) if covered else None,
        delta_m=delta,
        status="OK" if count else "NO_VALID_TARGET_DEPTH",
    )


def projective_pairs(depth, ob, R, t, maximum=4096, minimum=128):
    """Unproject identical rendered/observed pixels, without a 3D distance gate.

    X=(P_render-t)@R belongs to the CURRENT corrected mesh's original-origin
    object frame.  A fitted diagonal increment must compose with that mesh's
    prior scale vector.  Returns X, Y (small CPU arrays), plus JSON-safe stats.
    Insufficient support returns empty arrays and an explicit unusable status.
    """
    torch = _torch()
    if not isinstance(depth, torch.Tensor) or depth.ndim != 2:
        raise ValueError("depth must be a device HxW tensor")
    if int(maximum) != maximum or int(minimum) != minimum or minimum < 1 or maximum < minimum:
        raise ValueError("maximum/minimum must be ordered positive integers")
    prepared = prepare_ob(ob, depth.device)
    if tuple(depth.shape) != prepared["shape"]:
        raise ValueError("rendered and observed depth shapes differ")
    eroded_count = int(prepared["eroded_valid"].sum().item())
    use_eroded = eroded_count >= 512
    target = prepared["eroded_valid"] if use_eroded else prepared["target_valid"]
    intersection = target & torch.isfinite(depth) & (depth > 0)
    pixels = torch.nonzero(intersection.reshape(-1), as_tuple=False).reshape(-1)
    count = int(pixels.numel())
    stats = dict(
        available_pairs=count,
        selected_pairs=min(count, int(maximum)),
        eroded_valid_pixels=eroded_count,
        used_eroded_mask=use_eroded,
        minimum_pairs=int(minimum),
        usable=count >= minimum,
        status="OK" if count >= minimum else "INSUFFICIENT_PROJECTIVE_PAIRS",
        correspondence_type="SAME_NATIVE_PIXEL_NO_3D_GATE",
    )
    if count < minimum:
        stats["selected_pairs"] = 0
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32), stats
    if count > maximum:
        selected = torch.linspace(0, count - 1, steps=int(maximum), device=depth.device).long()
        pixels = pixels[selected]
    width = int(depth.shape[1])
    rows = torch.div(pixels, width, rounding_mode="floor")
    cols = pixels.remainder(width)
    pixel_h = torch.stack([cols, rows, torch.ones_like(rows)], dim=1).to(torch.float32)
    rays = pixel_h @ torch.linalg.inv(prepared["K"]).T
    rays = rays / rays[:, 2:3]
    model_camera = rays * depth.reshape(-1)[pixels, None]
    observed_camera = rays * prepared["depth_m"].reshape(-1)[pixels, None]
    rotation = torch.as_tensor(R, dtype=torch.float32, device=depth.device).reshape(3, 3)
    translation = torch.as_tensor(t, dtype=torch.float32, device=depth.device).reshape(3)
    object_points = (model_camera - translation) @ rotation
    packed = torch.cat([object_points, observed_camera], dim=1).detach().cpu().numpy()
    return packed[:, :3], packed[:, 3:], stats


# Both names are kept because the pilot uses the concise score entry point.
score = methodscore


class RenderCalibration:
    """Small adapter around the already activated estimator's CUDA renderer."""

    def __init__(self, est):
        from .residency import ensure_resident

        self.est = est
        self.renderer = est.renderer
        self.device = getattr(self.renderer, "_dev", "cuda:0")
        self._ensure_resident = ensure_resident

    def prepare_ob(self, ob):
        return prepare_ob(ob, self.device)

    def render(self, raw_mesh_METERS, pose, K, frame_h, frame_w):
        torch = _torch()
        height, width = int(frame_h), int(frame_w)
        if height < 1 or width < 1:
            raise ValueError("frame dimensions must be positive")
        # Do not call est.prepare_meshes: rendering raw CAD preserves its origin.
        key = (id(self.renderer), id(raw_mesh_METERS))
        found = _RAW_MESHES.get(key)
        mesh_id = None
        if found is not None and found[0] is raw_mesh_METERS:
            try:
                mesh_id = self.renderer.cached_mesh_id(raw_mesh_METERS)
            except RuntimeError:
                pass
        if mesh_id is None:
            # The residency helper repairs weak-object aliases on a
            # content-cache hit.  It must not center or prepare the raw mesh.
            self._ensure_resident(self.est, raw_mesh_METERS)
            mesh_id = self.renderer.cached_mesh_id(raw_mesh_METERS)
        _remember(_RAW_MESHES, key, (raw_mesh_METERS, int(mesh_id)))
        pose_t = torch.as_tensor(pose, dtype=torch.float32, device=self.device).reshape(1, 4, 4)
        n = max(height, width)
        box = torch.tensor([[0, 0, n, n]], dtype=torch.float32, device=self.device)
        if isinstance(K, torch.Tensor):
            K = K.detach().cpu().numpy()
        K = np.asarray(K, dtype=np.float32).reshape(3, 3)
        with torch.no_grad():
            _, depth = self.renderer.render_tiles(
                int(mesh_id), pose_t, box, K, height, width, tile=n
            )
        # WAPR already flips rasterizer Y into native OpenCV row order.
        return depth.reshape(-1, n, n)[0, :height, :width].contiguous()

    def methodscore(self, depth, ob, diameter):
        return methodscore(depth, ob, diameter)

    def score(self, depth, ob, diameter):
        return methodscore(depth, ob, diameter)

    def projective_pairs(self, depth, ob, R, t, maximum=4096, minimum=128):
        return projective_pairs(depth, ob, R, t, maximum, minimum)

    def check_similarity_invariance(
        self, raw_mesh_METERS, pose, K, frame_h, frame_w, scale=0.8, ob=None
    ):
        """Server CUDA smoke check: scaling mesh AND translation preserves pixels."""
        torch = _torch()
        scaled = raw_mesh_METERS.copy()
        scaled.vertices = np.asarray(raw_mesh_METERS.vertices) * float(scale)
        original_pose = np.asarray(pose, dtype=np.float32).reshape(4, 4)
        scaled_pose = original_pose.copy()
        scaled_pose[:3, 3] *= float(scale)
        first = self.render(raw_mesh_METERS, original_pose, K, frame_h, frame_w)
        second = self.render(scaled, scaled_pose, K, frame_h, frame_w)
        ma, mb = first > 0, second > 0
        both, union = ma & mb, ma | mb
        overlap = int(both.sum().item())
        if not overlap:
            raise AssertionError("similarity invariance render has no common covered pixels")
        iou = float((both.sum() / union.sum().clamp_min(1)).item())
        ratio = second[both] / first[both]
        values = torch.quantile(ratio, ratio.new_tensor([0.01, 0.5, 0.99])).cpu().tolist()
        result = dict(mask_iou=iou, depth_ratio_quantiles=values, expected_ratio=float(scale))
        if ob is not None:
            prepared = self.prepare_ob(ob)
            observed_pixels = torch.nonzero(prepared["target_valid"], as_tuple=False).float()
            predicted_pixels = torch.nonzero(ma, as_tuple=False).float()
            if len(observed_pixels) and len(predicted_pixels):
                result["pred_minus_observed_centroid_yx_px"] = (
                    (predicted_pixels.mean(0) - observed_pixels.mean(0)).cpu().tolist()
                )
        if iou <= 0.995 or max(abs(v - float(scale)) for v in values) > 0.005:
            raise AssertionError("native-pixel renderer similarity check failed: " + str(result))
        return result
