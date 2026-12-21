"""BOP 2019 fixed-instance lists. Only preparation and scoring read scene annotations."""

from pathlib import Path
from functools import lru_cache
import os, json
import numpy as np
import trimesh
from ctr.wapr_backend import digest

COUNTS = dict(lmo=1445, tless=6423, tudl=600, icbin=1786, ycbv=4123)
CONFIG = Path(__file__).resolve().parents[1] / "configs"
MESHES = json.loads((CONFIG / "generated_meshes.json").read_text())
SOURCES = sorted({k.split(":")[0] for k in MESHES})


@lru_cache(maxsize=12)
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n", encoding="utf8")
    tmp.replace(path)


def folder(root, ds):
    if ds == "lmo" and os.getenv("CTR_LMO_TEST"):
        return Path(os.environ["CTR_LMO_TEST"])
    return root / ds / ("test_primesense" if ds == "tless" else "test")


def model(root, ds, obj, eval_pts=False):
    kind = "models_eval" if eval_pts else ("models_cad" if ds == "tless" else "models")
    return root / ds / kind / f"obj_{obj:06d}.ply"


def scene(root, case):
    return folder(root, case["dataset"]) / f"{case['scene']:06d}"


def name(case):
    return "{dataset}_{scene:06d}_{image:06d}_{obj:06d}_{index:06d}".format(**case)


def prepare(root, ds):
    targets = read(root / ds / "test_targets_bop19.json")
    cases = []
    for row in targets:
        sid, img, obj, count = [int(row[k]) for k in ("scene_id", "im_id", "obj_id", "inst_count")]
        base = folder(root, ds) / f"{sid:06d}"
        annotations = read(base / "scene_gt.json")[str(img)]
        info = read(base / "scene_gt_info.json")[str(img)]
        eligible = [i for i, r in enumerate(annotations) if int(r["obj_id"]) == obj]
        if len(eligible) < count:
            raise ValueError(f"Too few instances in {ds}/{sid}/{img}/{obj}")
        # BOP targets specify a count per object. Resolve duplicate instances by visibility.
        indices = sorted(eligible, key=lambda i: (-info[i]["visib_fract"], i))[:count]
        for idx in sorted(indices):
            mask = base / "mask_visib" / f"{img:06d}_{idx:06d}.png"
            if not mask.is_file():
                raise FileNotFoundError(mask)
            cases.append(dict(dataset=ds, scene=sid, image=img, obj=obj, index=idx))
    if len(cases) != COUNTS[ds] or len({name(c) for c in cases}) != len(cases):
        raise ValueError(f"Expected {COUNTS[ds]} distinct {ds} targets, got {len(cases)}")
    return cases


def observation(root, case):
    import cv2

    base = scene(root, case)
    im = case["image"]
    cam = read(base / "scene_camera.json")[str(im)]

    def image(path, flag):
        data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
        if data is None:
            raise OSError(f"Cannot decode {path}")
        return data

    rgb = base / "rgb" / f"{im:06d}.png"
    if not rgb.exists():
        rgb = rgb.with_suffix(".jpg")
    color = cv2.cvtColor(image(rgb, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raw = image(base / "depth" / f"{im:06d}.png", cv2.IMREAD_UNCHANGED)
    depth = raw.astype(np.float32) * np.float32(float(cam["depth_scale"]) * 0.001)
    depth[(depth < 0.001) | ~np.isfinite(depth)] = 0.0
    mask = (
        image(base / "mask_visib" / f"{im:06d}_{case['index']:06d}.png", cv2.IMREAD_GRAYSCALE) > 0
    )
    if color.shape[:2] != depth.shape or depth.shape != mask.shape:
        raise ValueError(name(case))
    return dict(
        rgb=color, depth_m=depth, mask=mask, K=np.asarray(cam["cam_K"], np.float32).reshape(3, 3)
    )


@lru_cache(maxsize=8)
def mesh_mm(path):
    m = trimesh.load(path, force="mesh", process=False)
    m.metadata.pop("model_center", None)
    return m


@lru_cache(maxsize=32)
def checked_mesh(path, key):
    if digest(path) != MESHES[key]:
        raise ValueError(
            f"Different mesh for {key}. Supply the original mesh or use --refit-frames for a separate evaluation."
        )
    return path


def source_file(args, case, source):
    if source == "cad":
        return model(args.bop, case["dataset"], case["obj"])
    path = args.meshes / source / f"obj_{case['obj']:06d}.ply"
    if not args.refit_frames:
        checked_mesh(path, f"{source}:{case['obj']}")
    return path


def supply(path, q):
    raw = mesh_mm(path).copy()
    raw.apply_scale(0.001 * q)
    return raw
