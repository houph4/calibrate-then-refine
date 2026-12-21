"""Command line for the two protocols. Split target selection, inference, and scoring."""

import argparse, csv
from pathlib import Path
from collections import defaultdict
from statistics import mean
from .data import COUNTS, SOURCES, prepare, read, write, name, observation, source_file, supply
from ctr.calibration import predict, CAD_METHODS, MESH_METHODS


def parse(generated):
    p = argparse.ArgumentParser(
        description="TUD-L generated references" if generated else "BOP CAD scale sweep"
    )
    p.add_argument("stage", choices=("prepare", "infer", "score", "run"))
    p.add_argument("--bop", type=Path, required=True, help="BOP datasets root")
    p.add_argument(
        "--output", type=Path, required=True, help="Separate directory for each protocol"
    )
    p.add_argument(
        "--wapr-cache", type=Path, help="Parent of cache/weights, required for inference"
    )
    p.add_argument("--limit", type=int, help="First N targets per dataset, for smoke tests")
    p.add_argument(
        "--renderer",
        choices=("cpu", "cuda"),
        default="cuda" if generated else "cpu",
        help="Scoring renderer only",
    )
    if generated:
        p.add_argument(
            "--meshes",
            type=Path,
            required=True,
            help="Directory with one subdirectory per generator",
        )
        p.add_argument("--sources", choices=SOURCES, nargs="+", default=SOURCES)
        p.add_argument(
            "--refit-frames",
            action="store_true",
            help="Fit new evaluation maps for different meshes",
        )
        p.set_defaults(datasets=["tudl"], scales=[1.0])
    else:
        p.add_argument("--datasets", choices=COUNTS, nargs="+", default=list(COUNTS))
        p.add_argument(
            "--scales", type=float, choices=(0.85, 1.0, 1.15), nargs="+", default=[0.85, 1.15]
        )
        p.set_defaults(sources=["cad"], refit_frames=False)
    args = p.parse_args()
    if args.stage in ("infer", "run") and not args.wapr_cache:
        p.error("--wapr-cache is required for inference")
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")
    for l in [args.datasets, args.sources, args.scales]:
        if len(set(l)) != len(l):
            p.error("Duplicate conditions")
    return args


def conditions(a):
    for ds in a.datasets:
        cases = read(a.output / "targets" / (ds + ".json"))
        if len(cases) != COUNTS[ds]:
            raise ValueError("Run prepare for the full target list")
        for source in a.sources:
            for q in a.scales:
                key = f"{ds}/{source}/{q:.2f}"
                for c in cases[: a.limit]:
                    path = a.output / "predictions" / key / (name(c) + ".json")
                    yield c, source, q, path, source_file(a, c, source)


def infer(a, generated):
    from ctr.wapr_backend import WAPR

    backend = None
    for i, (c, source, q, out, f) in enumerate(conditions(a), 1):
        if out.exists():
            old = read(out)
            if (old["target"], old["source"], old["q"]) != (
                name(c),
                source,
                q,
            ) or "poses" not in old:
                raise ValueError(f"Incompatible prediction file: {out}")
            continue
        if backend is None:
            backend = WAPR(a.wapr_cache)
        result = predict(supply(f, q), observation(a.bop, c), backend, controls=not generated)
        write(out, dict(target=name(c), source=source, q=q, **result))
        if i == 1 or i % 25 == 0:
            print(i, name(c), source, q, flush=True)


def summarize(groups):
    rows = []
    for (dataset, src, q, method), items in groups.items():
        row = dict(
            dataset=dataset,
            source=src,
            scale=q,
            method=method,
            targets=len(items),
            valid=sum(int(r["valid"]) for r in items),
        )
        for key in items[0]:
            if key == "valid":
                continue
            values = [r[key] for r in items if r.get(key) is not None]
            col = "AR_pose_proxy_pct" if src != "cad" and key == "AR" else key
            row[col] = mean(values) if values else None
        rows.append(row)
    return rows


def report(a, generated):
    from .metrics import score

    groups = defaultdict(list)
    methods = MESH_METHODS if generated else CAD_METHODS
    for i, (c, source, q, out, f) in enumerate(conditions(a), 1):
        if not out.exists():
            raise FileNotFoundError(f"Incomplete run. Missing {out}")
        pred = read(out)
        if (pred["target"], pred["source"], pred["q"]) != (name(c), source, q):
            raise ValueError("Wrong prediction file")
        values = score(a.bop, c, source, f, pred["poses"], methods, a.renderer, a.refit_frames)
        for method, v in values.items():
            groups[c["dataset"], source, q, method].append(v)
            if not generated:
                if len(a.scales) > 1:
                    groups[c["dataset"], source, "mean", method].append(v)
        if i % 100 == 0:
            print("Scored", i, flush=True)
    rows = summarize(groups)
    group_key = "source" if generated else "dataset"
    for method in methods:
        selected = [
            r
            for r in rows
            if r["method"] == method and (generated or len(a.scales) == 1 or r["scale"] == "mean")
        ]
        avg = selected[0].copy()
        avg[group_key] = "Mean"
        for key in list(avg)[4:]:
            v = [r[key] for r in selected if r[key] is not None]
            avg[key] = sum(v) if key in ("targets", "valid") else (mean(v) if v else None)
        rows.append(avg)
    label = "generated" if generated else "bop"
    if a.refit_frames:
        label += "_refit"
    path = a.output / (label + ("_subset" if a.limit else "") + "_" + a.renderer + ".csv")
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Summary", path)
    for row in rows[-len(methods) :]:
        print(row["method"], round(row.get("AR", row.get("AR_pose_proxy_pct")), 3))


def main(generated):
    a = parse(generated)
    if a.stage in ("prepare", "run"):
        for ds in a.datasets:
            cases = prepare(a.bop, ds)
            write(a.output / "targets" / (ds + ".json"), cases)
            print(ds, len(cases), "targets", flush=True)
        if generated:
            for source in a.sources:
                for obj in (1, 2, 3):
                    f = source_file(a, {"obj": obj}, source)
                    if not f.is_file():
                        raise FileNotFoundError(f)
    if a.stage in ("infer", "run"):
        infer(a, generated)
    if a.stage in ("score", "run"):
        report(a, generated)
