from pathlib import Path
import csv, json, zipfile, subprocess, sys

root = Path(__file__).resolve().parents[1]
docs = root / "docs"


def csvrows(f):
    with (root / "results" / f).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def build():
    proc = subprocess.run(
        [sys.executable, str(root / "verify_results.py")],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.strip() == (root / "expected_output.txt").read_text().strip()
    bop = json.loads((root / "results/benchmark_table.json").read_text())["rows"]
    meshes = []
    for r in csvrows("generated_meshes.csv"):
        if (
            r["views"] == "600"
            and r["object_id"] == "all"
            and r["source"] not in ("gt_cad", "All", "RGB", "RGB-D")
            and r["method"] in ("native", "ours", "no_joint")
        ):
            meshes.append(
                [
                    r["source"],
                    r["method"],
                    *[
                        float(r[x])
                        for x in ("size_mae_pct", "AR_pose_proxy_pct", "AR_VSD_actual_surface_pct")
                    ],
                ]
            )
    assert len(bop) == 15 and len(meshes) == 24
    means = csvrows("bop_means.csv")
    for avg in means:
        pairs = [r for r in bop if r["q"] != 1 and avg["dataset"] in ("Mean", r["dataset"])]
        for key in ["WAPR", "Proposed"]:
            assert abs(sum(r[key] for r in pairs) / len(pairs) - float(avg[key])) < 0.01001
    figures = {
        "bop": bop,
        "means": means,
        "meshes": meshes,
        "sim": csvrows("workcells.csv"),
        "pins": csvrows("physical_trials.csv"),
    }
    (docs / "scores.js").write_text(
        "window.study = " + json.dumps(figures, ensure_ascii=True, indent=1) + ";\n",
        encoding="utf-8",
    )
    with zipfile.ZipFile(
        docs / "assets" / "records.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in [
            root / "verify_results.py",
            root / "expected_output.txt",
            *sorted((root / "results").glob("*")),
        ]:
            if path.suffix in (".md", ".py", ".txt", ".csv", ".json"):
                archive.write(path, path.relative_to(root))


def package_source():
    root = Path(__file__).resolve().parents[1]
    selected = [root / "REPRODUCE.md", root / "requirements.txt"]
    for folder, pattern in [("ctr", "*.py"), ("eval", "*.py"), ("configs", "*.json")]:
        selected.extend(sorted((root / folder).glob(pattern)))
    selected.extend([root / "verify_results.py", root / "expected_output.txt"])
    selected.extend(
        sorted(p for p in (root / "results").iterdir() if p.suffix in {".json", ".csv"})
    )
    with zipfile.ZipFile(root / "docs/assets/ctr-source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in selected:
            z.write(f, f.relative_to(root))


if __name__ == "__main__":
    build()
    package_source()
