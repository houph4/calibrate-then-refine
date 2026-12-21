# Reproducing the pose experiments

Run commands from the repository root. The two protocols share [the calibration pipeline](ctr/calibration.py). Both take one RGB-D observation and one visible mask per target. The generated-reference experiment starts with reconstructed meshes. Training the pose estimator, running the mesh generators and running the robot workcells are outside these commands.

## Environment

Use Python 3.10 or 3.11. Install a CUDA build of PyTorch and torchvision compatible with your GPU, [WAPR](https://github.com/WangYuLin-SEU/WAPR) with its pose dependencies, [nvdiffrast](https://github.com/NVlabs/nvdiffrast) with the matching CUDA toolkit, and the [BOP toolkit](https://github.com/thodan/bop_toolkit). The toolkit's `bop_toolkit_lib` must be importable. Use WAPR 0.0.11 with the PyTorch backend and the nvdiffrast renderer. The tested interfaces use PyTorch 2.5.1, CUDA 11.8 and nvdiffrast 0.3.3.

```sh
python -m pip install -r requirements.txt
python -m eval.eval_bop --help
python -m eval.eval_generated_meshes --help
```

Obtain WAPR weights from the upstream project. The runner compares all four files with [the checkpoint manifest](configs/weights.json). A portable directory layout is shown below. Replace the example paths in the commands as needed.

```text
weights/cache/weights/{wapr_w_mask,wapr_wo_mask,sapr,wbps}.pth
datasets/
  lmo/       icbin/       tudl/       ycbv/       tless/
    test_targets_bop19.json
    models/             # models_cad/ for T-LESS
    models_eval/
    test/               # test_primesense/ for T-LESS
      000001/           # example scene
        rgb/   depth/   mask_visib/
        scene_camera.json   scene_gt.json   scene_gt_info.json
generated-models/
  sam3d_rgb/            # one directory per source
    obj_000001.ply   obj_000002.ply   obj_000003.ply
```

Download the [BOP datasets](https://bop.felk.cvut.cz/datasets/) with the 2019 targets, models, camera parameters and test annotations. Each dataset has its own target file, model directories and scenes. Keep the original mesh frame, texture assets and millimeter units. A separate LM-O test folder can be supplied in `CTR_LMO_TEST`.

## Main table · nominal CAD

```sh
python -m eval.eval_bop run --bop datasets --wapr-cache weights --output runs/bop
```

The default averages the two mismatched scales, 0.85 and 1.15. There are 14,377 targets per scale across LM-O, T-LESS, TUD-L, IC-BIN and YCB-V. The final mean weights datasets equally. Run the 1.00× control separately to keep it out of that mean.

```sh
python -m eval.eval_bop run --bop datasets --wapr-cache weights --output runs/control --scales 1.00
```

For a one-target check, append `--datasets tudl --scales 0.85 --limit 1`. The main CSV is `bop_cpu.csv`. A limited run adds `_subset` to the name. The `cpu` suffix identifies the scoring rasterizer. Inference still requires CUDA.

| CSV method | Model and pose estimation |
|---|---|
| wapr | WAPR-12 on the supplied mesh |
| wapr_rigid | WAPR-12 followed by pose-only refinement |
| wapr24 | WAPR-24+ with 8 × 3 hypotheses and 6 + 4 updates |
| scalar | WAPR-12 after isotropic registration |
| scalar_rigid | Scalar estimate followed by pose-only refinement |
| xyz | WAPR-12 after axis-wise registration |
| ours | Visual pose recovery for eight dimension candidates, visibility ranking and 60 joint optimization steps |

The [geometry settings](configs/calibration.json) come from the archived experiment configuration. Per-target predictions retain the candidate scales, poses, visibility scores and selected initialization. The [paper tables](results/) remain separate from new runs.

## Generated meshes · TUD-L

Each source uses three PLY files covering 600 targets. The eight source names combine `sam3d`, `mvsam3d`, `recgen_single` or `recgen_multi` with `_rgb` or `_rgbd`. Put the 24 original meshes under `generated-models/`. The [mesh checksums](configs/generated_meshes.json) identify the files used with the archived evaluation transforms. The mesh binaries, BOP datasets and model weights are external assets.

```sh
python -m eval.eval_generated_meshes run --bop datasets --meshes generated-models --wapr-cache weights --output runs/generated
```

Append `--sources sam3d_rgb --limit 1` for a quick check. The output `generated_cuda.csv` compares WAPR, the selected candidate before joint refinement and the final calibration. Each mesh uses one [fixed frame map](configs/generated_frames.json) for all target views and methods. Only the scorer reads this map. For independently reconstructed meshes, pass `--refit-frames` and use a new output directory. The scorer fits new mesh-to-CAD similarities, so this is a separate experiment.

- **Pose AR** evaluates rigid poses in the benchmark CAD frame. For generated references, `AR_pose_proxy_pct` is a diagnostic based on that evaluation-only frame map.
- **Surface VSD** renders the actual generated mesh with its predicted scale. It measures agreement with the observed surface independently of the CAD-frame pose diagnostic.
- **Size MAE** compares the sorted dimensions of minimum oriented bounding boxes. The CSV reports relative error in percent for valid estimates.

## Stages and resumption

Replace `run` with `prepare`, `infer` or `score` to execute one stage at a time. Keep the same selection and output directory. The cache resumes completed target files. Use a fresh directory when changing models, code, masks or settings. The scorer refuses incomplete runs. Explicit failed estimates receive zero recall.

Preparation uses BOP object IDs, requested instance counts and visibility to select masks. It saves identifiers without ground-truth poses. The calibration code receives the perturbed mesh, RGB, depth in meters, camera intrinsics and mask. Predictions store translation in millimeters. Scoring uses the unscaled reference CAD and the original pose annotations.

VSD uses a 15 mm visibility tolerance. The BOP thresholds run from 0.05 to 0.50 for VSD and diameter-normalized MSSD, and from 5 to 50 pixels at a width of 640 for MSPD. AR averages the three recalls. The default scoring renderer is CPU for nominal CAD and CUDA for generated meshes. Use `--renderer cpu` for a CPU diagnostic on existing generated predictions. Rasterization differences can affect scores at object boundaries.

For a lightweight check of the stored paper summaries, run `python verify_results.py`. This only requires the Python standard library.

