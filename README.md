<h1 align="center">Test-Time Dimensional Calibration of Approximate 3D Models for 6D Object Pose Estimation</h1>

<p align="center">
  Pihong Hou<sup>1</sup> &nbsp;·&nbsp;
  Yongfang Zhang<sup>1,*</sup> &nbsp;·&nbsp;
  Wei Wang<sup>2</sup> &nbsp;·&nbsp; Wei Zhou<sup>2</sup> &nbsp;·&nbsp;
  Boxuan Ye<sup>3</sup> &nbsp;·&nbsp;
  Jiadong Tan<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Xi’an University of Technology &nbsp;&nbsp;
  <sup>2</sup> Midea Group &nbsp;&nbsp;
  <sup>3</sup> Imperial College London
</p>

<p align="center">
  <strong><a href="docs/assets/demo.mp4">Video (2:00)</a></strong> &nbsp;·&nbsp;
  <strong><a href="#calibration-and-evaluation">Code</a></strong> &nbsp;·&nbsp;
  <strong><a href="https://drive.google.com/file/d/1QDgOeLcosbti_4YjMK65FQufVTAON3oU/view?usp=sharing">Simulation assets</a></strong> &nbsp;·&nbsp;
  <strong><a href="#method">Method</a></strong> &nbsp;·&nbsp;
  <strong><a href="#experiments">Experiments</a></strong> &nbsp;·&nbsp;
  <strong><a href="#interactive-viewer">Interactive viewer</a></strong> &nbsp;·&nbsp;
  <strong><a href="docs/assets/records.zip">Results &amp; verification</a></strong>
</p>

<img src="docs/assets/teaser.png" width="100%" alt="T-LESS object 6 before and after calibration. Mean pose recall rises from 73.66% to 85.51%, simulated target completion from 23.77% to 70.04%, and pin assemblies from 11 to 28 out of 30.">

**A model can fit the visible surface yet misplace a hidden contact point.** From one masked RGB-D image, we calibrate the dimensions of a nominal CAD model or an image-generated mesh and estimate its 6D pose. The pose estimator stays frozen.

## Method

Consider a 100 mm thick object and a 120 mm thick model. Aligning the front faces still leaves the model center 10 mm too far from the camera and the hidden face 20 mm too far away. This ambiguity motivates estimating dimensions and pose separately before joint refinement.

1. **Propose dimensions.** Register the mesh to the depth observations to obtain uniform and axis-wise scale candidates.
2. **Recover the pose for each candidate.** Run the frozen visual estimator on each rescaled mesh, then rank the results by depth agreement, mask coverage and free space.
3. **Refine and transfer.** Jointly refine the selected dimensions and pose. Use the calibrated model frame to locate grasp contacts, support points and bore centers.

<p align="center"><a href="docs/assets/pipeline.png"><img src="docs/assets/pipeline.png" width="90%" alt="Depth registration, visual pose recovery, candidate selection and joint refinement"></a></p>

## Experiments

### Pose estimation with approximate models

| Reference geometry | Evaluation | WAPR | WAPR + calibration |
|:--|:--|--:|--:|
| Nominal CAD | Five BOP datasets, ±15% uniform scale, GT visible masks | 73.66% | **85.51%** |
| RGB meshes | TUD-L, four reconstruction settings | 50.51% | **58.48%** |
| RGB-D meshes | TUD-L, four reconstruction settings | 74.96% | **75.86%** |

The table reports mean pose average recall. Calibration improves all four RGB settings and two of the four RGB-D settings. [Per-scale scores](results/benchmark_table.json) · [Generated meshes](results/generated_meshes.csv) · [Pose overlays](docs/assets/comparisons.png)

### Single-image references in supermarket scenes

<a href="docs/assets/supermarket.png"><img src="docs/assets/supermarket.png" width="100%" alt="Beverage and fruit meshes with projected contours before and after calibration in four real views"></a>

Across 62 targets, using depth-span proposals raises mean silhouette IoU from 0.221 to 0.806 and reduces the median absolute depth residual from 15.85 to 2.39 mm. Both metrics describe the fit to the visible surface.

### One CAD model, three workpiece sizes

<a href="docs/assets/demo.mp4"><img src="docs/assets/assembly.gif" width="100%" alt="Unitree G1 grasping and transferring 80%, 100% and 120% workpieces side by side"></a>

The clips show grasp and transfer. The counts below each clip record successful assemblies over ten trials per size and method. In simulation, the same controller completes 23.77% of scheduled targets with WAPR and 70.04% with calibration across 20 tasks.

[Physical trials](results/physical_trials.csv) · [Simulation frames](docs/assets/workcells.png) · [Workcell results](results/workcells.csv) · [Tracking](results/tracking.csv)

### Simulation workcells

[**Download workcells-mujoco-3.3.2.zip from Google Drive (646 MiB)**](https://drive.google.com/file/d/1QDgOeLcosbti_4YjMK65FQufVTAON3oU/view?usp=sharing)

The archive contains 20 compiled MuJoCo 3.3.2 workcells and 1,280 paired trial states (64 per workcell). [Task summaries](results/workcells.csv) · [Visual comparisons](docs/assets/workcells.png)

## Calibration and evaluation

[Core method](ctr/calibration.py) · [BOP evaluation](eval/eval_bop.py) · [Generated meshes](eval/eval_generated_meshes.py) · [Setup and data](REPRODUCE.md)

The commands below run inference and scoring after the [external dependencies and assets](REPRODUCE.md) are in place. Add `--limit 1` for the first target of each selected condition.

```sh
# Main table · five datasets, 0.85× and 1.15× CAD scales
python -m eval.eval_bop run --bop datasets --wapr-cache weights --output runs/bop

# Generated references · eight settings on TUD-L
python -m eval.eval_generated_meshes run --bop datasets --meshes generated-models --wapr-cache weights --output runs/generated
```

Each runner supports separate target preparation, inference and scoring. Completed predictions are reused on restart. The generated-reference evaluation uses the supplied meshes and reports CAD-frame pose recall separately from the fit of the reconstructed surface.

## Interactive viewer

Download the repository, extract it and open [`docs/index.html`](docs/index.html) in a browser. Drag the divider to compare CAD projections, vary the thickness of a model, switch between benchmark scales and inspect individual supermarket scenes. The viewer and video run locally without a web server.

## Reproduce the reported aggregates

Run the following command from the repository root with Python 3.9 or later.

```sh
python verify_results.py
```

The script checks 14 aggregates against the included records using the Python standard library. See [expected output](expected_output.txt) or download the [standalone verification archive](docs/assets/records.zip).

<details>
<summary>Rebuild the viewer data and poster</summary>

```sh
python tools/build_scores.py
python -m pip install playwright
python -m playwright install chromium
python tools/render_poster.py
```

The data builder refreshes both download archives and checks that the reported two-scale means agree with the rounded per-scale scores to within 0.01 percentage points. The poster exporter uses the local viewer and the included figures.

</details>

**Corresponding author** &nbsp; [Yongfang Zhang](mailto:xautzyf2023@163.com) · Xi’an University of Technology

