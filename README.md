# U-Net — Skin Lesion Segmentation (ISIC 2018 Task 1), PyTorch

This repository contains the U-Net arm of the study that compares segmentation architectures (YOLO26-seg, U-Net,
SAM 3) on ISIC 2018 Task 1. It runs the **same 5-phase protocol, metrics, evaluation resolution, efficiency
profiling and output schema as `sandbox_yolo26` and `sandbox_sam3`**, so the three pipelines can be compared
directly and analysed with the same notebooks.

---

## Paper (VISAPP 2027)

This repository holds the U-Net arm of:

> A. V. de M. Rodrigues, R. B. Oliveira, F. de B. Vidal.
> **SAM 3 vs. Lightweight Architectures in Dermoscopic Image Segmentation: A Controlled Evaluation of Segmentation
> Quality, Deployment Efficiency, and Cross-Validation Bias.**
> VISAPP 2027, 22nd International Conference on Computer Vision Theory and Applications, SCITEPRESS.

The three arms of the paper are [`sandbox_unet`](https://github.com/antonio-vmoura/sandbox_unet) (U-Net),
[`sandbox_yolo26`](https://github.com/antonio-vmoura/sandbox_yolo26) (YOLO26-seg n, s, m, l, x) and
[`sandbox_sam3`](https://github.com/antonio-vmoura/sandbox_sam3) (SAM 3). In each of them, the code and the files of
the paper are frozen as the git tag `visapp2027` (`git checkout visapp2027`):
[U-Net](https://github.com/antonio-vmoura/sandbox_unet/tree/visapp2027),
[YOLO26-seg](https://github.com/antonio-vmoura/sandbox_yolo26/tree/visapp2027),
[SAM 3](https://github.com/antonio-vmoura/sandbox_sam3/tree/visapp2027).

```bibtex
@inproceedings{rodrigues2027sam3,
  author    = {Rodrigues, Ant{\^o}nio Vinicius de M. and Oliveira, Roberta B. and Vidal, Flavio de Barros},
  title     = {{SAM 3} vs. Lightweight Architectures in Dermoscopic Image Segmentation: A Controlled Evaluation
               of Segmentation Quality, Deployment Efficiency, and Cross-Validation Bias},
  booktitle = {Proceedings of the 22nd International Conference on Computer Vision Theory and Applications
               (VISAPP 2027)},
  publisher = {SCITEPRESS},
  year      = {2027}
}
```

> **TODO (authors):** pages, volume and DOI will be added here when SCITEPRESS publishes the proceedings.

### Where each table and figure comes from

The paper's numbers are in the files below; no file of these repositories copies a table or figure of the paper. In
the table, **U**, **Y** and **S** are the `reproducibility/pipeline_final_v1/` packages of
[`sandbox_unet`](https://github.com/antonio-vmoura/sandbox_unet/tree/visapp2027/reproducibility/pipeline_final_v1),
[`sandbox_yolo26`](https://github.com/antonio-vmoura/sandbox_yolo26/tree/visapp2027/reproducibility/pipeline_final_v1)
and [`sandbox_sam3`](https://github.com/antonio-vmoura/sandbox_sam3/tree/visapp2027/reproducibility/pipeline_final_v1)
(pipeline outputs of the five phases), and **V** is
[`sandbox_yolo26/reproducibility/visapp2027/`](https://github.com/antonio-vmoura/sandbox_yolo26/tree/visapp2027/reproducibility/visapp2027)
(per-image cross-validation scores and post-hoc analyses of the three arms). Each folder's README gives the columns
of its files.

| Paper | Files | Produced by |
|---|---|---|
| Table 1, test quality (FP32) | U, Y, S: `results/summary/test_accuracy.csv` (rows `precision` = `fp32`; columns `jsi_mean`, `jsi_ci95_low`, `jsi_ci95_high`, `dsc_mean`, `jsi_thr_mean`, `biou_mean`, `nsd_mean`, `hd95_mean`, `hd95_median`, `n_empty_pred`); per-image scores in `results/phase5_test/per_image/` | `evaluate_test_set.py` and `build_final_report.py` of each arm |
| Table 2, CV and test JSI, overall and per acquisition format | V: `report_data/r12_posthoc/cv_vs_test_gap.csv` (all images) and `report_data/r12_posthoc/format_cv_test_gap.csv` (per format, with the image counts) | V: `report_scripts/r12_posthoc_analyses.py`, from the per-image CV scores (V: `report_data/r12_cv_per_image/`) and the per-image test scores (U, Y, S) |
| Table 3, HPO on validation and test | validation fitness gain: U, Y, S: `results/phase3_hpo/<model>/tune_results.csv` (column `fitness`, best trial minus the first, default trial); ΔJSI and CI: U, Y, S: `results/summary/hpo_gain.csv`; Baseline and Optimized JSI and "Optimized better on": V: `report_data/r14_revision/hpo_per_image_wins.csv` | Phase 3 search of each arm; `build_final_report.py`; V: `report_scripts/r14_test_qualitative_figure.py` (its first step) |
| Table 4, paired comparisons of the Optimized variants | V: `report_data/r18_camera_ready/pairwise_optimized_full_precision.csv` | V: `report_scripts/r18_pairwise_full_precision.py`, from the per-image test scores; the same comparisons are computed by `analysis/04_cross_architecture_results.ipynb` |
| Table 5, inference efficiency (Optimized) | U, Y, S: `results/summary/efficiency.csv` (columns `params_fused` for the U-Net and YOLO26-seg and `params` for SAM 3, `gflops`, `fwd_median_ms`, `e2e_dataset_median_ms`, `e2e_dataset_p95_ms`, `e2e_fps`, `vram_process_peak_mb`); raw timings in `results/efficiency/` | `benchmark_efficiency.py` and `build_final_report.py` of each arm |
| Table 6, test JSI by lesion-area quintile | V: `report_data/r12_posthoc/quintile_jsi_biou.csv` (set `test_baseline`) and `report_data/r12_posthoc/quintile_bounds.csv` | V: `report_scripts/r12_posthoc_analyses.py` |
| Table 7, published results and this study | rows of this study: U, Y, S: `results/summary/phase2_cv_pixel.csv` (CV, Baseline) and `results/summary/test_accuracy.csv` (test, Optimized, FP32) | the published rows come from the cited papers and cannot be rebuilt from these repositories |
| Figure 1, five-phase protocol | none (a diagram) | the phases are run by `run_pipeline.sh`, `run_pipeline_unet.sh` and `run_pipeline_sam3.sh` |
| Figure 2, test JSI against end-to-end latency | V: `report_data/r12_posthoc/pareto_front.csv` (points and Pareto front, FP32 and FP16); U, Y, S: `results/summary/test_accuracy.csv` and `results/summary/efficiency.csv` | the plotting script is not included |
| Figure 3, qualitative test predictions | per-image JSI of the shown images: U, Y, S: `results/phase5_test/per_image/optimized_<model>_fp32.csv` | V: `report_scripts/r14_test_qualitative_figure.py` picks the images (seed 0) and draws the figure; it needs the ISIC test images and the predicted masks of Phase 5, which are not included |

Analyses in the text (post-hoc unless the paper says otherwise):

| Paper | Files |
|---|---|
| Section 3, dataset (acquisition formats, downscaled images, fidelity of the resized masks) | Y: `dataset/manifest_<split>.csv` (`orig_w`, `orig_h`, `width`, `height`, `resample_dsc`) and `dataset/meta.json`; V: `report_data/r13_shift/acquisition_format_shares.csv` |
| Sections 5.1 and 6.2, median JSI; Section 6.2, share of images at or above the challenge cut-off; Sections 5.3 and 6.3, images below a DSC of 0.5 | V: `report_data/r03_failure_counts.csv` and `report_data/r15_round6/cutoff_shares.csv` |
| Section 5.2, low-resolution images, CV re-weighted to the test mix, family comparisons in CV and per format | V: `report_data/r12_posthoc/size_strata.csv`, `cv_reweighted_to_test_size_mix.csv`, `quintile_sam3_minus_other.csv`, `format_sam3_minus_other.csv`, `cv_vs_test_gap.csv`; `report_data/r13_shift/cv_unet_minus_yolo.csv` |
| Section 5.3, last checkpoints of the YOLO26-seg runs | not included: computed by re-evaluating the `last.pt` checkpoints, which are not published |
| Section 5.4, Friedman test | `analysis/04_cross_architecture_results.ipynb` (with `analysis/results_aggregator.py`), from the summaries and per-image test scores of U, Y, S |
| Section 5.5, FP16 against FP32 on SAM 3; Pareto front | V: `report_data/r13_shift/fp16_vs_fp32_per_image.csv`, `report_data/r12_posthoc/pareto_front.csv` |
| Sections 5.1 and 5.5, training cost of Phases 1 to 4 (GPU-hours) | U, Y, S: `results/summary/training_cost.csv` (`train_hours` of Phases 1, 2 and 4) and, for Phase 3, `completed_trials` of `results/phase3_hpo/<model>/hpo_state.json` x epochs per trial (30; 10 for SAM 3) x `sec_per_epoch` of the Phase 3 row. For YOLO26-seg the Phase 3 row of `training_cost.csv` counts only the trial folders left on disk (see the package README), so its `train_hours` is lower than this product |
| Section 5.6, U-Net output-path oracle | `unet/oracle_resolution_ceiling.py` of `sandbox_unet` (needs only the prepared dataset; its outputs are not in the package) |
| Section 5.6, CV quintiles and their Holm-adjusted tests | V: `report_data/r12_posthoc/quintile_sam3_minus_other.csv`, `report_data/r13_shift/quintile_holm.csv`, `report_data/r13_shift/area_trend_within_size_class.csv` |
| Section 6.3, confidence-gated cascade (threshold chosen on CV) | V: `report_data/r12_posthoc/cascade_cv_calibrated.csv`, `cascade_cv_curves.csv`, `report_data/r13_shift/gate_confidence_shift.csv` |
| Section 6.4, HPO effect on the 640 x 480 test images | V: `report_data/r13_shift/hpo_effect_by_size_class.csv` |
| Section 6.5, per-image oracle of the seven systems and shared failures | V: `report_data/r12_posthoc/oracle_complementarity.csv` |

---

## Reproducibility package (pipeline_final_v1, VISAPP 2027)

The fold manifests, dataset split manifests and result files of the pipeline_final_v1 experiments of this arm (the U-Net arm of the VISAPP 2027 paper) are in [`reproducibility/pipeline_final_v1/`](reproducibility/pipeline_final_v1/). They cover all five phases, the per-image test scores, the efficiency benchmark and the summary tables. Its README describes how each file was produced, the columns of every CSV, what is not included, and how to regenerate the folds and re-run the evaluation. The cross-validation folds (`folds/folds.csv`) are identical in this repository, `sandbox_yolo26` and `sandbox_sam3`. The per-image cross-validation scores of the three arms, which the pipeline did not write, and the post-hoc analyses of the paper are in [`sandbox_yolo26/reproducibility/visapp2027/`](https://github.com/antonio-vmoura/sandbox_yolo26/tree/visapp2027/reproducibility/visapp2027).

---

## What makes the comparison with YOLO26 fair

| Aspect | How it is guaranteed |
|---|---|
| **Same data** | Phase 0 builds the U-Net cache **from the YOLO26 dataset itself** (same images, same train/val/test split — 2,594/100/1,000, the official split — same official masks). Every sample is addressed by its ISIC ID. |
| **Same CV folds** | The CV pool is in YOLO26's order and uses YOLO26's K-Fold algorithm (NumPy `RandomState(0)`, no scikit-learn) → **identical folds** (verified). |
| **Same metrics, ground truth and resolution** | `unet/segmentation_metrics.py` is a **byte-identical copy** of YOLO26's. Predictions (256×256) are upsampled to the original dataset resolution and scored against the official ISIC mask (`masks/<id>.png` of the YOLO26 dataset), the ground truth of the three pipelines. |
| **Same profiling** | `benchmark_efficiency.py` is derived from YOLO26's: same `torch.cuda.Event` timing, statistics, steady-state VRAM, contention checks and JSON schema; same PyTorch version. |
| **Same software stack** | The Docker image pins `torch==2.5.1` / `torchvision==0.20.1` (cu121) like YOLO26, plus `optuna==5.0.0`. |

**Resolution ceiling.** `unet/oracle_resolution_ceiling.py` passes the reference masks themselves, resized to
256×256, through the U-Net inference path (bilinear upsampling to dataset resolution, threshold 0.5) and scores
them like a prediction: the maximum achievable at the U-Net's input resolution (outputs in
`logs/<pipeline>/oracle_ceiling/`).

---

## The 5-phase protocol

| Phase | What | Data | Script(s) |
|---|---|---|---|
| **0 — Data cache** | 256×256 arrays from the YOLO26 dataset; strictly binary masks; ID manifests; SHA-256 provenance | train / val / test | `prepare_dataset.py` |
| **1 — Baseline** | Base setup + **Keras-baseline default** hyperparameters | train / val | `train_baseline_models.py` |
| **2 — Baseline CV** | 5-fold CV with the Phase 1 configuration; DSC/JSI per fold at dataset resolution | train ∪ val pool (**test excluded and verified**) | `train_cv_unet.py`, `consolidate_cv_results_unet.py`, `evaluate_cv_pixels.py` |
| **3 — HPO** | Optuna TPE, **seeded per proposal**, fault-tolerant and resumable | train / val | `tune_unet.py`, `check_hpo_validity.py` |
| **4 — Optimised** | Same base setup + Phase 3 hyperparameters | train / val | `train_optimized_unet.py` |
| **5 — Test set** | Baseline **and** Optimised: DSC, JSI, ISIC thresholded JSI, sensitivity, specificity, Boundary IoU, NSD, HD95 with bootstrap 95 % CI (FP32 + FP16); batch-1 efficiency — median/P95 latency, FPS, peak VRAM (FP32 + FP16); final report | **test** (only here) | `evaluate_test_set.py`, `benchmark_efficiency.py`, `build_final_report.py` |

Everything is orchestrated by **`run_pipeline_unet.sh`**; the protocol is defined once in **`unet/common.py`**.

### Base setup vs. tuned hyperparameters

**Baseline = base setup + default hyperparameters; Optimised = base setup + tuned hyperparameters.** The
base setup is identical in every phase and can never be overridden by a tuned file or a search space:

| Base setup (fixed) | Value |
|---|---|
| Architecture | U-Net of the original Keras baseline: 16 base filters, ReLU, BatchNorm, 4 levels + bottleneck (2,161,649 parameters) |
| Optimiser / schedule | AdamW (decoupled weight decay ≡ Keras `Adam(weight_decay)`), eps 1e-7, β2 0.999, constant LR |
| Loss | BCE + soft Dice (original Keras `bce_dice_loss`) |
| Input / batch | 256×256, batch 16 |
| Budget | 120 epochs, no early stopping (patience 120; HPO trials: 30 epochs, patience 30); `best.pt` = best validation JSI |
| Numerics | FP32 (`amp=False`), seed 0, deterministic algorithms |

| Tuned (Phase 3) | Default (Baseline) | Search range |
|---|---|---|
| `lr0` | 1e-3 | [1e-4, 1e-2] log |
| `weight_decay` | 0 | [1e-6, 1e-3] log *(the default 0 lies outside the log range; the first trial is clipped to 1e-6)* |
| `beta1` | 0.9 | [0.80, 0.95] |
| `dropout` | 0.1 | [0.10, 0.40] |
| `degrees` (rotation) | 15 | [0, 45] |
| `translate` (shift) | 0.1 | [0, 0.20] |
| `scale` (zoom) | 0.1 | [0, 0.30] |
| `fliplr` / `flipud` (probabilities) | 0.5 / 0.5 | [0, 0.50] |

The augmentation re-implements the original Keras `ImageDataGenerator` jointly on image and mask, with one
deliberate fix: **masks are warped with nearest-neighbour interpolation and stay binary** (the Keras pipeline
interpolated them bilinearly into soft labels).

### Faithful port of the Keras model

`unet/model.py` reproduces the Keras U-Net layer by layer (Keras BatchNorm momentum/epsilon, `he_normal` and
`glorot_uniform` initialisation, Keras "same" alignment of the transposed convolutions). With weights copied
from the original Keras model the PyTorch output is **identical (max difference 0.0)** and the parameter
count matches exactly.

### Reproducibility and fault tolerance

* **Bit-exact resume.** `last.pt` stores the model, optimiser, epoch, early-stopping state and all RNG states;
  data order and augmentation are pure functions of (seed, epoch, sample). A training run killed at any point
  and resumed is **bit-identical** to an uninterrupted one (verified on CPU and GPU, also with 0 vs. 8 workers).
  `results.csv` is rebuilt from the checkpoint on resume.
* **Model selection.** The epoch with the highest validation per-image mean JSI (the ISIC ranking metric) is
  `best.pt`; reported validation metrics are always those of that epoch.
* **HPO.** `hpo_state.json` (same schema as YOLO26) is checkpointed before every trial; interrupted trials
  are resumed **including their training**; failed trials are retried with identical parameters (≤ 2 times);
  GPU failures exit with code 75 and are retried by the orchestrator; the proposal of each trial is recorded
  and re-verified; changes of search space, base setup, seed, data or library versions are refused.
* **Locks** (POSIX `lockf`) prevent two processes from writing the same run; orphaned DataLoader workers of a
  killed process cannot hold them.
* `--force` never deletes: previous outputs are moved to `*.bak-<UTC>`.
* **Statistics:** CV mean ± sample SD (ddof = 1); test per-image mean with seeded bootstrap 95 % CI; HPO gain
  as paired per-image difference with bootstrap CI and Wilcoxon signed-rank test.

---

## Data (ISIC 2018 Task 1)

The images and masks are not in this repository. Phase 0 of this arm builds its dataset from the dataset that Phase 0
of `sandbox_yolo26` writes from the official ISIC 2018 Task 1 release (`../sandbox_yolo26/datasets/isic2018_task1_official`,
mounted read-only at `/workspace/yolo26_dataset`, see the `docker run` command below). Download the six ISIC 2018 Task 1 archives
and build that dataset first, as described in the section
[Data (ISIC 2018 Task 1)](https://github.com/antonio-vmoura/sandbox_yolo26#data-isic-2018-task-1) of `sandbox_yolo26`
(download page: <https://challenge.isic-archive.com/data/#2018>). The data keep the terms of use of the ISIC challenge.

## ISIC 2018 Task 2 (lesion attributes) — Phase 0

`prepare_dataset.py --task 2` builds a **multi-label** cache from the Task 2 YOLO26 dataset (built first with
YOLO26's `prepare_dataset.py --task 2`; mount it at `/workspace/yolo26_dataset_task2`): `masks.npy` has shape
N × 256 × 256 × **5**, one independent binary channel per attribute (`pigment_network`, `negative_network`,
`streaks`, `milia_like_cyst`, `globules`) — attributes may overlap, so the channels are not mutually exclusive.
Output: `datasets/isic_2018_task2_unet256`; same 2,594 / 100 / 1,000 images asserted.

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$(pwd)/datasets:/workspace/datasets" -v "$(pwd)/unet:/workspace/unet" \
    -v "$(pwd)/../sandbox_yolo26/datasets/isic2018_task2_official:/workspace/yolo26_dataset_task2:ro" \
    -w /workspace/unet --entrypoint python unet_ft prepare_dataset.py --task 2
```

`--task 1` is the default everywhere (the orchestrator and `wait_gpu_unet.sh` run Task 1); **Phases 1–5 currently
implement Task 1 only** (a 5-channel output head with per-channel sigmoid and per-attribute metrics are needed for
Task 2).

## Running the pipeline

### Build the image

```bash
docker build -t unet_ft .
```

### Full run (all phases)

```bash
GPU=1                                  # host GPU index
PIPELINE_NAME="pipeline_final_v1"

mkdir -p "logs/${PIPELINE_NAME}"     # the terminal log goes inside the pipeline folder
docker run --gpus "\"device=${GPU}\"" -it --rm --ipc=host \
    --user "$(id -u):$(id -g)" \
    -e HOME=/workspace/cache -e TORCH_HOME=/workspace/cache/torch \
    -e GPU_DEVICE=0 -e PIPELINE_NAME="${PIPELINE_NAME}" \
    -e YOLO_DATA_YAML=/workspace/yolo26_dataset/data.yaml \
    -v "$(pwd)/datasets:/workspace/datasets" \
    -v "$(pwd)/../sandbox_yolo26/datasets/isic2018_task1_official:/workspace/yolo26_dataset:ro" \
    -v "$(pwd)/logs:/workspace/logs" \
    -v "$(pwd)/unet:/workspace/unet" \
    -v "$(pwd)/run_pipeline_unet.sh:/workspace/run_pipeline_unet.sh:ro" \
    -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro \
    unet_ft \
    bash /workspace/run_pipeline_unet.sh \
    2>&1 | tee "logs/${PIPELINE_NAME}/terminal_$(date -u +%Y%m%dT%H%M%SZ).log"
```

* The YOLO26 dataset is mounted **read-only** (it is the source of truth) at `/workspace/yolo26_dataset`, a
  sibling of the `datasets` mount — never inside it: a mount nested in a bind mount makes Docker create an
  empty, root-owned mount-point folder on the host (`datasets/isic_2018_task1_yolo26/`; delete it with
  `sudo rmdir` if an older command created it). The Phase 0 cache is written to `datasets/isic_2018_task1_unet256/`.
* Inside the container the selected GPU is index `0` (hence `GPU_DEVICE=0`).
* If the run is interrupted for any reason, **run the same command again** — it resumes.

### Common variations (arguments after `bash /workspace/run_pipeline_unet.sh`)

```bash
--phases "3 4 5"                # a subset of phases
--dry-run                       # print the commands only
--epochs 3 --patience 2         # SMOKE TEST ONLY (applied to Phases 1, 2 and 4 together)
--bench-device 0                # GPU used for Phase 5 (default: --device)
--pipeline-name pipeline_final_v2   # a fresh, isolated study
--force                         # start the selected phases over (old outputs → *.bak-<UTC>)
```

Environment overrides (defaults): `CV_K_FOLDS=5`, `CV_SEED=0`, `HPO_ITERATIONS=30`, `HPO_EPOCHS_PER_TRIAL=30`,
`HPO_PATIENCE=30`, `HPO_MAX_RETRIES=5`, `HPO_RETRY_WAIT=600`, `EVAL_PRECISIONS="fp32 fp16"`, `YOLO_DATA_YAML`,
`CACHE_DIR`, `LOGS_ROOT`, `PROJECT`.

Exit codes: `0` success · `75` the HPO gave up after repeated GPU failures (fix the driver and re-run to
resume) · otherwise the exit code of the failing step (log in `pipeline_runs/<UTC>/`).

### Waiting for an idle GPU

```bash
GPU_DEVICE=1 ./wait_gpu_unet.sh     # polls nvidia-smi, then launches the docker command above
```

---

## Phase 5 — what exactly is measured

**Accuracy (`evaluate_test_set.py`)** — test split only, batch 1, FP32 (primary) and FP16. The 256×256
probability map is upsampled bilinearly to dataset resolution and thresholded at 0.5; per image: DSC, JSI, ISIC
thresholded JSI (`JSI < 0.65 → 0`), sensitivity, specificity, accuracy (empty prediction → 0, never skipped),
and the boundary metrics Boundary IoU, NSD and HD95 (as YOLO26).
Same aggregates and JSON/CSV schema as YOLO26; YOLO26's Ultralytics-only instance metrics (box/mask mAP, P, R,
F1) are present as `NaN`.

**Efficiency (`benchmark_efficiency.py`)** — batch 1, one GPU, each configuration in a fresh process:

* forward latency of the **fused** U-Net (BatchNorm folded, as Ultralytics' `fuse()` for YOLO26) on
  1×3×256×256 with `torch.cuda.Event` (2,000 warm-up + 500 timed; 2,000 so the GPU reaches its boost clock — one forward takes ≈ 1.6 ms); end-to-end latency of the deployed pipeline
  (test image at dataset resolution → resize → forward → upsample → threshold → mask on the host) with `perf_counter` (20 + 200);
* mean, SD, median, P90/P95/P99, FPS = 1000 / mean;
* **Driver-level VRAM**: `vram_process_peak_mb` = device memory held by the benchmark process at the end of the
  forward / end-to-end loops (CUDA context, kernels and allocator cache included; `nvidia-smi` delta) and
  `vram_cuda_context_mb` — the memory a deployment GPU must provide, next to the allocator peak (the model).
* **`end_to_end_dataset`**: the end-to-end pipeline once on each of the first 100 test images sorted by ISIC ID
  (the same images in the three repositories; `--e2e-images`), after one untimed pass — median/P95 over real,
  varying inputs. The real-time criterion in the notebooks uses its P95.
* steady-state peak VRAM after warm-up (cuDNN autotune workspaces excluded and reported separately), weight
  VRAM, host RAM;
* parameters (2,161,649; fused 2,158,705), GFLOPs (2 × MACs, thop) at the native 256×256 input (6.40) and,
  for a resolution-matched comparison with YOLO26, at 640×640 (`gflops_640`, 40.0);
* contended runs (another process holding > 100 MiB on the GPU before or after the benchmark) are flagged — re-run them on an idle GPU.

Note for the comparison: the U-Net is benchmarked at its native 256×256 input, YOLO26 at 640×640; report
both `gflops` and `gflops_640`.

---

## Output layout

```
logs/pipeline_final_v1/
├── phase1_baseline/unet_baseline/          weights/{best,last}.pt, results.csv, run_state.json
├── phase2_cv_baseline/unet/                splits_manifest.json, runs/fold_<k>/, metrics_per_fold.csv,
│                                           metrics_summary.json, pixel_metrics_per_fold.csv, pixel_metrics_summary.json
├── phase3_hpo/tune_unet/                   tune_results.csv, best_hyperparameters.yaml, hpo_state.json,
│                                           optuna_study.db, trials/trial_<i>/
├── phase4_optimized/unet_optimized/        weights/, results.csv, run_state.json, tuned_hyperparameters.yaml
├── phase5_test/{accuracy, per_image, masks, efficiency}/
├── summary/                                phase1_val, phase2_cv_baseline, phase2_cv_pixel, phase4_val,
│                                           test_accuracy, efficiency, hpo_gain, final_results (.csv/.json)
├── figures/  tables/                       written by the notebooks
└── pipeline_runs/<UTC>/                    pipeline.log + one log per step
```

The `summary/` files have **exactly the same columns as YOLO26's**.

## Project structure

```
sandbox_unet/
├── run_pipeline_unet.sh   wait_gpu_unet.sh   Dockerfile
├── unet/
│   ├── common.py              # base setup, default HPs, protocols, paths, locks
│   ├── prepare_dataset.py     # Phase 0
│   ├── model.py               # PyTorch port of the Keras U-Net (+ Conv-BN fusion)
│   ├── data.py                # cache access, Keras-equivalent augmentation, deterministic loaders
│   ├── training.py            # bit-exact resumable training
│   ├── inference.py           # full-resolution prediction + scoring
│   ├── segmentation_metrics.py  # byte-identical to YOLO26's
│   ├── train_baseline_models.py  train_cv_unet.py  consolidate_cv_results_unet.py  evaluate_cv_pixels.py
│   ├── tune_unet.py  check_hpo_validity.py  train_optimized_unet.py  collect_phase_metrics_unet.py
│   ├── evaluate_test_set.py  benchmark_efficiency.py  build_final_report.py
│   ├── oracle_resolution_ceiling.py  # resolution ceiling of the 256×256 input (reference masks through the inference path)
│   └── export_phase1_val_masks.py    # Phase 1 validation masks for the side-by-side figure of notebook 04
├── analysis/                  # every Jupyter notebook + the cross-architecture tooling
│   ├── 01_internal_analysis.ipynb          # run first: every phase, from the first epoch of Phase 1
│   ├── 02_segmentation_visualizer.ipynb    # Phase 5
│   ├── 03_metrics_and_efficiency.ipynb     # Phase 5
│   ├── 04_cross_architecture_results.ipynb # Phase 5, all three architectures
│   └── results_aggregator.py
└── datasets/  logs/           # not versioned
```

## Analysis notebooks

Same notebooks as YOLO26, adapted to the U-Net (they read only the pipeline outputs; no GPU needed):
`analysis/02_segmentation_visualizer` (ground truth green/solid vs. prediction red/dashed, Baseline vs. Optimised) and
`analysis/03_metrics_and_efficiency` (DSC/JSI across phases, paired HPO gain, accuracy vs. size, latency vs.
FPS, latency distribution, memory, accuracy–latency trade-off, LaTeX tables, and the standard figures A–C shared
with YOLO26 and SAM 3). `analysis/01_internal_analysis.ipynb` drills into every phase of the U-Net (curves, CV folds, HPO, test metrics, segmentation grid; missing phases are skipped). The cross-architecture analysis notebook is in `analysis/` (see `analysis/README.md`). The YOLO26 dataset is located
automatically (`datasets/` or `../sandbox_yolo26/datasets/`; the command below mounts the parent folder so the
sibling repository is visible).

```bash
docker run --rm -it -p 8888:8888 --user "$(id -u):$(id -g)" -e HOME=/workspace/cache \
    -v "$(pwd)/..:/projects" -w /projects/sandbox_unet \
    unet_ft jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --notebook-dir=/projects/sandbox_unet
```

---

## Running on a remote server

```bash
screen -S unet_ft        # start; run the docker command above
# Ctrl + A, then D       # detach
screen -r unet_ft        # reattach
```

Copy the results:

```bash
rsync -avz --progress \
    <user>@<server>:<path-to>/sandbox_unet/logs/pipeline_final_v1 \
    ./logs/
```

Hardware monitoring: `nvidia-smi`, `nvtop`.
