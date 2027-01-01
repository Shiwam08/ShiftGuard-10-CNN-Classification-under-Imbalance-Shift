# ShiftGuard-10 | Robust image classification

**EE708 course project · IIT Kanpur · Group 27**

A PyTorch image-classification pipeline designed for severe class imbalance and distribution shift. The project uses WideResNet-28-10, corruption-aware augmentation, consistency regularization, iterative pseudo-labeling and test-time ensembling.

[Competition](https://www.kaggle.com/competitions/shift-guard-10-robust-image-classification-challenge)

## Problem and dataset

The notebook logs record **29,400 labeled training images** and **7,600 unlabeled competition test images**. A stratified 95/5 split gives 27,930 training and 1,470 validation examples. The ten classes are airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. Images are assumed to be 32 × 32 RGB PNGs.

The central challenge is to learn under class imbalance and evaluate under corrupted or shifted imagery. Macro-F1 is used for local validation so minority classes matter equally.

## Pipeline

```mermaid
flowchart TD
    A[Training images and labels] --> B[Stratified train / validation split]
    B --> C[WeightedRandomSampler]
    C --> D[Corruption + RandAugment + AugMix]
    D --> E[WideResNet-28-10]
    E --> F[Smoothed CE + JSD consistency]
    T[Previous checkpoint] --> P[15-pass TTA on unlabeled test data]
    P --> Q[Confidence filtering / fallback]
    Q --> C
    F --> G[SGD, cosine schedule, SWA]
    G --> H[Select best validation macro-F1]
    H --> I[50-pass TTA]
    J[V2, V3, V4 checkpoints] --> K[Probability ensemble]
    I --> L[Submission CSV]
    K --> L
```

- **Imbalance:** inverse-frequency weighted sampling, with replacement.
- **Shift robustness:** Gaussian noise, blur, pixelation, JPEG compression, random crops/flips, RandAugment, AugMix and random erasing.
- **Regularization:** Mixup/CutMix, label smoothing, dropout, stochastic depth and two-view Jensen–Shannon consistency loss.
- **Iteration V4:** initialize from V3, generate hard pseudo-labels from 15 stochastic passes and fine-tune.
- **Iteration V5:** initialize from V4, soften averaged teacher probabilities (temperature 1.5) and train against soft targets using soft cross-entropy, plus JSD. The soft-target cross-entropy differs from KL by the target entropy; the code does not implement a separate distillation KL term.
- **Optimization:** SGD with momentum, cosine warm restarts, gradient clipping, mixed precision on CUDA, multi-GPU DataParallel and stochastic weight averaging.
- **Inference:** average 50 transformed-view probabilities per checkpoint; ensemble V2, V3 and V4 by equally averaging their probabilities.

## Recorded experiments

The following are historical outputs from the three recovered Kaggle notebooks, not metrics from a new reproduction run.

| Experiment | Best local validation macro-F1 | SWA macro-F1 | Recorded wall time |
|---|---:|---:|---:|
| V4 hard pseudo-label iteration | 0.9556 | 0.9367 | 3.07 h total (2.93 h training) |
| V5 soft-target distillation | 0.9551 | 0.9192 | 2.98 h total (2.86 h training) |
| V2/V3/V4 probability ensemble | Not measured in notebook | — | 16.1 min inference |

Both training runs recorded two Tesla T4 GPUs, 100 epochs and 3,041 accepted pseudo-labels out of 7,600 test examples. The 0.85 confidence threshold initially accepted none, so both used the original top-40% fallback. Source comments report earlier Kaggle leaderboard values of 0.893638 (V3) and approximately 0.904 (V4); these are **historical notebook claims**, not independently verified leaderboard results. Validation F1 and leaderboard F1 are not interchangeable.

See [V4 log](results/train_v4.log), [V5 log](results/train_v5.log), and [ensemble log](results/ensemble.log).

## Repository layout

```text
experiments/
  train_v4.py   # hard pseudo-label self-training
  train_v5.py   # soft-target knowledge distillation
  ensemble.py   # V2/V3/V4 probability averaging
results/        # historical notebook console logs
tests/          # static checks and optional PyTorch smoke tests
README.md
requirements.txt
```

The scripts are extracted from the recovered course-project notebooks and adapted for portable paths, safe checkpoint loading and guarded entry points. They are not newly trained models.

## Setup

Python 3.10+; Linux with CUDA is recommended for full training. CPU execution is possible but can be slow. On Apple Silicon, the current scripts use CPU rather than MPS. Install a PyTorch/torchvision build appropriate for your platform before running GPU experiments.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Obtain the dataset through the original competition, subject to its access and usage terms. Place it as follows:

```text
data/
  train_labels.csv       # id,label (or id,class)
  sample_submission.csv # id and submission columns
  train_images/         # 000001.png or 1.png, etc.
  test_images/
checkpoints/
  best_model.pth        # original V2 weights
  best_model_v3.pth
  best_model_v4.pth
```

Dataset and learned weights are **not distributed** in this repository. Earlier V2/V3 training notebooks and checkpoint files were not recovered. This repository therefore documents the recovered stages, not an end-to-end reproduction from initialization.

### V4 training

```bash
SHIFTGUARD_DATA=data SHIFTGUARD_OUT=outputs/v4 \
SHIFTGUARD_TEACHER=checkpoints/best_model_v3.pth \
python experiments/train_v4.py
```

### V5 training

```bash
SHIFTGUARD_DATA=data SHIFTGUARD_OUT=outputs/v5 \
SHIFTGUARD_TEACHER=outputs/v4/best_model_v4.pth \
python experiments/train_v5.py
```

### Ensemble inference

```bash
SHIFTGUARD_DATA=data SHIFTGUARD_OUT=outputs/ensemble \
SHIFTGUARD_CHECKPOINTS="checkpoints/best_model.pth:checkpoints/best_model_v3.pth:checkpoints/best_model_v4.pth" \
python experiments/ensemble.py
```

The checkpoint list is separated by the system path separator (colon on macOS/Linux, semicolon on Windows). Only trusted, compatible PyTorch state dictionaries should be used. The scripts fail early if required weights are missing.

Optional environment settings: `SHIFTGUARD_BATCH`, `SHIFTGUARD_WORKERS` (default 0 for portability), `SHIFTGUARD_EPOCHS` (training only, default 100), `SHIFTGUARD_TTA` (1–50, default 50), `SHIFTGUARD_PSEUDO_TTA` (training only, default 15). Output directories are created automatically.

## Testing and caveats

```bash
python -m unittest discover -s tests -v
```

Static checks were executed during repository preparation. Full GPU training and optional PyTorch tests require dependencies, dataset and/or checkpoints not present in the preparation environment.

- Self-training on unlabeled competition-test images is **transductive**; check the competition rules before using it in a new submission. It is not an independent unseen-test evaluation. No hidden test labels are used by these scripts.
- The original fallback can admit low-confidence pseudo-labels and reinforce errors. Consider a held-out domain-shift validation set and a minimum confidence floor for future work.
- The original training loop applies Mixup/CutMix to the clean branch only; JSD may then compare views with different targets. This historical behavior is retained for provenance; a matched-view mix is a potential improvement.
- Portability changes and corrected SWA checkpoint saving may change behavior from the exact notebook run. The historical logs are retained separately.
- No new leaderboard score is claimed.

## Provenance

Recovered group-project notebook exports: `trial-6-continued-more-modification.ipynb`, `trial-6-most-improvement.ipynb`, `ensemble-v2-v3-v4.ipynb`. This is a collaborative course project, not a claim of sole authorship. Local account paths have been removed from the public code and logs.
