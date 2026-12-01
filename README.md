# Exercise form scoring: pose estimation + rep segmentation + rules + BiGRU fusion

**Counts reps and names the specific form fault for five exercises (squat, push-up, lunge, jump rope, plank) from an ordinary camera. The stack is YOLO11-pose keypoints, One-Euro smoothing, a rep state machine, interpretable joint-angle rules, and a per-rep BiGRU trained on the QEVD fitness dataset. Up to 0.99 AUC on held-out clips.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-BiGRU%20%7C%20ST--GCN-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11-pose](https://img.shields.io/badge/Ultralytics-YOLO11--pose-111F68)
![Kaggle](https://img.shields.io/badge/trained%20on-Kaggle%202x%20T4-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

![Results by exercise](docs/images/test_results_by_exercise.png)

---

## At a glance

**The problem.** Bad form is invisible from the inside, and a single "form score" is useless feedback. The system has to:
- count reps reliably, including reps done badly
- say *which* mistake happened (16+ named faults, from knees caving in to hips sagging)
- run live on a laptop CPU from a webcam, from an uploaded video, or from a single photo

**What I built** (`exercise_corrector/ec_pipeline.py`: one file shared by the training notebook and the app, so the app runs exactly the evaluated code):

1. **Pose:** YOLO11x-pose (COCO-17 keypoints) at 16 fps.
2. **Cleaning:** gap filling + One-Euro smoothing.
3. **Rep counter:** a state machine over a normalised movement signal (start, bottom, end). Counting and judging are separate, so a bad rep still counts.
4. **Rules:** interpretable joint-angle and geometry checks per fault (depth, knee gap ratio, torso lean, stance width, hip sag/pike, lockout) with thresholds *fitted on training data* (`rule_thresholds.csv`).
5. **Per-rep BiGRU:** each rep is resampled to 32 frames, and the model predicts "clean rep" plus each fault. Jump rope and plank have no reps, so they are judged in fixed 2-second windows.
6. **Fusion:** rules and GRU are fused with per-fault thresholds calibrated on validation (`fusion_thresholds.csv`), into a verdict and a 0–100 score.

**Research path** (`training/notebooks/`):
- **ST-GCN** skeleton graph networks (Run 1–3)
- → a **per-rep BiGRU** with rules (v4, v5, v5.1)
- → **window-based judging** for holds and fast cyclic exercises (v6)
- plus a **zero-shot 3D-CNN** test of Qualcomm's FitCoach EfficientNet-3D video model (`zero_shot_3dcnn/`)
- and a multi-view skeleton check on EC3D

**Key results** (held-out QEVD test clips):

| Exercise | Test clips | BiGRU clean-rep AUC | Fused balanced accuracy | Faulty reps caught |
|---|---:|---:|---:|---:|
| Squat | 385 | 0.87 | 0.57 | 0.97 |
| Push-up | 314 | 0.71 | 0.64 | 0.99 |
| Lunge | 421 | **0.95** | **0.80** | 0.93 |
| Jump rope | 206 | **0.99** | **0.90** | 0.98 |
| Plank | 577 | 0.85 | 0.50 | 0.99 |

(Fused = rules + BiGRU, the configuration that runs in the app. Balanced accuracy is limited by very few "clean" clips in QEVD for some exercises, e.g. 7 of 314 push-ups.)

**Role.** Built by Hassan Farooq Khan (freelance project): the pose pipeline, models, training notebooks and evaluation. The client's web app is not part of this repository.

---

## How it works

```mermaid
flowchart LR
  V[Webcam / video / photo] --> P[YOLO11x-pose<br/>COCO-17, 16 fps]
  P --> C[Gap fill +<br/>One-Euro smoothing]
  C --> RC[Rep state machine<br/>start / bottom / end]
  C --> WN[2 s windows<br/>jump rope, plank]
  RC --> SEG[Rep resampled<br/>to 32 frames]
  SEG --> R[Rules<br/>fitted thresholds]
  SEG --> G[Per-exercise BiGRU<br/>clean + fault heads]
  WN --> R
  WN --> G
  R & G --> F[Fusion<br/>per-fault calibrated thresholds]
  F --> O[Rep count, clean/fault verdict,<br/>named faults, score 0-100]
```

| Rep counter on test clips | Multi-view skeleton check (EC3D) |
|---|---|
| ![reps](docs/images/rep_counter_samples.png) | ![views](docs/images/ec3d_multiview_skeleton.png) |

---

## Deep dive

### Training (Kaggle, 2× T4)
- **Data:** QEVD (Qualcomm Exercise Video Dataset), clips mapped from QEVD tags to this project's fault vocabulary (`qevd_tag_mapping` in the notebooks). v5.1: 8,540 train / 1,688 val / 1,120 test clips for squat, push-up and lunge. v6 adds jump rope (2,065 / 342 / 206) and elbow plank (4,308 / 852 / 577).
- **Models:** one BiGRU per exercise on normalised keypoint sequences, with multi-label fault heads and a clean-rep head. Pose features are extracted once and cached (`qevd_poses.npz`).
- **Calibration:** rule thresholds fitted per fault; fusion thresholds chosen on validation for balanced accuracy.

| v5.1 BiGRU validation curves | v6 (jump rope, plank) |
|---|---|
| ![v5](docs/images/v5_gru_training_curves.png) | ![v6](docs/images/v6_gru_training_curves.png) |

### What did not work, and why that mattered
- **ST-GCN on QEVD** (Runs 1–3) learned exercise identity well but faults poorly. Clip-level labels are too coarse for a graph network to localise the faulty moment. Segmenting reps first and judging each rep fixed that.
- **The zero-shot 3D-CNN (FitCoach EfficientNet-3D)** helps on QEVD, but QEVD is its own training distribution, so it is optimistic. The deployed app uses the rules + BiGRU fusion only.
- **Plank:** "correct" clips are rare and look like mild faults, so the clean-plank call fails (balanced accuracy 0.50) even though faults are caught. This is a labelling and data-balance limit, not a model bug.

![ST-GCN run 1](docs/images/run1_stgcn_training_curves.png)

*Run 1 (ST-GCN): validation curves that plateau, which motivated the per-rep design.*

### Limitations
- QEVD is research-use only, and so are the trained GRU weights. Weights are not included (available on request for research).
- Single camera, 2D keypoints: depth faults (knees over toes) depend on camera angle; the app guides users to a side or front view per exercise.

---

## Quickstart

```bash
pip install ultralytics torch opencv-python numpy
python -c "import exercise_corrector.ec_pipeline as ec; print(ec.EXERCISES, list(ec.FAULTS))"
# Training: open training/notebooks/exercise_corrector_v6_kaggle.ipynb on Kaggle (2x T4) with QEVD attached.
```

## Repository structure

```
exercise_corrector/   ec_pipeline.py (pose cleaning, rep counter, rules, BiGRU, fusion, scoring, rendering),
                      engine.py (real-time bridge: webcam frames, uploads, photos), calibration files
training/notebooks/   QEVD exploration, v4, v5 (v5.1), v6 Kaggle notebooks (outputs cleared)
zero_shot_3dcnn/      FitCoach EfficientNet-3D zero-shot evaluation
results/              per-exercise and per-fault test results, thresholds, run summaries (v5.1, v6)
scripts/              make_figures.py
docs/images/          training curves and analysis plots (no dataset frames)
```

## Credits and licences
- **QEVD**: Qualcomm AI Research, research-use licence. No QEVD frames or videos are redistributed here.
- **EC3D** (academic use) for the multi-view check. FitCoach EfficientNet-3D weights (Qualcomm, research use) are not included.
- Ultralytics YOLO11-pose (AGPL-3.0). Code here: MIT (see `LICENSE`).
