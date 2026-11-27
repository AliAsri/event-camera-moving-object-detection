# Event-camera moving-object detection and stereo depth (DSEC / DSEC-MOD)

Master's thesis project — MSc Big Data & Artificial Intelligence, Ibn Tofail University (2026).
*Mémoire de fin d'études : stéréovision par caméras événementielles pour la détection rapide du mouvement.*

![Demo](assets/demo.gif)

## What this project does

Event cameras output asynchronous brightness changes with microsecond resolution instead of frames.
This project builds a reproducible Python pipeline to use them for two separate experiments:

1. **Moving-object detection on DSEC-MOD** — 3-channel event representation (positive events, negative events,
   time surface) over 10 ms windows, then comparison of a classical active-region baseline with two lightweight
   detectors: SSDLite320-MobileNetV3 and Faster R-CNN MobileNetV3-FPN.
2. **Stereo depth on DSEC** — Semi-Global Matching on rectified left/right time surfaces, disparity converted to
   metric depth with the calibration.

## Results

**Official test set** — 2,819 frames, 10,802 ground-truth boxes, IoU ≥ 0.50, one-to-one matching. Thresholds and
checkpoints were selected on validation and frozen before testing ([CSV](results/test_officiel_detection.csv)).

| Method | AP50 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Active-region baseline | 0.05 % | 0.10 % | 0.01 % | 0.02 % |
| SSDLite320 MobileNetV3 | 3.52 % | 10.14 % | 10.36 % | 10.25 % |
| **Faster R-CNN MobileNetV3-FPN** | **17.45 %** | 54.97 % | 15.10 % | **23.69 %** |

**Controlled trials (validation, 937 frames)** — [CSV](results/essais_controles_validation.csv)
- Seed variability: Faster R-CNN AP50 = 17.45 % ± 1.55 over 3 seeds; SSDLite 6.01 % ± 0.63.
- Resolution control: Faster R-CNN at 320×320 drops to 7.67 % AP50, close to SSDLite — input resolution explains
  most of the gap between the two detectors.

**Latency on a Tesla T4 (batch 1)** — [CSV](results/latence_gpu_t4.csv): median full pipeline 63 ms (SSDLite) and
71 ms (Faster R-CNN); the 10 ms observation window comes on top.

**Stereo (SGBM)** — mean absolute disparity error between 2.28 and 3.70 px on two driving sequences
(`zurich_city_04_e`, `thun_00_a`), depending on sequence and time window (25/50/100 ms).

## Engineering

- `src/pfe_events/` — HDF5 event reading (h5py, hdf5plugin), time alignment of annotations, rectification,
  representations, datasets, models (torchvision), training guards, metrics, stereo and depth.
- `tests/` — offline CPU test suite on synthetic fixtures (`pytest -q`). Tests of the private Colab/Kaggle
  delivery kits are not included in this public version.
- `configs/` and `docs/*.json` — versioned configurations and protocol metadata per phase.
- `notebooks/` — Colab / Kaggle GPU notebooks for training, evaluation and latency measurement.
- `scripts/` — evaluation, verification, figure and demo generation.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH = 'src'; .\.venv\Scripts\python.exe -m pfe_events.demo --root .
```

Datasets are not included: download [DSEC](https://dsec.ifi.uzh.ch/) and
[DSEC-MOD](https://github.com/ZZY-Zhou/RENet#dataset), then set `dataset_root` / `data_root` in the JSON files of
`configs/` (default `D:/datasets`). Model weights are not included.

## Limitations

- One training seed per configuration for the official test; one validation sequence for the controlled trials.
- Small objects are almost never detected (diagnosed with a region-proposal analysis).
- Detection and stereo are evaluated separately; per-box depth and 3D speed are not evaluated.
- The stereo reference depth is derived from ground-truth disparity, not from an independent depth sensor.

## Stack

Python · PyTorch · torchvision · NumPy · h5py · OpenCV · pycocotools · pytest · Google Colab / Kaggle (Tesla T4)

## Author

Mohamed-Ali ASRI — [LinkedIn](https://linkedin.com/in/mohamed-ali-asri) · [GitHub](https://github.com/AliAsri)
