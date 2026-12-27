# RoboCar | Traffic Sign Recognition

**Computer Vision · Deep Learning · GTSRB · Educational robotics prototype**

![RoboCar project concept cover](https://raw.githubusercontent.com/SURA-Keelani/SURA-Keelani.github.io/main/assets/images/projects/robo-car.png)

[![Test accuracy](https://img.shields.io/badge/GTSRB_test_accuracy-97.31%25-22c55e)](results/legacy_classifier/metrics.json) [![Classes](https://img.shields.io/badge/classes-43-38bdf8)](#architecture) [![Python](https://img.shields.io/badge/Python-3.12-blue)](#quick-start-windows-powershell-python-312)

A reconstructed, reproducible traffic-sign classifier based on the original DA 480
project. The CNN classifies a cropped RGB image into one of 43 German Traffic Sign
Recognition Benchmark (GTSRB) categories. The new application supports image upload,
camera snapshots and a local webcam preview, with a text-only response simulation.

> Research/education only. This is not a full-scene sign detector, autonomous-driving
> controller, or validated road-safety system. No motors or real vehicle are controlled.

## Evidence and project status

| Item | Status |
| --- | --- |
| Original CNN architecture | Verified from archived Keras configuration: 43 × 43 × 3 → 43 classes |
| Original notebook test accuracy | 96.52% (historical notebook output; not a fresh result) |
| Original model archive | Recovered byte-for-byte from Git; Keras 3.5.0 metadata |
| Refactored inference and UI | Tested locally on Windows with Python 3.12.16; four uploads and one camera snapshot |
| Recovered model evaluation | 97.31% accuracy on 12,630 official GTSRB test images |
| New training pipeline | Implemented; full retraining not yet run |
| Live webcam CLI | Implemented; not separately tested |
| Physical robot integration | Original hardware code unavailable; simulation only |

The original notebook's test output is 0.9651623368263245. That score belongs to
the notebook run; it has not been independently attributed to the saved archive.
The recovered archive was separately evaluated on the GTSRB test manifest on December 27, 2026. The training lineage of the saved weights is not fully documented, so this is not proof of a strictly independent holdout or improvement over the historical run.

## Verified evaluation

| Metric | Result |
| --- | ---: |
| Test accuracy | **97.31%** |
| Correct predictions | 12,290 / 12,630 |
| Macro F1 | 95.91% |
| Weighted F1 | 97.26% |
| Log loss | 0.2003 |

[Metrics JSON](results/legacy_classifier/metrics.json) · [Per-class report](results/legacy_classifier/classification_report.csv) · [Confusion matrix CSV](results/legacy_classifier/confusion_matrix.csv)

![Confusion matrix on the GTSRB test manifest](results/legacy_classifier/confusion_matrix.png)

## Local Streamlit demo

| Stop (14) | Turn right ahead (33) |
| --- | --- |
| ![Stop prediction](assets/demo/stop.webp) | ![Right-turn prediction](assets/demo/right.webp) |
| Turn left ahead (34) | Ahead only (35) |
| ![Left-turn prediction](assets/demo/left.webp) | ![Straight-ahead prediction](assets/demo/ahead.webp) |

All four uploaded sign examples were correctly classified with displayed scores of 100.0% (rounded). A laptop camera snapshot of a stop sign displayed on a phone was also classified correctly, with a 98.9% displayed score. These are five demonstrations, not a representative accuracy estimate. The camera snapshot is not published to avoid exposing personal surroundings. The application was tested locally, not deployed publicly.

## Architecture

```mermaid
flowchart LR
    A[Cropped traffic sign] --> B[RGB / Lanczos center fit / 43x43 / normalize]
    B --> C[CNN]
    C --> D[43 class scores]
    D --> E[Threshold and top 3]
    E --> F[Label or uncertain]
    F --> G[Text-only scenario]
```

The architecture has three convolution/pooling blocks, a dense layer, dropout
and a 43-way softmax (246,379 parameters). The original camera's 64×64 input and incorrect class IDs
are corrected. Class IDs follow GTSRB order, including Stop = 14, right-turn = 33,
left-turn = 34, and ahead-only = 35.

## Repository layout

```text
app/                   Streamlit user interface
src/                   configuration, preprocessing, models, prediction,
                       dataset loading, training, evaluation, webcam, simulation
tests/                 lightweight unit tests
models/legacy/         original model archive (unchanged)
data/                  dataset instructions
assets/demo/           local UI test screenshots
results/               verified metrics and figures
docs/original/         original reports, slides and rubric
legacy/code/           original notebook and camera script
.streamlit/            dark UI theme
```

## Quick start (Windows PowerShell, Python 3.12)

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.models
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

If the Windows launcher uses a registered Astral installation, substitute the
Python 3.12 selector shown by `py --list`. The model command recovers the
original .zip by copying the Keras container with the .keras extension. It
does not extract or execute arbitrary archive members.

For a cropped sign image or a center-crop webcam preview:

```powershell
.\.venv\Scripts\python.exe -m src.predict --image "path/to/sign.png"
.\.venv\Scripts\python.exe -m src.camera
```

Press Q to close the webcam window. Place one sign inside the marked region.

## Reproduce training and evaluation

The original [Kaggle GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
can be downloaded through kagglehub or supplied with `--data PATH`.
Train.csv and Test.csv must be present with their referenced files. Training
uses an independent validation split grouped by sign track within each class,
rather than random adjacent frames. The official Test.csv is not used for
training or checkpoint selection. The training code requires the documented
class_track_frame naming convention for group-aware validation.

```powershell
# Evaluate the original archive
.\.venv\Scripts\python.exe -m src.evaluate
# Train a separate model, leaving the original unchanged
.\.venv\Scripts\python.exe -m src.train --epochs 30
# Evaluate the new checkpoint
.\.venv\Scripts\python.exe -m src.evaluate --model models/traffic_sign_classifier.keras
```

Reports are generated in results/<model-name>/, including accuracy, log loss,
macro/weighted F1, a per-class classification report and confusion matrix.
The evaluation records the model's SHA-256. Training writes an epoch history.
Dataset copies and generated model files are ignored by default.

## Limitations

- The classifier expects one centered, cropped sign; it cannot locate signs in full scenes.
- Softmax scores are uncalibrated and a threshold does not guarantee rejection of unfamiliar images.
- The original notebook used a random validation split, so adjacent frames could leak across splits.
- The original archive's exact training lineage is not independently verified; inference is verified locally. The reconstructed training pipeline and continuous webcam CLI remain untested end to end.
- German benchmark results do not establish performance on Jordanian roads or other environments.
- The simulated scenario is a descriptive label, not an actuator command or driving recommendation.

## Original materials and references

Original team contributions and academic materials are preserved under
[docs/original](docs/original/) and [legacy/code](legacy/code/). This refactor
adds new software modules rather than claiming to recover missing hardware code.

- [Original notebook](legacy/code/german-traffic-sign-cnn-tensorflow-96-5.ipynb)
- [Original camera script](legacy/code/CAMERAS.py)
- [GTSRB benchmark](https://benchmark.ini.rub.de/gtsrb_news.html)
- [GTSRB class ID reference, Figure 26](https://assets.amazon.science/f0/04/2e4a639c4e309af15a6e59f599d5/defuse-training-more-robust-models-through-creation-and-correction-of-novel-model-errors.pdf)
- [Portfolio — Sura Keelani](https://sura-keelani.github.io/)
