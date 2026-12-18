<div align="center">

# 🔴 Task 5 — Face Recognition Pipeline

**Dataset → Haar-Cascade Detection → PCA / Eigenfaces → ROC Evaluation** —
a complete biometrics pipeline with **no OpenCV at all**:
every image operation, the face detector and the PCA code are written in this project
(Qt is used only for the window, widgets and image decoding).

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](#)
[![Qt6](https://img.shields.io/badge/Qt-6-41CD52?logo=qt&logoColor=white)](#)
[![OpenCV](https://img.shields.io/badge/OpenCV-none-brightgreen)](#)
[![Target](https://img.shields.io/badge/target-FaceRecognition-2563eb)](#build)

</div>

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Features at a Glance](#-features-at-a-glance)
3. [Pipeline Architecture](#-pipeline-architecture)
4. [The 4 Stages — Algorithms & Logic](#-the-4-stages--algorithms--logic)
   - [Stage 1 — DatasetLoader](#stage-1--datasetloader)
   - [Stage 2 — FaceDetector (Haar Cascade)](#stage-2--facedetector-haar-cascade)
   - [Stage 3 — EigenfaceRecognizer (PCA)](#stage-3--eigenfacerecognizer-pca)
   - [Stage 4 — PerformanceEvaluator](#stage-4--performanceevaluator)
5. [UI — the 4 Pages](#-ui--the-4-pages)
6. [End-to-End Data Flow](#-end-to-end-data-flow)
7. [Parameter Reference](#-parameter-reference)
8. [Performance Notes (why "Detect faces first" lags)](#-performance-notes-why-detect-faces-first-lags)
9. [Headless Self-Test](#-headless-self-test)
10. [Project Structure](#-project-structure)
11. [Build & Run](#-build--run)
12. [Notable Details & Gotchas](#-notable-details--gotchas)

---

## 🎯 Overview

A four-stage grayscale face-recognition pipeline with a light "card" style GUI:

```
① Dataset                ② Detection            ③ Eigenfaces           ④ Evaluation
load & split       →     Haar cascade      →     PCA / K      →      threshold sweep
preprocess faces         crop face boxes         project gallery       ROC · AUC · EER
```

Design pillars:

- **Framing consistency is first-class** — detection reframes every box into a square
  of `1.4 × max(w,h)`; training and evaluation share the same detect→crop→resize step;
  the two "detection" checkboxes in the UI are **hard-wired in sync** so train/test
  framing can never silently disagree.
- **No OpenCV** — cascade XML parsed with `QXmlStreamReader`, integral images,
  multi-scale scanning, Jacobi eigensolver and all pixel math are hand-written.
- **Bundled cascade** — `assets/haarcascade_frontalface_default.xml` (930 KB,
  26 stages, ~2,912 Haar features) so the app runs without an OpenCV install.

---

## ✨ Features at a Glance

| Page | What you can do |
|---|---|
| **Dataset** | browse/load ORL · Yale · flat folders; set training share, impostor count, face size; live preview of 15 training thumbnails; summary chips |
| **Eigenfaces** | choose K (1–300), **Train PCA**, optional ☑ *Detect faces first*; view the **mean face** and the top **10 eigenfaces**; variance-kept readout |
| **Detection** | open any image, run the cascade, see green boxes + ms timing; **Recognize with PCA model** overlays predicted names above each face |
| **Evaluation** | run the batch evaluation → 4 stat tiles (ACCURACY · AUC · EER · F1), HTML metrics table, and a custom **QPainter ROC plot** with AUC badge |

Extras: bottom **Pipeline log** dock (dark monospace, capped at 1000 lines,
mirrored to the status bar), header chip showing `S subjects · N images`,
`Ctrl`-free but with a headless `--selftest` CLI mode.

---

## 🏗 Pipeline Architecture

| Stage | Class | File | Input → Output |
|---|---|---|---|
| ① Dataset | `DatasetLoader` (static) | `src/DatasetLoader.cpp` (268) | folder → `FaceDataset {train/test GrayImage[W×H], labels, paths}` |
| ② Detection | `FaceDetector` (pimpl, non-copyable) | `src/FaceDetection.cpp` (531) | `ImageData` → `DetectionResult {faceBoxes, faceRois, ms, usedFallback}` |
| ③ Recognition | `EigenfaceRecognizer` | `src/EigenfaceRecognition.cpp` (375) | dataset → `EigenModel`; face → `RecognitionResult` |
| ④ Evaluation | `PerformanceEvaluator` (static) | `src/PerformanceEvaluation.cpp` (275) | dataset+model → `EvaluationReport {metrics, rocCurve, …}` |

Shared types live in `include/DataStructures.h` (all PODs in namespace `fr`);
the custom image layer replacing `cv::Mat` is `include/ImageOps.h`
(`Image` RGB · `GrayImage` · `Rect` · load/resize/crop/pad/equalize/draw);
the whole GUI is `src/TaskManager.cpp` (1178 lines) + `RocPlotWidget`.

---

## 🧮 The 4 Stages — Algorithms & Logic

### Stage 1 — DatasetLoader

**Accepted extensions:** `.pgm .ppm .png .jpg .jpeg .bmp .tif .tiff .webp` (case-insensitive).

**Three folder layouts**, tried in order:

| # | Layout | Example |
|---|---|---|
| 1 | per-subject subfolders | `s1/1.pgm`, `subject01/01.jpg` |
| 2 | one nested wrapper folder (archives) | `att_faces/att_faces/s1/…` |
| 3 | flat folder, label = filename prefix before `_` `-` `.` | `12_face.png` → subject `"12"` |

Files and subjects are sorted with a **natural-order comparator** (`s2` before `s10`).

**Split logic** (`std::mt19937 rng(42)` + shuffle — deterministic):

| Case | Training images |
|---|---|
| impostor subject | **0** (all images → test with label `-1`) |
| known subject with 1 image | that image → training |
| otherwise | `clamp(round(total · trainPercent/100), 1, total−1)` — at least 1 train **and** 1 test per subject |

**Impostors:** `impostors = clamp(config.impostorSubjects, 0, subjects−2)`; subjects
`[0, knownCount)` are known (label = subject index), the rest are impostors — their
test labels are **`-1`** and they never enter training. Zero impostors triggers a
warning: *FP and TN stay 0 and the ROC becomes a straight line.*

**Preprocess:** `toGray` (BT.601) → `resizeGray` (bilinear, half-pixel centers) →
`equalizeHistogram` (CDF-based, `cdfMin`-corrected) → fixed `W×H` (default **100×100**).

**`loadOriginal(path, fallback)`** re-reads the **full-resolution** original file —
detection always runs on true-resolution images, not the small preprocessed copies.

---

### Stage 2 — FaceDetector (Haar Cascade)

**Cascade loading** (`QXmlStreamReader` → small DOM `XmlNode`):
requires root `<opencv_storage>` → `<cascade>` → `<height>/<width>` (default 24×24,
≥ 8), `<features>` (`<rects>` → `HaarRect{x,y,w,h,weight}`), `<stages>`
(`<stageThreshold>` + `<weakClassifiers>` with `internalNodes = left right feature
threshold` and `leafValues`). Stages with no usable weak classifiers are dropped.

**Cascade path search** (`defaultCascadePath()`), first existing wins:
`$OPENCV_CASCADE_FILE` → compile-time `FR_CASCADE_PATH` → `haarcascades/…` →
`assets/haarcascade_frontalface_default.xml` → MSYS2/share locations.

**Integral images:** `sum` (`long long`) + `squareSum` (`double`), stride `width+1`,
single pass with running row sums; `rectSum`/`rectSquareSum` via 4-corner
inclusion–exclusion with clamping.

**`classify()` — the cascade evaluator:**

1. Contrast normalization: `norm = area·Σx² − (Σx)²`, `normFactor = 1/√norm` (or 1).
2. Per stage: sum each weak classifier — scale the feature's rects by
   `scaleX/scaleY` (min 1 px), `value = Σ rectSum·weight · normFactor`,
   `sum += value < threshold ? leftLeaf : rightLeaf`.
3. Reject the window as soon as `sum < stage.threshold`; pass all stages → face.

**`scanBand()` — multi-scale scanning:**

| Aspect | Value |
|---|---|
| scale pyramid | `scale = 1.0; scale < 64.0; scale *= 1.1` (window = `round(24·scale)`) |
| min window | `max(minFaceSize 20, min(w,h)/10)` — *"small windows are both the slowest and the least likely to hold a face"* |
| step | `max(2, win/10)` in both axes (~10 % overlap) |
| parallelism | image split into `min(hardware_concurrency, 6)` horizontal **bands**, one `std::thread` each (height < 160 → single band) |

**`groupRectangles(raw, minNeighbors=3, eps=0.2)`:** DFS clustering where two boxes
overlap iff `intersection > 0.2 · min(area)`; clusters smaller than `minNeighbors`
are dropped; survivors are **averaged** component-wise.

**`detect()` — the full flow (up to 3 scans):**

```
toGray ─► [max(w,h) > 400 ? downscale to workingScale : as-is]   ← "big photos only waste time"
      ─► scan()                                                  ← scan #1
      ─► nothing found ? padReplicate(border = max(20, min(40, min(w,h)/3)))
                        scan(padded), offset boxes back           ← scan #2 (rescues tight ORL/Yale crops)
      ─► still nothing && downscaled ? scan(full-res original)    ← scan #3 (small/soft faces)
      ─► scale boxes back (÷ workingScale)
      ─► reframe each box as a square of side round(1.4 · max(w,h))  ← one framing for train & test
      ─► sort by area descending (main subject first), clip, drop < 2 px
      ─► faceBoxes[] + faceRois[] = resizeGray(crop, targetW×targetH)
      └─ nothing at all ? usedFallback = true, one ROI = whole image resized
```

`drawDetections` paints each box green `RGB(34,197,94)`, thickness `max(2, min(w,h)/60)`.

---

### Stage 3 — EigenfaceRecognizer (PCA)

**`train(dataset, K, error, log, detector*)` — requires N ≥ 2:**

1. **Optional detection pass** (`useDetection = detector && detector->isReady()`):
   for each training sample, reload the **original full-resolution file** →
   `detect()` → replace the sample with `faceRois.front()`; count `missedDetections`
   when `usedFallback`. Logs every 25 images.
2. Flatten to the **data matrix X** — `N` rows × `P = W·H` columns (float).
3. **Mean face** = column-wise average.
4. **Center:** `A = X − mean` (in place).
5. **Gram matrix:** `C = A·Aᵀ / (N−1)` — only the upper triangle (`i ≤ k`), symmetric.
6. **Own cyclic Jacobi eigensolver** (`jacobiEigen`): ≤ 100 sweeps, break when the
   off-diagonal sum of squares `< 1e-20`; for every `(p,q)` with `|apq| ≥ 1e-15`
   compute `θ = (aqq−app)/(2apq)`, `t = sign/(|θ|+√(θ²+1))`, `c = 1/√(t²+1)`, `s = t·c`,
   rotate columns then rows, zero `(p,q)`, accumulate into the eigenvector matrix;
   finally **sort eigenpairs by diagonal descending**.
7. **K** = `clamp(numComponents, 1, N−1)`, further capped to the count of eigenvalues
   `> 1e-12`.
8. **Eigenfaces:** `u_kᵀ·A` (weighted sum of centered rows) → **L2-normalized**
   → K orthonormal rows of P floats.
9. **Gallery weights:** project every centered row on every eigenface → `trainWeights N×K`.
10. **Variance kept** = `Σ_{i<K, λ>0} λ / Σ_{λ>0} λ`.
11. Log: *"PCA trained: N samples, P pixels, K=K, variance kept=X%, face detection on training images (d/n detected)"*.

**`recognize(face)`:**

```
preprocess (resize to model size + equalize)
  ─► query[k] = Σⱼ (prep[j] − meanFace[j]) · eigenface_k[j]
  ─► sampleDistance(query, gallery_row):
        Euclidean  √Σ(q−g)²                       ← default
        Cosine     1 − dot/(‖q‖·‖g‖)              (1.0 if either norm < 1e-12)
        Mahalanobis √Σ(q−g)²/λ_k                  (λ floored at 1e-9)
  ─► nearest gallery row → predictedLabel, minDistance, secondBestDistance
```

---

### Stage 4 — PerformanceEvaluator

1. **Per test image** (progress log every 100): optional
   `loadOriginal → detect` (accumulates `detectionMsSum`, counts `usedFallback`
   misses) → `recognize(face)` → `Sample {genuine, correct, score = minDistance}`.
2. **Threshold sweep:** `steps = max(10, 300)` uniform thresholds across the observed
   score range; ROC seeded with `(min − 0.1%, 0, 0)` and closed with `(max + 0.1%, 1, 1)`.
3. **Per threshold:** accepted = `score ≤ T`; genuine → TP/FN, impostor → FP/TN;
   `tpr = tp/(tp+fn)`, `fpr = fp/(fp+tn)`.
4. **Operating point** = threshold with the **best accuracy** `(tp+tn)/N`.
5. **EER:** first crossing where `tpr + fpr` passes through 1.0 (FAR = FRR),
   linear interpolation; fallback = point minimizing `|fpr − (1−tpr)|`.
6. **AUC:** sort ROC by (fpr, tpr), **trapezoidal rule**, clamped to [0,1].
7. Final metrics: `tpr, fpr, specificity, precision, recall, f1, auc, eerThreshold`
   + average recognition/detection ms.
8. **Diagnostic warnings:** train/test detection mismatch (both directions),
   no impostors, no genuine samples, detection hit-rate line.

---

## 🖥 UI — the 4 Pages

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Face Recognition Pipeline          Dataset → PCA → Detection → Eval  [chip]│
├──────────┬─────────────────────────────────────────────────────────────────┤
│ STAGES   │  <page title>                                                   │
│ Dataset  │  ┌ cards, controls, viewers per page ─────────────────────┐     │
│ Eigenfaces│ │  Dataset: path + Browse + Load · split opts · previews │     │
│ Detection│ │  Eigenfaces: K spin · [Train PCA] · ☑Detect · mean/efs │     │
│ Evaluation│ │  Detection: [Open][Run][☑gray] · viewer · [Recognize] │     │
│          │ │  Evaluation: ☑detect · [Run] · tiles · table · ROC plot│     │
│ hint     │  └────────────────────────────────────────────────────────┘     │
├──────────┴─────────────────────────────────────────────────────────────────┤
│ ▼ Pipeline log (dark, monospace, 1000 lines)                               │
└────────────────────────────────────────────────────────────────────────────┘
```

| UI action | Slot | Stage called |
|---|---|---|
| Browse / Load dataset | `browseDataset` / `loadDataset` | ① `DatasetLoader::load` |
| Train PCA | `trainPca` | ③ `train` (+ ② if *Detect faces first*) |
| Open image / Run detection | `openImage` / `runDetection` | ② `detect` + `drawDetections` |
| Recognize with PCA model | `recognizeCurrentImage` | ③ `recognize` (+ ② auto if the model used detection) |
| Run evaluation | `runEvaluation` | ④ `evaluate` |

**Checkbox lockstep** — the Eigenfaces *"Detect faces first"* and the Evaluation
*"Run face detection on each test image"* checkboxes are connected both ways
(`toggled → setChecked`), so train-time and test-time framing can never diverge.

**Recognition framing rule:** if the model was trained on detections, recognition
uses the detected face ROIs; if trained on **full frames**, it matches the whole
grayscale image (cropping would break the framing the model learned). Distances above
the evaluation's operating threshold are labeled **"unknown"**.

**ROC plot (`RocPlotWidget`):** white canvas, 4×4 grid, dashed chance line,
indigo curve with translucent fill, `AUC 0.xxxx` badge, placeholder text before the
first run.

---

## 🔀 End-to-End Data Flow

```
dataset folder (s1/1.pgm | subject01/… | <label>_<index>.png)
   │  ① DatasetLoader::load — natural sort, shuffle seed 42,
   │     train% split, impostors → test label -1
   ▼
FaceDataset { train/test GrayImage[W×H]: gray → bilinear resize → equalize }
   │
   ├─(☑ Detect faces first)──► ② detect(loadOriginal(path)) → 1.4× square framing → resize
   ▼
   ③ train: X(N×P) → mean → A → C = A·Aᵀ/(N−1) → jacobiEigen → top-K
             → eigenfaces u_kᵀA (L2) → gallery weights N×K → varianceKept
   ▼
EigenModel { meanFace, eigenfaces, trainWeights, trainLabels, eigenvalues, K, usedDetection }
   │
   │   test path ──(☑ detect each test image)──► ② detect(loadOriginal)
   ▼
   ③ recognize(face): query weights → sampleDistance → nearest gallery row
   ▼
   ④ evaluate → threshold sweep (≤300) → ROC → AUC (trapezoid), EER (FAR=FRR),
      best-accuracy operating point → TP/FP/TN/FN, precision/recall/F1
   ▼
EvaluationReport → stat tiles + HTML metrics table + ROC plot + pipeline log
```

---

## 🎛 Parameter Reference

| Page | Parameter | Widget | Range | Default |
|---|---|---|---|---|
| Dataset | Train images / subject *(legacy label)* = training share | Spin | 5 – 95 % step 5 | **35 %** |
| Dataset | Impostor subjects | Spin | 1 – 100 | **2** |
| Dataset | Face size | Spin | 32 – 200 step 4 | **100 px** |
| Dataset | Equalization | note | always on | ✔ |
| Eigenfaces | Components (K) | Spin | 1 – 300 | **50** |
| Eigenfaces | Detect faces first | Checkbox | — | off (synced with Eval) |
| Detection | Convert to grayscale | Checkbox | — | off |
| Detection | ROI target size | from Dataset face size | — | 100 px |
| Evaluation | Run face detection on each test image | Checkbox | — | off (synced) |
| Evaluation | max threshold steps | fixed | — | **300** |

**Detector internals (not exposed in the GUI):** `scaleFactor = 1.1`,
`minFaceSize = 20`, `minNeighbors = 3`, pyramid cap `scale < 64`,
step `max(2, win/10)`, grouping `eps = 0.2`, working downscale max side **400**,
square framing factor **1.4**.

**DatasetConfig code defaults:** `width = height = 100`, `trainPercent = 35`,
`impostorSubjects = 0` (GUI forces ≥ 2), `equalizeHistogram = true`, `seed = 42`.

---

## 🐢 Performance Notes (why "Detect faces first" lags)

Enabling detection on training/evaluation images makes the pipeline noticeably slower —
by design, and here is exactly where the time goes:

| Cost factor | Detail |
|---|---|
| **N × detection runs** | PCA training runs `detect()` **once per training image** (and evaluation once per *test* image) — the detector is fast *per image*, but the pipeline multiplies it by the whole dataset |
| **Full-resolution input** | detection re-reads and scans the **original file** (`loadOriginal`), not the small 100×100 preprocessed copy — scanning cost grows with pixel count |
| **Up to 3 scans per image** | ① working scan (downscaled to max side 400) → ② **border-replicated padded re-scan** when nothing is found (common on tight ORL/Yale crops) → ③ full-resolution last chance. Misses double or triple the work |
| **Scale pyramid** | ~40 scales (×1.1 up to 64×), windows stepped at `max(2, win/10)` — most windows die in the first cascade stages, but they still cost a stage-1 evaluation each |
| **GUI thread** | `trainPca()` / `runEvaluation()` run **synchronously on the UI thread** — only a wait cursor and `processEvents()` inside the log callback keep the window alive, so the app *feels* frozen |
| **File I/O** | every training/test image is decoded from disk again inside the loop (the preprocessed copies were loaded earlier) |

**What is *not* the problem:** the PCA math itself. The Gram matrix is only
`N×N` (a few hundred images ⇒ trivial), the Jacobi solver runs on that small matrix,
and recognition projects a single `P`-vector. Detection dominates.

**Mitigations if you want them:**

- downscale very large photos before scanning (already done above 400 px — lower the cap);
- cache `loadOriginal` results (or reuse the already-loaded dataset images);
- run train/eval in a `QThread`/`QtConcurrent` worker instead of the GUI thread;
- accept the fallback earlier (skip the padded + full-res re-scans);
- reduce the dataset (fewer subjects/images) while iterating on K.

---

## 🧪 Headless Self-Test

```bash
./build/FaceRecognition --selftest <datasetDir> [components=50] [trainPercent=35] \
                        [impostorSubjects=2] [faceSize=100] [detect=0]
```

Runs all four stages without the GUI, prints TP/FP/TN/FN, accuracy, precision,
recall, F1, AUC, EER, thresholds, avg recognition/detection ms, stage times, sample
ROC points, detection boxes for up to 8 test images and one `recognize()` call —
exits `0` with `SELFTEST OK` on success.

**Environment hooks:** `$OPENCV_CASCADE_FILE` overrides the cascade path;
CMake's `find_file` honors `$MSYSTEM_PREFIX` for MSYS2 OpenCV cascade dirs.

---

## 🌳 Project Structure

```
Task 5/
├── CMakeLists.txt            # Qt6 only, C++17, AUTOMOC, finds the Haar cascade
├── README.md                 # this document
├── main.cpp                  # GUI entry + --selftest CLI mode (156 lines)
├── assets/
│   └── haarcascade_frontalface_default.xml   # 930 KB, 26 stages, ~2,912 features
├── include/
│   ├── DataStructures.h      # FaceDataset, DetectionResult, EigenModel, metrics…
│   ├── ImageOps.h            # Image / GrayImage / Rect + pixel operations
│   ├── FaceRecognitionLogic.h# the 4 stage classes
│   └── TaskManager.h         # RocPlotWidget + TaskManager (Q_OBJECT)
├── src/
│   ├── ImageOps.cpp              # 278 lines — resize/equalize/draw + 5×7 bitmap font
│   ├── DatasetLoader.cpp         # 268 lines — Stage ①
│   ├── FaceDetection.cpp         # 531 lines — Stage ②
│   ├── EigenfaceRecognition.cpp  # 375 lines — Stage ③ (+ Jacobi solver)
│   ├── PerformanceEvaluation.cpp # 275 lines — Stage ④
│   └── TaskManager.cpp           # 1178 lines — the whole GUI
└── build/                    # Ninja build → FaceRecognition.exe
```

---

## 🚀 Build & Run

**Requirements:** CMake ≥ 3.20 · C++17 compiler · **Qt 6 Widgets only**
(the cascade XML ships in `assets/` — no OpenCV needed).

```bash
cd "Task 5"
cmake -S . -B build -G Ninja
cmake --build build
./build/FaceRecognition.exe
```

If the cascade file is missing, CMake only **warns** — put
`haarcascade_frontalface_default.xml` in `assets/` or set `OPENCV_CASCADE_FILE`.

**Typical session:**

1. **Dataset** → paste/select a folder (e.g. `gt_db/` from this repo) → set training
   share, impostors, face size → **Load dataset**.
2. **Eigenfaces** → set K → ☑ *Detect faces first* → **Train PCA** → inspect the mean
   face and eigenfaces; read the variance-kept %.
3. **Detection** → **Open image** → **Run detection** → **Recognize with PCA model**
   to see names overlaid on faces.
4. **Evaluation** → **Run evaluation** → read the tiles, metrics table and ROC curve.

---

## ⚠️ Notable Details & Gotchas

| Topic | Detail |
|---|---|
| **No OpenCV dependency** | Qt is used for widgets, `QImage` decoding, `QFile`/`QXmlStreamReader` only — everything else is hand-written |
| **Framing lockstep** | the two detection checkboxes are mutually synced; `PerformanceEvaluator` additionally warns when train/test detection settings disagree |
| **0 impostors ⇒ degenerate ROC** | loader and evaluator both warn; the GUI enforces ≥ 1 (default 2) |
| **Detector defaults** | `minNeighbors = 3` (not 4), `scaleFactor = 1.1`, `minFaceSize = 20` — the setters exist but the GUI never calls them |
| **Up to 3 scans/image** | working → padded → full-res; misses (`usedFallback`) are counted and reported |
| **Synchronous heavy calls** | `trainPca`/`runEvaluation` block the GUI thread (wait cursor + `processEvents()` from the log callback); only the detector's band loop is internally threaded (≤ 6 threads) |
| **Natural sort** | `s2` sorts before `s10` everywhere (subjects and files) |
| **Deterministic split** | `std::mt19937(42)` — same dataset → same train/test split every run |
| **Custom 5×7 font** | on-image labels are drawn with a hand-made bitmap font (`kFont` in `ImageOps.cpp`), not `QPainter` |
| **BT.601 gray, bilinear half-pixel resize, CDF equalization** — consistent across all stages |
| **Log dock capped** at 1000 blocks; every `log()` also mirrors to the status bar for 5 s |
| **`RocPlotWidget`** is credited as *"Person 4"* in `TaskManager.h` |

---

<div align="center">

**← Back to the [repository overview](../README.md)**

</div>
