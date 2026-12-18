<div align="center">

# 🟣 Task 4 — Thresholding & Segmentation Suite

**Eight classical segmentation methods in two groups** —
four thresholding techniques (grayscale) and four unsupervised
clustering/region methods (gray or color) — implemented from scratch
with Qt 6 + OpenCV.

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](#)
[![Qt6](https://img.shields.io/badge/Qt-6-41CD52?logo=qt&logoColor=white)](#)
[![OpenCV](https://img.shields.io/badge/OpenCV-5-5C3EE8?logo=opencv&logoColor=white)](#)
[![Target](https://img.shields.io/badge/target-SegmentationSuite-2563eb)](#build)

</div>

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Features at a Glance](#-features-at-a-glance)
3. [The 8 Methods](#-the-8-methods)
4. [UI Layout & Workflow](#-ui-layout--workflow)
5. [Architecture & Data Structures](#-architecture--data-structures)
6. [Algorithms & Logic](#-algorithms--logic)
   - [A1 — Optimal Thresholding](#a1--optimal-thresholding)
   - [A2 — Otsu Thresholding](#a2--otsu-thresholding)
   - [A3 — Spectral Thresholding (>2 modes)](#a3--spectral-thresholding-2-modes)
   - [A4 — Local (Adaptive) Thresholding](#a4--local-adaptive-thresholding)
   - [B1 — K-Means Segmentation](#b1--k-means-segmentation)
   - [B2 — Agglomerative (Ward) Segmentation](#b2--agglomerative-ward-segmentation)
   - [B3 — Region Growing](#b3--region-growing)
   - [B4 — Mean Shift Segmentation](#b4--mean-shift-segmentation)
7. [Parameter Reference](#-parameter-reference)
8. [Result Visualization](#-result-visualization)
9. [Project Structure](#-project-structure)
10. [Build & Run](#-build--run)
11. [Notable Details & Gotchas](#-notable-details--gotchas)

---

## 🎯 Overview

A desktop laboratory for the **Thresholding & Segmentation** assignment, split
into the original two-part structure:

| Part | Group | Methods | Input |
|---|---|---|---|
| **A — Thresholding** (Person 1 & 2) | global / adaptive thresholds | A1 Optimal · A2 Otsu · A3 Spectral · A4 Local | **grayscale only** |
| **B — Unsupervised segmentation** (Person 3 & 4) | clustering / regions | B1 K-Means · B2 Agglomerative · B3 Region Growing · B4 Mean Shift | gray **or** color |

The window shows **ORIGINAL IMAGE** and **OUTPUT IMAGE** side by side, a results
banner (`Time: XX.XX ms | info`) and a dark sidebar with the method list +
one parameter page per method.

---

## ✨ Features at a Glance

- **8 methods, one list** — selecting a row swaps the parameter page below it automatically.
- **"Use Color Image" checkbox** — visible only for Part B rows (Part A is always grayscale).
- **Live diagnostics** — every method returns an `infoText` summary: threshold values, iteration counts, foreground %, SSE, per-cluster population %, region/segment/seed counts, mean-shift iterations…
- **Deterministic K-Means** — fixed `mt19937(12345)` seed + 3 restarts ⇒ repeatable results.
- **Shortcuts** — `Ctrl+O` load image, `Ctrl+Enter` run method.
- **Wait cursor** during runs; the method list and Run button stay locked until an image is loaded.

---

## 🗂 The 8 Methods

| Row | Method | Namespace | Signature input | Core idea |
|---|---|---|---|---|
| A1 | Optimal Thresholding | `GlobalThresholding` | gray `cv::Mat` | iterative midpoint of class means |
| A2 | Otsu Thresholding | `GlobalThresholding` | gray `cv::Mat` | exhaustive max between-class variance |
| A3 | Spectral Thresholding (>2) | `AdaptiveSpectralThresholding` | gray `cv::Mat` | 1-D k-means over the histogram → multi-level |
| A4 | Local Thresholding | `AdaptiveSpectralThresholding` | gray `cv::Mat` | integral-image local mean − offset C |
| B1 | K-Means Segmentation | `ClusteringSegmentation` | `ImageData` | Lloyd + K-Means++, 3 restarts, from scratch |
| B2 | Agglomerative Segmentation | `ClusteringSegmentation` | `ImageData` | Ward linkage over quantized color bins |
| B3 | Region Growing | `SpatialSegmentation` | `ImageData` | grid seeds + 4-conn BFS + gap filling |
| B4 | Mean Shift Segmentation | `SpatialSegmentation` | `ImageData` | 5-D flat-kernel mode seeking + union-find |

---

## 🖥 UI Layout & Workflow

```
┌──────────────────────────────────────────────────────────────────────┐
│ Thresholding & Segmentation Suite                                     │
├──────────────┬───────────────────────────────────────────────────────┤
│ [Load Image] │  <method title>                    status: Completed. │
│ ─ METHODS ─  │  ┌───────────────────┐  ┌───────────────────┐         │
│ A1 Optimal   │  │  ORIGINAL IMAGE   │  │  OUTPUT IMAGE     │         │
│ A2 Otsu      │  └───────────────────┘  └───────────────────┘         │
│ A3 Spectral  │  Time: 12.40 ms  |  Otsu threshold = 118 | fg 43.2 %  │
│ A4 Local     │                                                       │
│ B1 K-Means   │  ─ PARAMETERS ─ (page per method)                     │
│ B2 Agglomer. │   [Epsilon / Modes / Window / K / Tolerance / hs,hr]  │
│ B3 Region    │  [☐ Use Color Image]  (Part B only)                   │
│ B4 MeanShift │  [▶ Run Method]                                       │
└──────────────┴───────────────────────────────────────────────────────┘
```

**Dispatch:** `runSelectedTask()` → `collectSettings()` (reads all 11 controls) →
`switch (taskList->currentRow())` → one of the 8 namespace functions →
`SegmentationResult { outputImage, computationTimeMs, infoText, isEmpty }`.

---

## 🏛 Architecture & Data Structures

There are **no algorithm classes** — everything is free functions in namespaces
with file-local helpers; the only class is the window.

| File | Contents |
|---|---|
| `main.cpp` | `QApplication` + `TaskManager` bootstrap |
| `include/DataStructures.h` | `ImageData`, `SegmentationSettings` (11 fields), `SegmentationResult` |
| `include/SegmentationLogic.h` | 8 function prototypes, grouped by "Person" |
| `include/TaskManager.h` + `src/TaskManager.cpp` (705 lines) | UI, dispatch, pixmap conversion |
| `src/GlobalThresholding.cpp` (179) | A1 + A2 |
| `src/AdaptiveSpectralThresholding.cpp` (246) | A3 + A4 |
| `src/ClusteringSegmentation.cpp` (415) | B1 + B2 |
| `src/SpatialSegmentation.cpp` (425) | B3 + B4 |

```cpp
struct SegmentationSettings {          // UI → algorithm bundle
    double optimalEpsilon = 0.5;       int   spectralModes   = 3;
    int    localBlockSize = 15;        double localOffsetC   = 5.0;
    bool   useColor       = true;      int   kClusters       = 4;
    int    maxIterations  = 100;       double regionThreshold= 15.0;
    int    numSeeds       = 10;        double spatialBandwidth = 15.0;
    double rangeBandwidth = 20.0;
};
struct SegmentationResult {            // uniform return
    cv::Mat outputImage;  double computationTimeMs = 0.0;
    std::string infoText; bool isEmpty = true;
};
```

---

## 🧮 Algorithms & Logic

### A1 — Optimal Thresholding

Iterative "isodata" method:

1. `T₀` = global mean intensity.
2. Loop (≤ **100** iterations): split `v ≤ T` / `v > T`, compute `meanLow`, `meanHigh`.
3. Update `T ← 0.5·(meanLow + meanHigh)`; stop when `|ΔT| < ε` (ε = `max(0.01, optimalEpsilon)`, UI default **0.5**).
4. Apply `cv::threshold(THRESH_BINARY)`; report `threshold | iterations | epsilon | foreground %`.

### A2 — Otsu Thresholding

Exhaustive scan `t = 0..255` over a hand-built 256-bin histogram with running
cumulative statistics; maximizes the **between-class variance**

```
variance(t) = w₀ · w₁ · (μ₀ − μ₁)²
```

(`settings` explicitly ignored — `(void)settings`). Reports `Otsu threshold = N | foreground %`.

### A3 — Spectral Thresholding (>2 modes)

> *Not frequency-domain* — "spectral" = **multi-level thresholding of the intensity
> histogram** for images with more than two modes.

1. `modes = clamp(spectralModes, 3, 8)` (UI 3–8, default 3).
2. **1-D k-means over the 256 levels** (`spectralPartition`):
   - init: evenly spaced centers `(c + 0.5)·255/modes`;
   - ≤ 100 iterations: assign each level to nearest center (`|level − center|`),
     update each center as the **histogram-weighted mean** `Σ(level·hist)/Σ(hist)`;
   - stop when max center shift `< 0.5`.
3. **Visualization LUT:** `lut[level] = round(255 · label / (modes − 1))` — each mode
   becomes an evenly spaced grey plateau.
4. Reported thresholds = **midpoints between neighbouring centers** + per-mode population %.

### A4 — Local (Adaptive) Thresholding

1. `blockSize = max(3, localBlockSize)`, **forced odd**, capped to odd ≤ `min(rows, cols)` (UI 3–101 step 2, default **15**).
2. **Hand-built integral image** (`std::vector<long long>`, stride `cols+1`, zero row/col).
3. Per pixel, window clipped at borders → `localMean` via the 4-corner formula — **O(1) per pixel**.
4. Decision: `pixel = 255 if src > localMean − C else 0`, `C = localOffsetC` (UI −50…50, default **5.0**).

### B1 — K-Means Segmentation

From-scratch Lloyd with production-grade details:

| Aspect | Implementation |
|---|---|
| **Feature space** | raw pixel values — 1 channel (gray) or 3 (BGR), chosen by `useColor`. No Lab/HSV, no spatial coordinates |
| **K** | `clamp(kClusters, 2, 16)` (UI default **4**) |
| **Init** | **K-Means++**: first center uniform random; later centers sampled ∝ minDist² (linear scan, fallback uniform) |
| **Distance** | squared Euclidean over channels |
| **Iteration** | assign + accumulate sums/counts/SSE → update = cluster mean; stop when no center moves > **1 intensity level** (`maxShift² < 1`), ≤ `maxIterations` (UI 10–500, default 100) |
| **Empty clusters** | re-seeded at the **worst-fitting pixel** |
| **Restarts** | **3 full runs**, keep the lowest SSE |
| **Seed** | `std::mt19937(12345)` — deterministic |
| **Render** | each pixel painted with its **cluster center color** |
| **Report** | `K | iterations | SSE | cluster % …` |

### B2 — Agglomerative (Ward) Segmentation

Full O(N²) agglomeration over pixels is infeasible, so the hierarchy is built over
**quantized color bins**:

1. Quantize: **3 bits/channel color → 512 bins** (shift 5), **5 bits gray → 32 bins**;
   accumulate `Bin{sum[3], count}` + `pixelBin[pixel]`.
2. One cluster per **populated** bin (mean = bin mean, weight = bin count).
3. **Ward Lance–Williams merge cost** for squared Euclidean:
   `cost(a,b) = ‖μa − μb‖² · wa·wb / (wa + wb)` — exhaustive argmin per merge.
4. Merge until `aliveCount = min(K, m)` (K read from the **same "Clusters (K)"** spinbox as B1).
5. Every bin → nearest surviving cluster → every pixel rendered through `pixelBin → binCluster → mean color`.
6. Report: `K | colour bins | Ward linkage | merges`.

### B3 — Region Growing

1. Input = color or gray per `useColor`; `tolerance = max(0.1, regionThreshold)` (UI 1–100, default **15.0**), compared **squared**.
2. **Grid seeds:** `grid = round(sqrt(numSeeds))` seeds at cell centers — UI "Seeds" 10 → `grid = 3` → **9 actual seeds** (reported).
3. **BFS growth** with `std::deque`, **4-connectivity**; accept a pixel iff
   `featureDistance(pixel, regionMean) ≤ tolerance²` and it's unlabeled.
4. **Incremental mean** on every acceptance: `mean += (value − mean)/k`.
5. **Gap-filling passes:** leftover pixels join the neighbouring region with the closest mean until no progress → complete partition.
6. **Render:** color mode → every pixel painted with its **region mean color**; gray mode → `255·(label % 8)/7` (8-level palette).
7. Report: `Seeds | regions | tolerance | unassigned px` (should end at 0).

### B4 — Mean Shift Segmentation

Three phases, no OpenCV mean-shift call:

1. **Mode seeking** (per pixel, rows in parallel via `cv::parallel_for_`):
   - joint **5-D domain (x, y, B, G, R)**, **flat (uniform) kernel**;
   - spatial window `hs` (circular: `half = √(hs² − dy²)` per row), color window `hr`
     (gray input is promoted to BGR and `hr²` is ×3 to compensate);
   - shift to the window mean; stop when no samples, `shift² ≤ 1.0`, or `maxIterations`
     (UI 10–500, default 100).
2. **Segmentation:** **union-find** (path compression) over right/down neighbour pairs —
   merge when converged modes are within `hs²` spatially **and** `hr²` in color.
3. **Render:** each segment painted with the mean of its members' converged mode colors
   (converted back to gray if the input was gray).
4. Report: `hs | hr | segments | avg iterations`.

---

## 🎛 Parameter Reference

| Row | Parameter | Widget | Range | Default | Algorithm-side clamp |
|---|---|---|---|---|---|
| A1 | Epsilon | DoubleSpin | 0.01 – 10.0 | **0.5** | `≥ 0.01`, ≤ 100 iterations |
| A2 | — | — | — | — | exhaustive 0..255 |
| A3 | Modes (>2) | Spin | 3 – 8 | **3** | clamp 3..8 |
| A4 | Window Size | Spin | 3 – 101 step 2 | **15** | ≥3, forced odd |
| A4 | Offset C | DoubleSpin | −50.0 – 50.0 | **5.0** | — |
| B1 | Clusters (K) | Spin | 2 – 16 | **4** | clamp 2..16 |
| B1 | Max Iter | Spin | 10 – 500 | **100** | shared with B4 |
| B2 | *(K from B1 page)* | — | 2 – 16 | 4 | bins 512 / 32 |
| B3 | Tolerance | DoubleSpin | 1.0 – 100.0 | **15.0** | `≥ 0.1`, squared compare |
| B3 | Seeds | Spin | 1 – 200 | **10** | actual = `round(√n)²` |
| B4 | Spatial (hs) | DoubleSpin | 1.0 – 100.0 | **15.0** | `≥ 1.0` |
| B4 | Range (hr) | DoubleSpin | 1.0 – 100.0 | **20.0** | `≥ 1.0` |

*Shared settings:* `kClusters` feeds **B1 + B2**; `maxIterations` feeds **B1 + B4**;
`useColor` affects **B1–B4 only**.

---

## 🎨 Result Visualization

| Method | Output type |
|---|---|
| A1, A2, A4 | **binary mask** (0/255) as grayscale |
| A3 | **quantized grey-band image** (mode index → evenly spaced level) |
| B1, B2, B3(color), B4(color) | **mean-color "posterized" segmentation** |
| B3, B4 (gray mode) | grey-level painted regions |

No overlays, no colormaps, no blending — outputs are shown raw via `matToPixmap`
(1-ch → `Format_Grayscale8`, 3-ch → BGR2RGB `Format_RGB888`), scaled
`KeepAspectRatio | SmoothTransformation` and re-scaled on every `resizeEvent`.

---

## 🌳 Project Structure

```
Task 4/
├── CMakeLists.txt            # Qt6::Widgets + OpenCV, C++17, AUTOMOC
├── README.md                 # this document
├── main.cpp
├── include/
│   ├── TaskManager.h         # the only QObject
│   ├── SegmentationLogic.h   # 8 prototypes grouped by contributor
│   └── DataStructures.h      # ImageData / SegmentationSettings / SegmentationResult
├── src/
│   ├── TaskManager.cpp                 # 705 lines — UI + dispatch
│   ├── GlobalThresholding.cpp          # 179 lines — A1, A2
│   ├── AdaptiveSpectralThresholding.cpp# 246 lines — A3, A4
│   ├── ClusteringSegmentation.cpp      # 415 lines — B1, B2
│   └── SpatialSegmentation.cpp         # 425 lines — B3, B4
└── build/                    # MinGW Makefiles (checked-in) → SegmentationSuite.exe
```

---

## 🚀 Build & Run

**Requirements:** CMake ≥ 3.16 · C++17 · Qt 6 Widgets · OpenCV 4/5

```bash
cd "Task 4"
cmake -S . -B build              # reuses the shipped MinGW Makefiles cache
# or: cmake -S . -B build -G Ninja   (delete build/ first — generators can't mix)
cmake --build build
./build/SegmentationSuite.exe
```

**Typical session:**

1. **Load Image** (`Ctrl+O`) — unlocks the method list.
2. Part A: pick e.g. **A2 Otsu** → **Run Method** (`Ctrl+Enter`) → binary mask + threshold info.
3. Part B: enable **Use Color Image**, set K/tolerance/hs-hr → run → posterized segmentation.
4. Compare outputs by re-running other methods — the original panel never changes.

---

## ⚠️ Notable Details & Gotchas

| Topic | Detail |
|---|---|
| **OpenCV usage is minimal** | `imread`, `threshold(THRESH_BINARY)` (A1/A2 only), `countNonZero`, `cvtColor`, `parallel_for_`, `saturate_cast`. **Not used:** `cv::kmeans`, `adaptiveThreshold`, `threshold(OTSU)`, `pyrMeanShiftFiltering`, `floodFill`, `watershed`, `connectedComponents` |
| **Part A ignores `useColor`** entirely; **Otsu ignores `settings`** entirely (`(void)settings`) |
| **No evaluation metrics** — no IoU/Dice/ARI or ground truth; the only numbers are timing + `infoText` diagnostics |
| **No save/export** of results — display only |
| **Deterministic but shared RNG** — K-Means++ and the 3 restarts consume the same `mt19937(12345)` stream |
| **Agglomerative is O(m²) over bins**, not pixels — a deliberate, documented approximation |
| **Region growing guarantees full coverage** via gap-filling (`unassigned px` should read 0) |
| **Gray mean-shift** inflates `hr²` by 3× to compensate for the triplicated channel distance |
| **"Use Color Image" visibility rule** — `row >= 4` in the list |
| **Synchronous GUI** — wait cursor only; the heavy loops are the algorithms themselves (mean shift is the sole row-parallel one) |

---

<div align="center">

**← Back to the [repository overview](../README.md)**

</div>
