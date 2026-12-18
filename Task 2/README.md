<div align="center">

# 🟢 Task 2 — Computer Vision Studio · Shapes & Contour Detection

**Four classical CV pipelines implemented 100 % from scratch** —
Canny edges, Hough lines & circles, Hough ellipse detection and a greedy
active contour — with **Qt as the only dependency** (no OpenCV).

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](#)
[![Qt](https://img.shields.io/badge/Qt-6%20%7C%205-41CD52?logo=qt&logoColor=white)](#)
[![OpenCV](https://img.shields.io/badge/OpenCV-none-brightgreen)](#)
[![Target](https://img.shields.io/badge/target-ComputerVisionApp-2563eb)](#build)

</div>

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Features at a Glance](#-features-at-a-glance)
3. [UI Layout & Workflow](#-ui-layout--workflow)
4. [Architecture](#-architecture)
5. [Algorithms & Logic](#-algorithms--logic)
   - [Canny Edge Detector](#1-canny-edge-detector)
   - [Hough Line Transform](#2-hough-line-transform)
   - [Hough Circle Transform](#3-hough-circle-transform)
   - [Ellipse Detector](#4-ellipse-detector)
   - [Active Contour (Greedy Snake)](#5-active-contour-greedy-snake)
   - [ImageUtils](#6-imageutils)
6. [Parameter Reference](#-parameter-reference)
7. [Data Flow](#-data-flow)
8. [Project Structure](#-project-structure)
9. [Build & Run](#-build--run)
10. [Notable Details & Gotchas](#-notable-details--gotchas)

---

## 🎯 Overview

Load an image → it is converted **once** to a grayscale matrix → run any of the
four pipelines → results appear side-by-side with colored overlays drawn on the
original:

| Pipeline | Overlay color | Output |
|---|---|---|
| Canny edges | white edge map | binary edge image |
| Hough lines | 🔴 red, width 2 | line segments through (ρ, θ) |
| Hough circles | 🟢 green, width 2 | detected circles |
| Ellipse detection | 🟡 yellow, width 2 | axis-aligned ellipses |
| Active contour | 🔵 cyan, width 2 | closed snake + metrics readout |

Everything runs **synchronously on the GUI thread** with a faked loading UI
(indeterminate progress bar + `QApplication::processEvents()`).

---

## ✨ Features at a Glance

| Tab | Group | Controls | Button |
|---|---|---|---|
| **Shapes** | Canny Edge Detector | kernel size, σ, low & high threshold | **Run Canny** |
| **Shapes** | Hough Transform | line votes; circle min/max radius, votes | **Detect Lines** / **Detect Circles** |
| **Shapes** | Ellipse Detection | votes threshold (perimeter coverage %) | **Detect Ellipses** |
| **Snake** | Snake Initialization | points, radius, center X/Y, iterations, auto-init ☑ | **Evolve Snake** |
| **Snake** | Contour Metrics | read-only output: perimeter, area, chain code | — |

- **Shared edge map:** Hough and ellipse detection consume Canny's `edgeMatrix` and **auto-run Canny first** if it's empty.
- **Stacking overlays:** results are *not* cleared between runs (only on new image load), so lines + circles + ellipses + snake can all be visible at once.
- **No mouse interaction** — everything is buttons, spin boxes and one checkbox; `resizeEvent` re-renders both viewports smoothly.

---

## 🖥 UI Layout & Workflow

```
┌──────────────────────────────────────────────────────────────────────┐
│  Computer Vision Studio – Shape & Contour Detection                  │
├───────────────┬──────────────────────────────────────────────────────┤
│ [📁 Load Image]│                                                    │
│ ┌─ Tabs ─────┐ │   ┌──────────────────┐   ┌──────────────────┐      │
│ │ Shapes     │ │   │  Original Image  │   │ Processed Image  │      │
│ │  Canny     │ │   │                  │   │  (edge map or    │      │
│ │  Hough     │ │   │   (grayscale)    │   │   overlay canvas)│      │
│ │  Ellipse   │ │   └──────────────────┘   └──────────────────┘      │
│ │ Snake      │ │                                                    │
│ │  Init      │ │   status: "✅ Completed."   [▁▁▁▁ pulsing bar]      │
│ │  Metrics   │ │                                                    │
│ └────────────┘ │                                                    │
└───────────────┴──────────────────────────────────────────────────────┘
```

**Loading workflow:** `startLoading(task)` sets status *"⏳ … Please wait."*, shows the
indeterminate bar, **disables the whole control panel**, sets `Qt::WaitCursor` and
pumps `processEvents()` so the repaint lands before the blocking computation.

---

## 🏛 Architecture

| File | Entity | Responsibility |
|---|---|---|
| `Types.h` | `GrayImage = std::vector<std::vector<double>>` + `Point2D`, `LineParam`, `CircleParam`, `EllipseParam` | shared POD types (0–255 doubles) |
| `MainWindow.{h,cpp}` | `MainWindow : QMainWindow` | entire GUI: control panel, tabs, slots, overlay drawing, loading indicator (413 lines) |
| `ImageUtils.{h,cpp}` | `namespace ImageUtils` | `qImageToGrayMatrix` (BT.601 luma) ⇄ `grayMatrixToQImage` |
| `CannyEdgeDetector.{h,cpp}` | static class | 4-stage Canny, each stage individually callable |
| `HoughTransform.{h,cpp}` | static class | ρ–θ line Hough + gradient-normal circle Hough (552 lines, largest file) |
| `EllipseDetector.{h,cpp}` | static class | 4-parameter Hough vote + NMS + chamfer re-fit (363 lines) |
| `ActiveContour.{h,cpp}` | static class | greedy snake + chain-code/perimeter/area analysis (322 lines) |

All algorithm classes are **stateless static-method** containers; only
`MainWindow` holds state (gray matrix, edge matrix, result vectors, snake).

---

## 🧮 Algorithms & Logic

### 1. Canny Edge Detector

`CannyEdgeDetector::detectEdges(gray, params)` runs four stages:

| Stage | Implementation |
|---|---|
| **① Gaussian smoothing** | kernel `exp(−(x²+y²)/2σ²) / (2πσ²)` **normalized to sum 1**, forced odd size; general `convolve2D` with **replicate (clamp) borders** |
| **② Sobel gradients** | 3×3 `Kx = [[-1,0,1],[-2,0,2],[-1,0,1]]`, `Ky` transpose via the same convolver; `magnitude = hypot(Gx,Gy)`, `angle = atan2` mapped to **[0°, 180°)** |
| **③ Non-maximum suppression** | 4 quantization sectors (0°: horizontal, 45°, 90°, 135°) → pick the two neighbours along the gradient direction; keep pixel iff `current ≥ both`; pixels with `magnitude ≤ 1e-4` and the 1-px border are skipped |
| **④ Hysteresis** | three-level labels `{0, 100, 255}`: `≥ high → strong`, `≥ low → weak`; strong pixels seed a queue → **BFS over 8 neighbours** promotes weak→strong; final sweep zeroes everything not 255 |

Defaults: **kernel 5 · σ 1.4 · low 20 · high 50**.

### 2. Hough Line Transform

Classic ρ–θ accumulator (`HoughTransform::detectLines`):

1. `diagonal = hypot(W−1, H−1)`; accumulator `ρ ∈ [−diag, +diag]` at `rhoRes = 1.0`,
   `θ ∈ [0, π)` at `thetaRes ≈ 1°`.
2. Every edge pixel votes for **all** θ: `ρ = x·cosθ + y·sinθ`.
3. **Peak detection:** `votes ≥ threshold` (default 100) *and* local maximum in a
   **5×5** neighbourhood, with **θ-wraparound handling** (wrapping θ by ±π inverts the
   ρ sign — remapped via `invertRho`) and deterministic tie-breaking.
4. **Deduplication:** `rhoTolerance = max(2, 4·rhoRes)`, `thetaTolerance = max(2·thetaRes, π/180)`,
   angle difference wrapped and ρ sign flipped when `|Δθ| > π/2`.

*Rendering:* each line is drawn as a 3000-px segment through the normal point
`(ρcosθ, ρsinθ)` along `(-sinθ, cosθ)` — effectively full-image length.

### 3. Hough Circle Transform

Gradient-direction voting (`detectCircles(gray, edgeMap, params)`):

1. **Zhang–Suen-style thinning** of the edge map → 1-px skeleton
   (2-pass iterative removal, topology-preserving).
2. 3×3 weighted smoothing `[[1,2,1],[2,4,2],[1,2,1]]/16` → Sobel Gx/Gy.
3. Per skeleton pixel: normal = normalized gradient if `magnitude > 8`,
   otherwise **PCA of the 5×5 neighbourhood covariance**
   (tangent `θ = ½·atan2(2Cxy, Cxx−Cyy)`, normal `(-sinθ, cosθ)`; skipped when isotropic).
4. For each `r ∈ [minRadius, maxRadius]`: each edge point votes for **two** candidate
   centres `p ± r·normal`.
5. Peaks: `votes ≥ minVotes` and local maximum in a radius-`max(2, min(5, r/12))` window.
6. **Support verification:** 72 angular bins; a point counts iff
   `|dist − r| ≤ max(1.5, r·0.0125)` **and** radial alignment `|normal · d̂| ≥ 0.70`;
   require `occupiedBins/72 ≥ threshold %`.
7. Sort by votes/support, dedup with center/radius tolerances.

Defaults: **r 15–80 · support threshold 50 % · minVotes 16 (internal)**.

### 4. Ellipse Detector

A **4-parameter Hough search over (a, b, cx, cy)** for **axis-aligned** ellipses
(`angle ≡ 0`; rotation is handled only in drawing code):

| Phase | Logic |
|---|---|
| **Downscale** | shrink so the longest side ≤ `workingSize` (300) using **max-pooling** (keeps thin edges alive, merges thick-line sides) |
| **Vote** | for each `(a, b)` grid pair (`axisStep = 5`, skipping near-circles `|a−b| < 10`): every edge pixel votes for centre `(x − a·cos t, y − b·sin t)` over `angleStep = 2°`; proposal threshold uses the **Ramanujan perimeter approximation** `π(3(a+b) − √((3a+b)(a+3b)))` |
| **NMS peaks** | local maxima in a 5×5 window, scored `votes/perimeter`, top 300 kept |
| **Coverage verification** | 180 samples around the candidate; a sample hits if an **unclaimed** edge pixel lies in its 3×3 window |
| **Hill-climb refine** | ≤ 40 iterations of ±1-px moves in (cx, cy, a, b) maximizing coverage |
| **Greedy acceptance** | reject `|a−b| < 0.2·max(a,b)` (near-circles), require `hits ≥ threshold% × 180` twice, then **claim** ±2-px neighbourhoods; up to `maxResults = 10` |
| **Full-res re-fit** | **3-4 chamfer distance transform** (2 passes) → minimize mean chamfer cost over 360 perimeter samples (cap 6.0) with coordinate descent (steps `s, s/2, …, 1`); requires `onEdge ≥ thr% × 360` on a 5×5 test |

Speed guards: ≤ 6000 voting points (strided subsample), max-pooled working map.

### 5. Active Contour (Greedy Snake)

**Greedy** evolution (not gradient descent): each of the `n` contour points tests
**9 candidates** (3×3 neighbourhood, index 4 = stay) and moves to the minimum-energy one.

| Energy term | Formula | UI weight |
|---|---|---|
| Continuity | `(avgDist − ‖candidate − prev‖)²` | α = **1.0** |
| Curvature | `‖v(i−1) − 2v(i) + v(i+1)‖²` (discrete 2nd derivative) | β = **0.3** *(lower lets it bend into notches)* |
| External | `−mag²` where `mag²` = Sobel magnitude² of a **σ = 2 Gaussian-blurred** image, globally normalized to [0,1] | γ = **2.5** *(higher hugs the edge harder)* |

- `eCont`/`eCurv` are **max-normalized over the 9 candidates** before weighting.
- **Auto-init** (`estimateInitialCircle`): background = median of border pixels →
  adaptive threshold `0.25·maxDiff` → object bbox centre + farthest object pixel + 15 px margin;
  falls back to the manual centre/radius spinboxes when the image is nearly uniform (`maxDiff < 10`).
- **Early stop** when no point moves.
- **Post-processing:** Freeman **8-direction chain code** (Bresenham-rasterized segments),
  **perimeter** (Σ hypot), **area** (Shoelace/Green's theorem).

Defaults: **40 points · radius 60 · 50 iterations** (UI), header defaults differ (see gotchas).

### 6. ImageUtils

| Function | Logic |
|---|---|
| `qImageToGrayMatrix` | convert to `Format_RGB888`, per-pixel `0.299R + 0.587G + 0.114B` (BT.601) → `h × w` double matrix |
| `grayMatrixToQImage` | `Format_Grayscale8`, `clamp(v, 0, 255)`; null QImage for empty input |

---

## 🎛 Parameter Reference

| Area | Parameter | UI default | Range | Header default (if different) |
|---|---|---|---|---|
| Canny | kernel size | 5 | 1–31 step 2 (forced odd) | 5 |
| Canny | σ | 1.4 | 0.1–10 | 1.4 |
| Canny | low / high threshold | 20 / 50 | 0–255 | 20 / 50 |
| Hough lines | votes threshold | 100 | 0–1000 | 100 |
| Hough circles | min / max radius | 15 / **80** | 1–500 | 15 / **60** |
| Hough circles | votes (support %) | **50** | 1–100 | **30** |
| Ellipse | threshold (coverage %) | **40** | 1–100 | **60** |
| Snake | points | 40 | 10–500 | 40 |
| Snake | radius | **60.0** | 5–500 | **50.0** |
| Snake | center X/Y | image center on load | 0–2000 | {0,0} |
| Snake | iterations | **50** | 1–1000 | **80** |
| Snake | auto-detect center & radius | ☑ on | — | — |
| Snake | α / β / γ (hard-coded) | **1.0 / 0.3 / 2.5** | — | 1.0 / 1.0 / 1.2 |

---

## 🔀 Data Flow

```
[Load Image...] ──► loadedImage (QImage)
     └─ grayMatrix = qImageToGrayMatrix()      ← single conversion, shared by ALL algorithms
     └─ snake center spins ← image center     └─ clear lines/circles/ellipses/snake/edges

runCanny()              grayMatrix ──► edgeMatrix ──► resultView (edge map)
runHoughLines()   ┐
runHoughCircles() ├─ if edgeMatrix empty → runCanny() first
runEllipses()     ┘   └─► Hough/Ellipse(gray, edges) ──► result vectors
runActiveContour()     [auto-init circle] ─► evolve ─► metrics text ─► snake contour

overlayPrimitivesOnImage():
   canvas = loadedImage + QPainter(Antialiasing)
   red lines · green circles · yellow ellipses · cyan snake polyline
   ──► resultView
```

---

## 🌳 Project Structure

```
Task 2/
├── CMakeLists.txt            # Qt only (Qt6 preferred, Qt5 fallback), C++17, AUTOMOC
├── README.md                 # this document
├── include/
│   ├── Types.h               # GrayImage, Point2D, LineParam, CircleParam, EllipseParam
│   ├── MainWindow.h
│   ├── ImageUtils.h
│   ├── CannyEdgeDetector.h
│   ├── HoughTransform.h
│   ├── EllipseDetector.h
│   └── ActiveContour.h
├── src/
│   ├── main.cpp              # Fusion style, shows MainWindow
│   ├── MainWindow.cpp        # 413 lines — UI + dispatch + overlays
│   ├── ImageUtils.cpp
│   ├── CannyEdgeDetector.cpp # 246 lines
│   ├── HoughTransform.cpp    # 552 lines
│   ├── EllipseDetector.cpp   # 363 lines
│   └── ActiveContour.cpp     # 322 lines
└── build/                    # Ninja build → ComputerVisionApp.exe
```

---

## 🚀 Build & Run

**Requirements:** CMake ≥ 3.16 · C++17 compiler · Qt 6 (or Qt 5) Widgets —
**nothing else** (no OpenCV).

```bash
cd "Task 2"
cmake -S . -B build -G Ninja
cmake --build build
./build/ComputerVisionApp.exe
```

**Typical session:**

1. **Load Image** — the grayscale matrix is computed once.
2. **Run Canny** — produces the shared edge map (needed automatically by the rest).
3. **Detect Lines / Circles / Ellipses** — overlays stack on the result view.
4. Switch to the **Snake** tab → **Evolve Snake** (auto-init on by default) →
   read perimeter, area and the Freeman chain code in the metrics box.

---

## ⚠️ Notable Details & Gotchas

| Topic | Detail |
|---|---|
| **No OpenCV at all** | zero `cv::` matches in the whole task — even thinning, chamfer DT, chain code, Bresenham and the Ramanujan formula are hand-written (academic constraint) |
| **Ellipse = axis-aligned only** | `angle` is always 0.0; the rotation in `drawEllipse` is effectively a no-op today |
| **UI vs header defaults** | circle radius max 80 (header 60), circle support 50 % (header 30 %), ellipse 40 % (header 60 %), snake β/γ = 0.3/2.5 (header 1.0/1.2) — the **UI values** are what actually run |
| **"Votes Threshold" label** | for ellipses it's a **perimeter-coverage percentage (1–100)**, not raw votes |
| **Snake runs on the gray image**, not the edge map — an independent pipeline |
| **Overlays accumulate** between runs; only a new image load clears them |
| **Synchronous GUI** | the loading bar is cosmetic (`processEvents()`), no `QThread`/`QtConcurrent` |
| **`SnakeMetrics` in `Types.h`** | declared but unused — metrics are formatted straight into the `QTextEdit` |
| **Hough circle `minVotes = 16`** | internal, never exposed; the UI "Circle Votes" maps to the **support percentage** |

---

<div align="center">

**← Back to the [repository overview](../README.md)**

</div>
