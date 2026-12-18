<div align="center">

# 🟡 Task 3 — CV Feature Analysis Suite

**Harris corners → SIFT descriptors → SSD / NCC matching** —
the classic local-feature pipeline, written **from scratch**
(OpenCV used only for image I/O and its `cv::Mat` / `cv::KeyPoint` / `cv::DMatch` containers).

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](#)
[![Qt6](https://img.shields.io/badge/Qt-6-41CD52?logo=qt&logoColor=white)](#)
[![OpenCV](https://img.shields.io/badge/OpenCV-I%2FO%20%2B%20containers-5C3EE8?logo=opencv&logoColor=white)](#)
[![Target](https://img.shields.io/badge/target-FeatureExtractionApp-2563eb)](#build)

</div>

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Features at a Glance](#-features-at-a-glance)
3. [UI Layout & Workflow](#-ui-layout--workflow)
4. [Architecture](#-architecture)
5. [Data Structures](#-data-structures)
6. [Algorithms & Logic](#-algorithms--logic)
   - [Task 1 — Harris Corner Detection](#task-1--harris-corner-detection)
   - [Task 2 — SIFT Descriptors](#task-2--sift-descriptors)
   - [Tasks 3 & 4 — SSD / NCC Matching](#tasks-3--4--ssd--ncc-matching)
   - [MatchingPanel — the two-image view](#matchingpanel--the-two-image-view)
7. [Parameter Reference](#-parameter-reference)
8. [Data Flow](#-data-flow)
9. [Caching & Timing](#-caching--timing)
10. [Project Structure](#-project-structure)
11. [Build & Run](#-build--run)
12. [Notable Details & Legacy Code](#-notable-details--legacy-code)

---

## 🎯 Overview

A four-task teaching suite whose sidebar mirrors the assignment:

| Sidebar task | Algorithm | Implemented in |
|---|---|---|
| **1. Harris Corner Detection** | Harris & Stephens response with scale-space pre-blur | `src/FeatureDetection.cpp` |
| **2. SIFT Descriptors** | full Lowe-2004 pipeline: DoG detector + 128-D descriptor | `src/FeatureDescription.cpp` |
| **3. SSD Matching** | brute-force sum-of-squared-differences + ratio test | `src/FeatureMatching.cpp` |
| **4. NCC Matching** | zero-mean unit-norm correlation + ratio test | `src/FeatureMatching.cpp` |

The header comment in each algorithm file states the design rule explicitly:
**"implemented FROM SCRATCH"** — no `cv::cornerHarris`, `cv::GaussianBlur`, `cv::Sobel`,
`cv::threshold`, `cv::SIFT`, `cv::BFMatcher`, `cv::norm`. `cv::Mat` appears only as an
image container; all overlays are drawn with `QPainter`.

---

## ✨ Features at a Glance

- **Dark IDE-style UI** — 264 px sidebar (brand → Load Image → task list → Run Task → results card) + content area (title, status, params, image, results).
- **Dynamic parameter row** — `sigma` (0.5–10.0) and `maxKeypoints` (0 = *all*) appear only on the Harris/SIFT tabs; matching tabs swap in the two-image `MatchingPanel` instead.
- **Keypoint overlay** — green circles sized `kp.size` drawn over the loaded image after a run.
- **Ratio-test sliders embedded in the task list** — rows 3 & 4 grow to 58 px and contain an *SSD Ratio Test / NCC Ratio Test* slider (1–100 → 0.01–1.00, default **0.65**), painted around by a custom `MatchTabDelegate` that keeps the pill highlight at 44 px.
- **Side-by-side match canvas** — full-resolution `Image 1 | Image 2` with HSV-colored lines (`hue = i·47 mod 360`) and endpoint rings, mimicking `cv::drawMatches`.
- **Gating** — the task list stays locked until an image is loaded.

---

## 🖥 UI Layout & Workflow

```
┌───────────────────────────────────────────────────────────────────────────┐
│ CV Feature Analysis Suite                                                 │
├──────────────┬────────────────────────────────────────────────────────────┤
│ [Load Image] │  <Task title>                        status: Ready         │
│ [Load 2nd  ] │  σ [1.0]   max keypoints [all]                            │
│ ─ TASKS ─    │  ┌──────────────────────────────────────────────────┐      │
│ 1 Harris     │  │                                                  │      │
│ 2 SIFT       │  │   image label (green keypoint circles)           │      │
│ 3 SSD ▸ratio │  │                                                  │      │
│ 4 NCC ▸ratio │  └──────────────────────────────────────────────────┘      │
│ [▶ Run Task] │  Results: Corners found: N · X ms                          │
│ results card │  (matching tabs show MatchingPanel canvas instead)         │
└──────────────┴────────────────────────────────────────────────────────────┘
```

| Action | Handler | Algorithm called |
|---|---|---|
| Load Image… | `loadSelectedImage` | `cv::imread` (color **and** gray), caches pixmap, invalidates features/matches |
| Run on tab 1 | `runHarrisTask` | `computeHarrisCorners(gray, sigma, maxKeypoints)` |
| Run on tab 2 | `runSIFTTask` | `computeSIFT(imageData)` |
| Run on tabs 3/4 | `MatchingPanel::run()` | `computeSIFT` × 2 (cached) → `matchSSD` / `matchNCC` with `ratio = slider/100` |
| Ratio slider move | lambda | updates the numeric label only — applied on next Run |
| Resize | `resizeEvent` | re-fit only |

---

## 🏛 Architecture

| File | Responsibility |
|---|---|
| `include/TaskManager.h` + `src/TaskManager.cpp` (675 lines) | main window, dark stylesheet, image loading, task dispatch, result reporting |
| `include/FeatureLogic.h` | the **algorithm API** — `FeatureDetection`, `FeatureDescription`, `FeatureMatching` namespaces |
| `include/DataStructures.h` | `ImageData`, `FeatureSet`, `MatchResult` PODs |
| `include/MatchingPanel.h` + `src/MatchingPanel.cpp` (413 lines) | embedded two-image matching view + ratio sliders + canvas |
| `src/FeatureDetection.cpp` (365 lines) | Harris pipeline |
| `src/FeatureDescription.cpp` (673 lines) | full SIFT |
| `src/FeatureMatching.cpp` (235 lines) | SSD / NCC cores + 4 public overloads |
| `include/MatchingWindow.h` + `src/MatchingWindow.cpp` | ⚠️ **not in `CMakeLists.txt`** — legacy standalone window, never compiled |

---

## 📦 Data Structures

| Struct | Fields | Notes |
|---|---|---|
| `ImageData` | `filePath`, `grayscaleImage`, `colorImage`, `isLoaded` | both BGR and gray loaded up-front |
| `FeatureSet` | `std::vector<cv::KeyPoint> keypoints`, `cv::Mat descriptors`, `computationTimeMs`, `descriptionTimeMs`, `isEmpty` | descriptors = `N × 128 CV_32F` for SIFT |
| `MatchResult` | `std::vector<cv::DMatch> matches`, `matchingTimeMs`, `method` ("SSD"/"NCC"), `isEmpty` | distance field = raw SSD or `1 − NCC` |

---

## 🧮 Algorithms & Logic

### Task 1 — Harris Corner Detection

`FeatureDetection::computeHarrisCorners(gray, sigma, maxKeypoints)`

```
gray8 ──► gaussianBlur8(σ)          separable, radius ⌈3σ⌉, normalized, replicate borders
      ──► Sobel Ix, Iy              3×3 kernels scaled by ⅛, replicate borders
      ──► structure tensor M        A = ⟨Ix²⟩, B = ⟨Iy²⟩, C = ⟨Ix·Iy⟩
                                    window radius = max(1, round(σ))  ← matches detection scale
      ──► R = det(M) − k·trace(M)²  k = 0.04 (hard-coded)
      ──► threshold = 1 % · max(R)
      ──► 3×3 non-maximum suppression (plateau-aware: first raster-order tie wins)
      ──► sort by response ↓, cap to maxKeypoints
      ──► kp.size = 6σ   ← the documented scale contract for the SIFT stage
```

| Detail | Value |
|---|---|
| Harris k | **0.04** |
| Threshold | **1 % of max response** (global) |
| Gradient scale | **⅛** on both Sobel kernels |
| Keypoint size | `6·σ` (diameter of the ~3σ gradient window) |
| Angle | −1 (unset) — Harris doesn't orient |
| Guards | empty image, σ ≤ 0, maxKeypoints < 0, image < 3×3 → empty `FeatureSet` |

### Task 2 — SIFT Descriptors

`FeatureDescription::computeSIFT(imageData)` — a complete from-scratch SIFT
(DoG scale-space detector + 128-D descriptor). It **detects its own keypoints**
(it does not consume Harris output).

**Constants:**

| Constant | Value | Meaning |
|---|---|---|
| `kBaseSigma` / σ₀ | **1.6** | smallest scale |
| `kSiftLayers` (S) | **3** | scales per octave |
| `kSiftInitBlur` | **0.5** | assumed input blur |
| `kSiftUpsample` | **true** | 2× bilinear upsample first (Lowe/OpenCV default) |
| `kSiftContrastThr` | **0.04** | low-contrast rejection (0..1 scale) |
| `kSiftEdgeThr` | **10.0** | Lowe's edge ratio r |
| `kSiftBorder` | **5** | ignored border px |
| `kSiftMaxIters` | **5** | sub-pixel refinement iterations |
| `kOriBins` | **36** | orientation histogram bins |
| `kOriSigmaFact` / `kOriRadiusFact` | **1.5 / 4.5** | orientation window σ / patch radius × σ_kp |
| `kOriPeakRatio` | **0.8** | secondary orientation peaks kept (multi-orientation ON) |
| `kDescWidth × kDescBins` | **4 × 8** | → **128-D** descriptor |
| `kCellScale` | **3.0** | cell width = 3·σ_kp |
| `kMagClamp` | **0.2** | L2 clamp (Lowe) |

**Pipeline:**

1. `toFloatGray` (BT.601; non-8-bit min–max stretched) → optional **2× upsample**.
2. Per octave: **6 Gaussian levels** (incremental σ `√((σ·2^(1/S))² − σ²)`) → **5 DoG** layers.
3. **Extrema:** 26-neighbour comparison across 3 DoG layers, layers 1..S, 5-px border ignored, early magnitude test.
4. **Refine:** ≤ 5 iterations of 3×3×3 quadratic Taylor fit (`H·t = −g`, cofactor solve); then **low-contrast** rejection `|contr|·S < 0.04·255` and **edge** rejection `tr²·r ≥ (r+1)²·det` with `r = 10`.
5. **Orientation:** Gaussian-weighted 36-bin histogram over radius 4.5σ, one `[1 4 6 4 1]/16` smoothing pass, parabolic peak interpolation, keep peaks ≥ 0.8×max → multiple keypoints per location.
6. **Descriptor:** rotate to dominant orientation → 4×4 cells (cell = 3σ) × 8 orientation bins, Gaussian weighting, **trilinear interpolation** into a (D+2)²×(O+2) histogram, wrap orientation ends, **L2 → clamp 0.2 → L2** (flat patches rejected).
7. **Threading:** `parallelFor` — `min(hardware_concurrency, 8)` threads, atomic chunked work-stealing (opt-out macro `FD_NO_THREADS` for MinGW).
8. Coordinates mapped back through the inverse upsample; octaves stop when `min(w,h) < 16`.

Output: `keypoints` + `descriptors (N × 128 CV_32F)`, timing split into
`computationTimeMs` (whole pipeline) and `descriptionTimeMs` (orientation + descriptor phase).

> **Scaling note:** descriptors stay **unit-L2 in [0, 0.2]** (`kOpenCVScale = false`) —
> they are *not* ×512/255-saturated like `cv::SIFT`, which matters only if you compare
> against OpenCV-produced descriptors.

### Tasks 3 & 4 — SSD / NCC Matching

Brute-force **all-pairs**, one-directional (query → train), no FLANN, no cross-check.

| Matcher | Distance | Early exit | Ratio test |
|---|---|---|---|
| **SSD** | `Σ(q − t)²` over the flattened 128-D rows | aborts a train row once the running sum ≥ second-best | keep iff `best < ratio² · second` (SSD is squared ⇒ `ratio²` ≡ ratio on L2) |
| **NCC** | rows mean-subtracted + unit-normed, `distance = 1 − dot ∈ [0, 2]` | — | keep iff `(1 − best) < ratio² · (1 − second)` |

`flattenDescriptors` handles `CV_32F / CV_64F / CV_8U` and non-continuous Mats.
Default ratio **0.65** (slider 1–100). Four public overloads:
`matchSSD(q,t)`, `matchSSD(q,t,ratio)`, `matchNCC(q,t)`, `matchNCC(q,t,ratio)`.

### MatchingPanel — the two-image view

```
Run Task ─► validate both images
        ─► computeSIFT(img1)  [cached until img1 changes]
        ─► computeSIFT(img2)  [cached until img2 changes]
        ─► matchSSD / matchNCC (ratio overload for both)
        ─► rebuildCanvas(): full-res side-by-side + HSV lines/rings
        ─► results label: keypoint counts, times, match count
```

- Two **independent** ratio sliders (SSD row and NCC row), each shown only while its tab is selected.
- Switching method **clears previous matches** ("press Run Task").
- Canvas line width `max(1.5, W/900)`, ring radius `max(3.5, W/380)`; titles *Image 1 / Image 2* align over each half.
- Emits `statusMessage` → main-window status bar.

---

## 🎛 Parameter Reference

| Tab | Parameter | Widget | Range | Default |
|---|---|---|---|---|
| Harris / SIFT | σ (scale) | DoubleSpin | 0.5 – 10.0, step 0.5 | **1.0** |
| Harris / SIFT | max keypoints | Spin | 0 – 5000, step 50 | **0 = all** |
| SSD | ratio test | embedded slider | 1 – 100 | **65 → 0.65** |
| NCC | ratio test | embedded slider | 1 – 100 | **65 → 0.65** |

*SIFT itself uses the fixed constants table above (σ₀ 1.6, S 3, contrast 0.04, edge 10, …).*

---

## 🔀 Data Flow

```
Load Image ──► cv::imread (BGR + gray) ──► ImageData ──► originalPixmap

Tab 1 Harris:  gray ─► gray8 ─► blur(σ) ─► Sobel ⅛ ─► tensor(win = round σ)
               ─► R = det − 0.04·tr² ─► 1 % threshold ─► 3×3 NMS ─► sort ─► cap
               ─► green circles overlay (kp.size = 6σ)

Tab 2 SIFT:    ImageData ─► float gray ─► upsample2x ─► pyramid per octave
               ─► DoG extrema ─► quadratic refine ─► contrast/edge rejection
               ─► 36-bin orientation (0.8 ratio, multi) ─► 128-D trilinear descriptor

Tab 3/4 Match: img1 + img2 ─► computeSIFT ×2 (cached) ─► matchSSD/NCC (ratio)
               ─► MatchResult ─► side-by-side canvas with colored match lines
```

---

## ⏱ Caching & Timing

| Cache | Invalidated when |
|---|---|
| `cachedFeatures` (main window) | a new image is loaded |
| `MatchingPanel::feat1 / feat2` | that image's `filePath` changes (early-return on same path) |
| `cachedMatchesSSD / NCC` | method switch or new run |

Every stage reports `std::chrono::steady_clock` timings:
Harris → `computationTimeMs`; SIFT → `computationTimeMs` + `descriptionTimeMs`;
matching → `matchingTimeMs`.

---

## 🌳 Project Structure

```
Task 3/
├── CMakeLists.txt            # Qt6::Widgets + OpenCV, C++17, forces Release
├── README.md                 # this document
├── main.cpp
├── include/
│   ├── TaskManager.h         # main window (Q_OBJECT)
│   ├── FeatureLogic.h        # algorithm API (3 namespaces)
│   ├── DataStructures.h      # ImageData / FeatureSet / MatchResult
│   ├── MatchingPanel.h       # two-image view + MatchTabDelegate
│   └── MatchingWindow.h      # ⚠ legacy, not built
├── src/
│   ├── TaskManager.cpp       # 675 lines
│   ├── MatchingPanel.cpp     # 413 lines
│   ├── FeatureDetection.cpp  # 365 lines — Harris
│   ├── FeatureDescription.cpp# 673 lines — SIFT
│   ├── FeatureMatching.cpp   # 235 lines — SSD/NCC
│   └── MatchingWindow.cpp    # ⚠ legacy, not built
└── build/                    # Ninja Release → FeatureExtractionApp.exe
```

---

## 🚀 Build & Run

**Requirements:** CMake ≥ 3.16 · C++17 · Qt 6 Widgets · OpenCV (I/O + containers)

```bash
cd "Task 3"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # Release forced by default
cmake --build build
./build/FeatureExtractionApp.exe
```

**Typical session:**

1. **Load Image** (unlocks the task list).
2. Tab **Harris** → set σ / max keypoints → **Run Task** → green corner overlay + count/time.
3. Tab **SIFT** → **Run Task** → keypoints & descriptors, size range, timing.
4. Tab **SSD** or **NCC** → **Load Second Image** → set the ratio slider → **Run Task** →
   side-by-side canvas with colored matches and a match count.
5. Lower the ratio (e.g. 0.3) for stricter, cleaner matches; raise it for more.

---

## ⚠️ Notable Details & Legacy Code

| Topic | Detail |
|---|---|
| **From-scratch rule** | OpenCV is used only for `cv::imread` and the container types; every blur, gradient, threshold, extrema loop and matcher is hand-written |
| **Detectors present** | Harris only (no Shi-Tomasi/FAST/ORB); descriptors SIFT-128 only (no BRIEF/ORB) |
| **No cross-check** | matching is one-directional; the only filter is the Lowe ratio test |
| **Harris → SIFT contract** | `kp.size = 6σ` is documented as the scale SIFT *should* sample — but `computeSIFT` re-detects its own keypoints rather than reading `cachedFeatures` |
| **`MatchingWindow`** | standalone purple window, **absent from `CMakeLists.txt`** → never compiled (superseded by `MatchingPanel`) |
| **`runSSDTask` / `runNCCTask`** | self-matching handlers defined but never connected — dead code |
| **Stale strings** | some UI text still says "NCC may not be implemented yet" although `matchNCC` is fully implemented |
| **`build/scale_test.cpp`, `build/dbg2.cpp`** | dev scratch tests verifying the `kp.size == 6σ` invariant — not part of the app |
| **Threading** | only SIFT parallelizes (≤ 8 threads); Harris and the matchers are single-threaded |
| **OpenCV 5 guard** | `FeatureMatching.cpp` uses `#if __has_include(<opencv2/features2d.hpp>)` for version tolerance |

---

<div align="center">

**← Back to the [repository overview](../README.md)**

</div>
