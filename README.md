<div align="center">

# 🖼️ Image Processing Projects

**A collection of five independent C++17 / Qt6 desktop applications**
covering the classic image processing, computer vision and face recognition pipelines.

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](#)
[![Qt6](https://img.shields.io/badge/Qt-6-41CD52?logo=qt&logoColor=white)](#)
[![OpenCV](https://img.shields.io/badge/OpenCV-5-5C3EE8?logo=opencv&logoColor=white)](#)
[![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake&logoColor=white)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Project Comparison](#-project-comparison)
3. [Repository Layout](#-repository-layout)
4. [Requirements](#-requirements)
5. [Building the Projects](#-building-the-projects)
   - [Quick build (all tasks)](#quick-build-all-tasks)
   - [Build per task](#build-per-task)
   - [Generator notes](#generator-notes)
6. [The Five Projects at a Glance](#-the-five-projects-at-a-glance)
   - [Task 1 — CV Assignment (Image Processing Studio)](#-task-1--cv-assignment--image-processing-studio)
   - [Task 2 — Computer Vision Studio (Shapes & Contours)](#-task-2--computer-vision-studio--shapes--contours)
   - [Task 3 — CV Feature Analysis Suite](#-task-3--cv-feature-analysis-suite)
   - [Task 4 — Thresholding & Segmentation Suite](#-task-4--thresholding--segmentation-suite)
   - [Task 5 — Face Recognition Pipeline](#-task-5--face-recognition-pipeline)
7. [Datasets](#-datasets)
8. [Architecture Patterns Used Across the Repo](#-architecture-patterns-used-across-the-repo)
9. [License](#-license)

---

## 🎯 Overview

This repository contains five **self-contained** CMake projects — one per course task.
Each project is a fully interactive Qt Widgets application that implements a family of
classical algorithms **from scratch** (with OpenCV used only where the assignment allows it
for I/O or specific calls).

| # | Task | Domain | Headline idea |
|---|------|--------|---------------|
| 1 | **Image Processing Studio** | Point & spatial processing | Noise → filters → edges → histograms → frequency domain → hybrid images |
| 2 | **Shapes & Contours** | Feature extraction | Canny → Hough lines/circles → Hough ellipse → greedy active contour |
| 3 | **Feature Analysis Suite** | Local features | Harris corners → SIFT descriptors → SSD / NCC matching with ratio test |
| 4 | **Segmentation Suite** | Image segmentation | Otsu / optimal / spectral / local thresholding + K-Means / agglomerative / region growing / mean shift |
| 5 | **Face Recognition Pipeline** | Biometrics | Dataset → Haar-cascade detection → PCA/Eigenfaces → ROC evaluation |

---

## 📊 Project Comparison

| Property | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
|---|---|---|---|---|---|
| **CMake project / target** | `CV_Assignment` | `ComputerVisionApp` | `FeatureExtractionApp` | `SegmentationSuite` | `FaceRecognition` |
| **Window title** | CV Assignment – Image Processing Tasks | Computer Vision Studio – Shape & Contour Detection | CV Feature Analysis Suite | Thresholding & Segmentation Suite | Face Recognition Pipeline |
| **Qt** | 6 (Widgets) | 6 or 5 (Widgets) | 6 (Widgets) | 6 (Widgets) | 6 (Widgets) |
| **OpenCV** | ✅ required | ❌ none (Qt only) | ✅ required (I/O + containers only) | ✅ required | ❌ none (Qt only) |
| **C++ standard** | C++17 | C++17 | C++17 (Release default) | C++17 (`-O3`) | C++17 |
| **Default window size** | 840 × 470 | 1200 × 780 | 1100 × 660 | 1200 × 760 | 1280 × 820 |
| **UI style** | Light, group boxes | Dark Fusion | Dark sidebar | Dark sidebar | Light "card" design |
| **Algorithms** | 11 services (Task 0–10) | 4 pipelines | 4 tasks (Harris/SIFT/SSD/NCC) | 8 methods (A1–A4, B1–B4) | 4 pipeline stages |
| **Threading** | Synchronous (GUI thread) | Synchronous + fake progress bar | SIFT uses ≤ 8 threads | Mean shift row-parallel | Detector band threads (≤ 6) |
| **Extra assets** | `report.pdf`, 14 figures | — | scratch tests in `build/` | — | bundled Haar cascade XML (930 KB) |
| **README** | [`Task 1/README.md`](Task%201/README.md) | [`Task 2/README.md`](Task%202/README.md) | [`Task 3/README.md`](Task%203/README.md) | [`Task 4/README.md`](Task%204/README.md) | [`Task 5/README.md`](Task%205/README.md) |

---

## 📂 Repository Layout

```
Image_Processing_Projects/
├── README.md                  ← this file (guide for the whole collection)
├── LICENSE                    ← MIT license
├── .gitignore
├── gt_db/                     ← bundled face database (15 subjects, ~750 images)
│   ├── s01/ 01.jpg … 50.jpg
│   ├── s02/ …
│   └── s15/ …
│
├── Task 1/  ── CV_Assignment ............ Image Processing Studio
│   ├── CMakeLists.txt
│   ├── README.md  README1.md (legacy draft)
│   ├── report.pdf                        IEEE-style course report
│   ├── assets/fig1…fig14.png             report screenshots
│   ├── include/{backend,services,ui,utils,validation}/
│   └── src/…                             (mirrors include/)
│
├── Task 2/  ── ComputerVisionApp ........ Shapes & Contour detection
│   ├── CMakeLists.txt  README.md
│   ├── include/   Types.h, MainWindow.h, ImageUtils.h,
│   │              CannyEdgeDetector.h, HoughTransform.h,
│   │              EllipseDetector.h, ActiveContour.h
│   └── src/       (mirrors include/ + main.cpp)
│
├── Task 3/  ── FeatureExtractionApp ..... Harris / SIFT / SSD / NCC
│   ├── CMakeLists.txt  README.md
│   ├── include/   TaskManager.h, FeatureLogic.h, DataStructures.h,
│   │              MatchingPanel.h, MatchingWindow.h (legacy, not built)
│   └── src/       TaskManager, FeatureDetection, FeatureDescription,
│                  FeatureMatching, MatchingPanel, MatchingWindow
│
├── Task 4/  ── SegmentationSuite ........ Thresholding & clustering
│   ├── CMakeLists.txt  README.md
│   ├── include/   TaskManager.h, SegmentationLogic.h, DataStructures.h
│   └── src/       GlobalThresholding, AdaptiveSpectralThresholding,
│                  ClusteringSegmentation, SpatialSegmentation, TaskManager
│
└── Task 5/  ── FaceRecognition .......... Detection + PCA + ROC
    ├── CMakeLists.txt  README.md
    ├── assets/haarcascade_frontalface_default.xml
    ├── include/   DataStructures.h, ImageOps.h,
    │              FaceRecognitionLogic.h, TaskManager.h
    └── src/       ImageOps, DatasetLoader, FaceDetection,
                   EigenfaceRecognition, PerformanceEvaluation, TaskManager
```

> Every task keeps `include/` for public headers and `src/` for implementations
> (Task 5 additionally has `main.cpp` at its root). Each task has its **own**
> `build/` directory — nothing is shared between projects except this repository.

---

## 🧰 Requirements

| Dependency | Version | Used by | Notes |
|---|---|---|---|
| **CMake** | ≥ 3.16 (Task 5: ≥ 3.20) | all | generator of choice (Ninja / MinGW Makefiles / VS) |
| **C++ compiler** | C++17 (GCC 13+ / MSVC 2019+) | all | the checked-in builds use **MSYS2 UCRT64 GCC** |
| **Qt** | 6.x Widgets (Task 2 also accepts Qt 5) | all | `find_package(Qt6 … Widgets)` |
| **OpenCV** | 4.x / 5.x | Tasks 1, 3, 4 | `find_package(OpenCV REQUIRED)` |
| **Ninja** (or MinGW make) | any | all | only needed for the matching generator |

The projects were developed and built on **Windows** with the **MSYS2 UCRT64** toolchain
(`P:/Setup/MSYS2/ucrt64`), Qt 6 and OpenCV 5 — but being plain CMake projects they also
build on Linux/macOS with the same commands.

---

## 🏗️ Building the Projects

### Quick build (all tasks)

```powershell
# from the repository root
$tasks = "Task 1","Task 2","Task 3","Task 4","Task 5"
foreach ($t in $tasks) {
    cmake -S "`"$t`"" -B "`"$t/build`"" -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build "`"$t/build`""
}
```

### Build per task

```bash
# Task 1 — Image Processing Studio
cd "Task 1" && cmake -S . -B build -G Ninja && cmake --build build
./build/CV_Assignment.exe

# Task 2 — Shapes & Contours
cd "Task 2" && cmake -S . -B build -G Ninja && cmake --build build
./build/ComputerVisionApp.exe

# Task 3 — Feature Analysis Suite  (forces Release by default)
cd "Task 3" && cmake -S . -B build -G Ninja && cmake --build build
./build/FeatureExtractionApp.exe

# Task 4 — Segmentation Suite  (checked-in cache uses MinGW Makefiles)
cd "Task 4" && cmake -S . -B build && cmake --build build
./build/SegmentationSuite.exe

# Task 5 — Face Recognition Pipeline
cd "Task 5" && cmake -S . -B build -G Ninja && cmake --build build
./build/FaceRecognition.exe
```

### Generator notes

| Task | Generator in the shipped `build/` cache | Consequence |
|---|---|---|
| 1, 2, 3, 5 | **Ninja** | `cmake -B build -G Ninja` reuses the cache directly |
| 4 | **MinGW Makefiles** | either run plain `cmake -S . -B build` (reuses its cache) **or** delete `Task 4/build` first when switching to Ninja — CMake refuses to mix generators |

> **Tip:** a fresh configure needs Qt6 and OpenCV discoverable by CMake
> (`CMAKE_PREFIX_PATH` / `OpenCV_DIR` / MSYS2's `ucrt64` on `PATH`).

---

## 🗂️ The Five Projects at a Glance

### 🔵 Task 1 — CV Assignment · Image Processing Studio

A modular processing studio with **three side-by-side display boxes** and a dynamic
parameter panel. Eleven stateless services implement the full assignment range:
uniform/Gaussian/salt-&-pepper noise, average/Gaussian/median filters,
hand-written **Sobel / Roberts / Prewitt** convolution (OpenCV allowed only for Canny),
histograms & CDF plots, equalization, min–max normalization, global thresholding,
grayscale & per-channel color plots, Gaussian **frequency-domain** low/high-pass
(`cv::dft` with reflect-padded planning), and a dual-image **hybrid image** workspace.

📖 **Full details → [`Task 1/README.md`](Task%201/README.md)**

### 🟢 Task 2 — Computer Vision Studio · Shapes & Contours

**Zero dependencies besides Qt** — every algorithm is hand-written on a
`std::vector<std::vector<double>>` gray matrix: a 4-stage **Canny** pipeline
(Gaussian blur → Sobel → directional NMS → hysteresis BFS), **ρ–θ Hough lines**,
**gradient-normal Hough circles** with Zhang–Suen thinning and 72-bin support
verification, a **4-parameter Hough ellipse detector** (Ramanujan perimeter,
chamfer-distance refinement) and a **greedy active contour** with auto-initialized
circle, Freeman chain-code / perimeter / area readout.

📖 **Full details → [`Task 2/README.md`](Task%202/README.md)**

### 🟡 Task 3 — CV Feature Analysis Suite

Four sidebar tasks, algorithms written **from scratch** (OpenCV used only for
`cv::imread` and the `cv::Mat` / `cv::KeyPoint` / `cv::DMatch` containers):
**Harris corner detection** (adaptive window, k = 0.04, 1 % threshold, 3×3 NMS),
a complete **SIFT** implementation (2× upsample, DoG scale space, 26-neighbour
extrema, 3-D quadratic refinement, 36-bin orientation, 128-D trilinear descriptors,
multi-threaded), and brute-force **SSD / NCC matching** with an optional
Lowe ratio test visualized as a side-by-side canvas with HSV-colored match lines.

📖 **Full details → [`Task 3/README.md`](Task%203/README.md)**

### 🟣 Task 4 — Thresholding & Segmentation Suite

Eight methods in two groups. **Part A (grayscale thresholding):** iterative
optimal thresholding, exhaustive **Otsu**, multi-mode **spectral thresholding**
(1-D k-means over the histogram), and integral-image **local thresholding**.
**Part B (unsupervised, gray or color):** from-scratch **K-Means++** (3 restarts,
fixed seed), **Ward agglomerative** clustering over quantized color bins,
grid-seeded **region growing** with incremental means and gap filling, and a
5-D **mean shift** (flat kernel, union-find merging, row-parallel).

📖 **Full details → [`Task 4/README.md`](Task%204/README.md)**

### 🔴 Task 5 — Face Recognition Pipeline

A four-stage biometrics pipeline with **no OpenCV at all**: dataset loading
(ORL/Yale/flat layouts, deterministic split, impostor subjects), **Haar-cascade
face detection** (custom `QXmlStreamReader` cascade parser, integral images,
multi-scale band-parallel scanning, rectangle grouping, padded re-scan fallback),
**PCA / Eigenfaces** (Gram-matrix trick + own cyclic **Jacobi** eigensolver,
Euclidean/Cosine/Mahalanobis metrics), and **performance evaluation**
(threshold sweep → ROC/AUC/EER/F1, confusion counts, QPainter ROC plot).

📖 **Full details → [`Task 5/README.md`](Task%205/README.md)**

---

## 📦 Datasets

| Dataset | Location | Format | Used by |
|---|---|---|---|
| **gt_db** (bundled) | `gt_db/s01 … s15/` | 15 subject folders, ~750 `.jpg` images (~50 per subject) | Task 5 (any subject-folder dataset) |
| AT&T / ORL | external | `s1/1.pgm … s40/10.pgm` (92×112) | Task 5 |
| Yale | external | `subject01/…` (192×168) | Task 5 |
| Any flat folder | external | `<label>_<index>.png` or `12_face.jpg` | Task 5 |
| Single images | external | `png/jpg/bmp/tif…` | Tasks 1–4 (via *Open Image*) |

Task 5 auto-detects the three folder layouts (per-subject subfolders → nested
wrapper folder → flat label-prefixed files) and sorts subjects **naturally**
(`s2` before `s10`).

---

## 🧱 Architecture Patterns Used Across the Repo

| Pattern | Where | Idea |
|---|---|---|
| **Stateless service layer** | Task 1 (`Task0…Task10` classes with `= delete` constructors) | pure static functions — easy to test, never mutate inputs |
| **Namespace algorithms** | Tasks 2, 3, 4 (`CannyEdgeDetector::`, `GlobalThresholding::`) | classes-as-namespaces of `static` methods, no state |
| **Four-stage pipeline** | Task 5 (`DatasetLoader → FaceDetector → EigenfaceRecognizer → PerformanceEvaluator`) | each stage is a class with a narrow API, chained by `TaskManager` |
| **Controller / view split** | Task 1 (`ImageProcessorController` signals `resultReady`/`errorOccurred`) | UI never touches OpenCV directly |
| **Uniform result struct** | Tasks 3–5 (`FeatureSet`, `SegmentationResult`, `DetectionResult`) | every algorithm returns `{image, timeMs, info, isEmpty}` |
| **Central dispatcher** | Tasks 3–5 (`TaskManager::runSelectedTask`) | list/tab selection → `switch(row)` → one algorithm call |
| **Input validation before compute** | Task 1 (`InputValidator` with human-readable `errorOut`) | errors surface in the status bar, never as crashes |

---

## 📜 License

Released under the [MIT License](LICENSE).

Task 1 was developed for academic purposes by **Team 5** —
*Systems & Biomedical Engineering Department, Cairo University* —
and ships an IEEE-style report (`Task 1/report.pdf`).
