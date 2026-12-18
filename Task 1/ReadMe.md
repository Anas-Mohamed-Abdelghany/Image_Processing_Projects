<div align="center">

# 🖼️ Task 1 — CV Assignment · Image Processing Studio

**A modular desktop image-processing studio covering assignment Tasks 0–10**
— noise, spatial filtering, edge detection, histograms, normalization,
thresholding, color transforms, frequency-domain filtering and hybrid images.

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](#)
[![Qt6](https://img.shields.io/badge/Qt-6-41CD52?logo=qt&logoColor=white)](#)
[![OpenCV](https://img.shields.io/badge/OpenCV-5-5C3EE8?logo=opencv&logoColor=white)](#)
[![Target](https://img.shields.io/badge/target-CV__Assignment-2563eb)](#build)

</div>

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Authors](#-authors-team-5)
3. [Features at a Glance](#-features-at-a-glance)
4. [UI Layout & Workflow](#-ui-layout--workflow)
5. [Architecture](#-architecture)
6. [The 11 Services — Algorithms & Logic](#-the-11-services--algorithms--logic)
   - [Task 0 — Image I/O](#task-0--image-io)
   - [Task 1 — Noise Addition](#task-1--noise-addition)
   - [Task 2 — Spatial Low-Pass Filtering](#task-2--spatial-low-pass-filtering)
   - [Task 3 — Edge Detection](#task-3--edge-detection)
   - [Task 4 — Histogram & CDF](#task-4--histogram--cdf)
   - [Task 5 — Histogram Equalization](#task-5--histogram-equalization)
   - [Task 6 — Normalization](#task-6--normalization)
   - [Task 7 — Thresholding](#task-7--thresholding)
   - [Task 8 — Color Transformations](#task-8--color-transformations)
   - [Task 9 — Frequency-Domain Filtering](#task-9--frequency-domain-filtering)
   - [Task 10 — Hybrid Images](#task-10--hybrid-images)
7. [Parameter Reference](#-parameter-reference)
8. [Validation Rules](#-validation-rules)
9. [Screenshots / Figure Gallery](#-screenshots--figure-gallery)
10. [Project Structure](#-project-structure)
11. [Build & Run](#-build--run)
12. [Report & Legacy Docs](#-report--legacy-docs)

---

## 🎯 Overview

The application splits the window into two halves:

| Side | Content |
|---|---|
| **Left — visual display** | *Box 1 (Original)* full-width on top, *Box 2* and *Box 3* side-by-side beneath — or the dedicated dual-image **Hybrid** page |
| **Right — control panel** | File actions → 6 task dropdowns → dynamic parameter rows → result-routing buttons |

Key UX promises:

- **Real-time parameter tuning** — only the parameters relevant to the selected operation are visible.
- **Side-by-side comparison** — route each result to *Box 2* or *Box 3* and compare against the original.
- **Chain vs. reset** — *"Start each operation from the original"* (default ON) makes every run independent; unchecking it chains operations (e.g. noise → filter).
- **Input validation** — every parameter is checked *before* the service runs; errors appear in the status bar for 8 s.
- **Double-click any preview** to open a 100 % zoom dialog.

---

## 👥 Authors (Team 5)

* **Ganna Ahmed Gomaa**
* **Nada Mostafa**
* **Anas Mohamed**
* **Kareem Fareed**

*Systems and Biomedical Engineering Department, Cairo University, Giza, Egypt*

---

## ✨ Features at a Glance

| Group | Dropdown operations | Parameters shown |
|---|---|---|
| **Noise** | Uniform, Gaussian, Salt & Pepper | amplitude · mean/stddev · probability |
| **Filter** | Average, Gaussian, Median | kernel 3×3–9×9 · σ (Gaussian only) |
| **Edges** | Sobel, Roberts, Prewitt, Canny | direction X / Y / X,Y · Canny low & high |
| **Color** | Transfer to Grayscale, Channel Hist, Channel CDF | – |
| **Frequency** | Low Pass, High Pass | cutoff radius |
| **Other** | Histogram, CDF Curve, Equalization, Normalization, Thresholding, **Hybrid Image** | threshold · max value |

Other UI features:

- **Three display boxes** – *Original*, *Box 2* and *Box 3*; **Select Box 2 / Select Box 3** chooses where the next result lands.
- **Chain or reset** – the *"Start each operation from the original"* checkbox switches between independent runs and chaining.
- **File actions** – *Open Image*, *Open Second Image (Hybrid)*, *Save Result* (PNG / JPEG / BMP).
- **Dynamic parameter panel** – irrelevant parameter rows are hidden per operation (exactly one operation can be active at a time; selecting a new one resets the other dropdowns).
- **Hybrid Image mode** – the window flips to a dual-image page with two independent filter settings and a *Create Hybrid Image* button.

---

## 🖥 UI Layout & Workflow

```
┌────────────────────────────────────────────────────────────────────────┐
│  CV Assignment – Image Processing Tasks                    [status bar]│
├──────────────────────────────────────────────┬─────────────────────────┤
│  Box 1 (Original)                           │  File:                  │
│  ┌────────────────────────────────────────┐  │   Open · Open 2nd · Save│
│  │             original image             │  │  Tasks:                │
│  └────────────────────────────────────────┘  │   Noise|Filter|Edges|… │
│  ┌─────────────────────┬──────────────────┐  │  Parameters:           │
│  │ Box 2 (active)      │ Box 3            │  │   (dynamic rows)       │
│  │  result A           │  result B        │  │  Actions:              │
│  └─────────────────────┴──────────────────┘  │   [Select Box 2|3]     │
│   (or page 1: HybridPanel)                   │   [Run Operation]      │
│                                              │   [☐ start from orig]  │
└──────────────────────────────────────────────┴─────────────────────────┘
```

**Result routing:** a `m_routeToOriginal` flag sends loads / *Show Original* / *Reset* output to **Box 1**; normal operation results go to the box selected by **Select Box 2 / Box 3** (the active title gets " (active)").

**Dispatch:** `runCurrentOperation()` switches on the single active `Operation` enum value and calls exactly one controller method; `HybridImage` short-circuits to `HybridPanel::createHybrid()`.

---

## 🏛 Architecture

```
MainWindow / HybridPanel  ──►  ImageProcessorController  ──►  Task0 … Task10 services
        ▲                          │  validates via InputValidator      │ (stateless,
        │  resultReady(QImage)     │  then commit()/publish()           │  static-only)
        │  errorOccurred(QString)  │                                    ▼
        └── ImageDisplayWidget ◄───┴──────── QtCvBridge (cv::Mat ⇄ QImage)
```

| Layer | Files | Responsibility |
|---|---|---|
| **entry** | `src/main.cpp` | `QApplication`, app name "CV Assignment" |
| **backend** | `backend/ImageProcessorController.{h,cpp}` | single bridge UI↔services; owns `m_originalImage`, `m_currentImage`, `m_secondImage`; every method validates → calls service → `commit()` (store + emit) or `publish()` (emit only) |
| **services** | `services/Task0…Task10_*` | 11 stateless classes (`ClassName() = delete`), never mutate their inputs |
| **ui** | `ui/MainWindow`, `ui/HybridPanel`, `ui/ImageDisplayWidget` | window, hybrid workspace, reusable preview box (title strip + aspect-fit image + size strip + 100 % double-click viewer) |
| **utils** | `utils/QtCvBridge` | the **only** `cv::Mat ⇄ QImage` conversion point (depth normalization 8U/16U/float, gray/BGR/BGRA channel mapping, `.copy()` to avoid dangling data) |
| **validation** | `validation/InputValidator` | human-readable errors written to `QString* errorOut`, surfaced in the status bar |

**Design rules:**

- OpenCV is used for I/O, `randu`/`randn`, `cvtColor`, `threshold`, `LUT`, `dft/idft`, `resize` and **Canny** (the only allowed high-level edge function).
- Sobel / Roberts / Prewitt, all convolutions, salt & pepper, histogram counting, equalization LUT, normalization, grayscale conversion and the hybrid combine logic are **hand-written** (a graded constraint).
- Mixed-depth robustness: 8/16-bit and float inputs are normalized inside each service; alpha is preserved through frequency filtering but dropped by hybrid synthesis.

---

## 🧮 The 11 Services — Algorithms & Logic

### Task 0 — Image I/O

| Function | Logic |
|---|---|
| `read(path)` | ① `cv::imread(IMREAD_UNCHANGED)`; ② **UTF-8 fallback** for non-ASCII Windows paths: `std::ifstream(u8path)` → bytes → `cv::imdecode` |
| `write(path, img)` | ① `cv::imwrite`; ② fallback: lowercased extension → `cv::imencode` → `ofstream(u8path)` |

### Task 1 — Noise Addition

| Noise | Formula / logic | Guard rails |
|---|---|---|
| **Uniform** | promote to `CV_16S`, `randu(noise, −A, A+1)`, add, saturate back | amplitude **1–255** |
| **Gaussian** | promote to `CV_32F`, `randn(noise, μ, σ)`, add, round + saturate | μ **−255…255**, σ **0…255** |
| **Salt & Pepper** | hand-written `mt19937`: `r < p/2` → 0 (pepper), `p/2 ≤ r < p` → 255 (salt), all channels | p **0…1** |

### Task 2 — Spatial Low-Pass Filtering

All three are **hand-written per-channel 2D correlation with replicated borders** (`std::clamp`), output via `saturate_cast<uchar>`; kernel forced odd (median ≥ 3).

| Filter | Kernel |
|---|---|
| **Average** | all `1/k²` |
| **Gaussian** | `exp(−(i²+j²)/2σ²)` over `r = k/2`, **normalized to sum 1**; if σ ≤ 0, OpenCV default `σ = 0.3·((k−1)/2 − 1) + 0.8` |
| **Median** | `std::nth_element` over the k×k window — robust to salt & pepper |

UI offers 3×3 / 5×5 / 7×7 / 9×9; validator allows odd **3…21**, σ **0.1…100** (default 1.0).

### Task 3 — Edge Detection

Manual grayscale first: `gray = 0.114·B + 0.587·G + 0.299·R + 0.5`.
`convolveAbs()` performs a **true 2D convolution** (mask flipped, anchor = center for 3×3, (1,1) for 2×2), replicated borders, `dst = min(|sum|, 255)`.

| Operator | Mask Gx | Mask Gy | Notes |
|---|---|---|---|
| **Sobel** 3×3 | `[-1 0 1; -2 0 2; -1 0 1]` | `[-1 -2 -1; 0 0 0; 1 2 1]` | |
| **Roberts** 2×2 | `[1 0; 0 -1]` | `[0 1; -1 0]` | |
| **Prewitt** 3×3 | `[-1 0 1; -1 0 1; -1 0 1]` | `[-1 -1 -1; 0 0 0; 1 1 1]` | |
| **Canny** | OpenCV `cv::Canny(gray, lo, hi)` — the only allowed high-level call | | lo/hi **0…255**, `lo ≤ hi`, defaults **50 / 150** |

**Direction handling:** `X` or `Y` returns that gradient; `X,Y` runs both and combines
`mag = √(Gx² + Gy²) / √2` into one 8-bit magnitude image.

### Task 4 — Histogram & CDF

Hand-counted `std::array<int,256>` (deliberately not `cv::calcHist`), input reduced by `toGray8` (16-bit ÷256, float min–max stretched).

| Plot | Rendering |
|---|---|
| **Histogram** | 560×400 dark canvas, 256 bars with blue→cyan gradient `B=255−215t, G=120+100t, R=60+40t` (`t = bin/255`), 5 grid lines with count labels, axis captions |
| **CDF** | `cdf(i) = Σ_{k≤i} hist(k) / (rows·cols)`, green 2-px polyline ending in a dot at exactly 100 %, y labels 20/40/60/80 % |

### Task 5 — Histogram Equalization

- **Gray:** equalize the single channel.
- **Color:** convert **BGR → YCrCb**, equalize **only Y** (luminance), convert back — avoids hue shift from per-channel equalization.
- **LUT:** `LUT[i] = round((cdf(i) − cdfMin) · 255 / (N − cdfMin))` with `cdfMin` = cumulative count of the first non-zero bin; uniform images pass through unchanged.

### Task 6 — Normalization

Fully hand-written min–max stretch, accepts only `CV_8UC1` / `CV_8UC3`:

```
out = (v − min) · 255 / (max − min)        // constant image → all 0
```

### Task 7 — Thresholding

Color → gray (16-bit pre-normalized to 8-bit), then
`cv::threshold(gray, out, T, maxValue, THRESH_BINARY)` → `pixel > T ? maxValue : 0`.
Defaults **T = 127**, **maxValue = 255** (both 0…255).

### Task 8 — Color Transformations

| Operation | Logic |
|---|---|
| **Transfer to Grayscale** | hand-written luminosity `gray = 0.299·R + 0.587·G + 0.114·B` |
| **Channel Histograms** | manual `hist[3][256]`, 768×400 white canvas, three 256-wide panels *Red / Green / Blue*, each bar drawn in its own channel color, black baseline |
| **Channel CDFs** | per-channel prefix sums → 600×400 plot (512×280 area), blue/green/red 2-px curves labeled B/G/R |

### Task 9 — Frequency-Domain Filtering

Gaussian transfer functions via `cv::dft / cv::idft` (custom FFT is *not* required):

```
H_low(u,v)  = exp(−D(u,v)² / 2D₀²)          H_high = 1 − H_low
σ_spatial   = referenceSize / (2π·D₀)        (Gaussian equivalent in pixels)
```

| Design decision | Why |
|---|---|
| **Distance normalized by `max(rows, cols)`** | the same D₀ blurs identically on any image size and stays isotropic on non-square images — no `fftshift` needed (mask built in `cv::dft` order) |
| **`BORDER_REFLECT_101` margin = `min(⌈3σ⌉, …)`** before `getOptimalDFTSize` | avoids circular-FFT wrap and zero-pad halos |
| **High-pass display gain** | raw signed detail → `absdiff` → gain = fullScale / **99.5th percentile** (outliers don't darken the image; never amplifies below 1 grey level) |
| **Alpha channel** | filtered through untouched for low-pass; high-pass would zero it, so it's passed through |
| **Float variants** (`lowPassFloat` / `highPassFloat`) | raw signed output consumed by Task 10 |

Cutoff validated **1…10000**; UI default **30**, hybrid sliders **1…200** (default 12).

### Task 10 — Hybrid Images

> *"Viewed up close it looks like the second image, from far away like the first."*

`createHybridFromFilters(image1, highPass1, cutoff1, image2, highPass2, cutoff2)`:

1. **Normalize inputs** — to 8-bit (16-bit ÷257, others min–max), to gray/3-channel (4-ch → BGR, mismatch → gray promoted to BGR).
2. **`coverToSize`** — scale = `max(targetW/srcW, targetH/srcH)` (aspect kept, no distortion), `INTER_AREA` when shrinking else `INTER_CUBIC`, then **center crop**.
3. **Filter** each image with Task 9's raw float filters.
4. **Combine:** `sum = f1 + f2`, then
   - low + low → **scale 0.5** (average, preserves brightness)
   - high + high → **offset 128** (details on mid-grey)
   - low + high → scale 1, offset 0 (**the classic hybrid**)

The Hybrid page shows both inputs, both filter settings (type combo + cutoff slider 1…200), both filtered previews, then the final result; if both filters are the same type it tips the user to use Low Pass + High Pass.

---

## 🎛 Parameter Reference

| Key | Widget | Range | Default | Shown for |
|---|---|---|---|---|
| `amplitude` | Spin | 1–255 | **50** | Uniform noise |
| `mean` | DoubleSpin | −255…255 | **0.00** | Gaussian noise |
| `stddev` | DoubleSpin | 0…255 | **25.00** | Gaussian noise |
| `probability` | DoubleSpin | 0…1 (3 decimals) | **0.05** | Salt & Pepper |
| `kernel` | Combo | 3×3 / 5×5 / 7×7 / 9×9 | **3×3** | Average, Gaussian, Median |
| `sigma` | DoubleSpin | 0.1…100.0 | **1.0** | Gaussian filter |
| `direction` | Combo | X / Y / X,Y | **X** | Sobel, Roberts, Prewitt |
| `cannyLow` | Spin | 0–255 | **50** | Canny |
| `cannyHigh` | Spin | 0–255 | **150** | Canny |
| `threshold` | Spin | 0–255 | **127** | Thresholding |
| `maxValue` | Spin | 0–255 | **255** | Thresholding |
| `cutoff` | Spin | 1–10000 | **30** | Frequency Low/High Pass |

*No-parameter operations:* Histogram, CDF Curve, Equalization, Normalization, Grayscale, Channel Hist, Channel CDF, Hybrid.

---

## 🛡 Validation Rules

All checks run **before** the service, via `InputValidator` (message shown in the status bar):

| Check | Rule | Message pattern |
|---|---|---|
| `isValidImage` | not empty, data ≠ null | *"<name> is empty – please load an image first."* |
| `isValidKernelSize` | odd and 3 ≤ k ≤ 21 | *"Kernel size must be an odd number between 3 and 21 (got %1)."* |
| `isInRange(v, lo, hi)` | inclusive range | *"<name> must be between <lo> and <hi> (got <v>)."* |
| `isLowerOrEqual` | Canny `low ≤ high` | *"<first> must not be larger than <second>."* |
| second image | hybrid ops need image 2 | appends *"Use 'Open Second Image' first."* |
| empty result | service returned `{}` | *"<task> returned no image…"* |

---

## 📸 Screenshots / Figure Gallery

> From the course report — full-size PNGs live in [`assets/`](assets/).

| # | Operation | Figure |
|---|---|---|
| 1 | Uniform Noise (amplitude 74) | ![Fig. 1](assets/fig1_uniform_noise.png) |
| 2 | Gaussian Noise (μ 0.00, σ 45.00) | ![Fig. 2](assets/fig2_gaussian_noise.png) |
| 3 | Salt & Pepper (p = 0.200) | ![Fig. 3](assets/fig3_salt_and_pepper.png) |
| 4 | Average Filter 3×3 | ![Fig. 4](assets/fig4_average_filter.png) |
| 5 | Gaussian Filter 3×3, σ 1.0 | ![Fig. 5](assets/fig5_gaussian_filter.png) |
| 6 | Prewitt – X direction | ![Fig. 6](assets/fig6_prewitt_x.png) |
| 7 | Prewitt – X,Y combined | ![Fig. 7](assets/fig7_prewitt_xy.png) |
| 8 | Canny (50 / 150) | ![Fig. 8](assets/fig8_canny_default.png) |
| 9 | Canny tuned (96 / 150) | ![Fig. 9](assets/fig9_canny_tuned.png) |
| 10 | Histogram plot | ![Fig. 10](assets/fig10_histogram_plot.png) |
| 11 | Histogram equalization | ![Fig. 11](assets/fig11_histogram_equalization.png) |
| 12 | Transfer to grayscale | ![Fig. 12](assets/fig12_grayscale.png) |
| 13 | Normalization | ![Fig. 13](assets/fig13_normalization.png) |
| 14 | Hybrid image layout (LP 12 / HP 47) | ![Fig. 14](assets/fig14_hybrid_image.png) |

---

## 🌳 Project Structure

```
Task 1/
├── CMakeLists.txt              # Qt6::Widgets + OpenCV, AUTOMOC/UIC/RCC, WIN32 exe
├── README.md                   # this document
├── README1.md, ReadMe.md       # legacy drafts kept for reference
├── report.pdf                  # IEEE-style course report
├── assets/fig1…fig14.png       # report screenshots
├── include/
│   ├── backend/ImageProcessorController.h
│   ├── services/TaskTypes.h + Task0…Task10 headers
│   ├── ui/MainWindow.h  HybridPanel.h  ImageDisplayWidget.h
│   ├── utils/QtCvBridge.h
│   └── validation/InputValidator.h
├── src/                        # mirrors include/ (19 .cpp) + main.cpp
└── build/                      # Ninja build → CV_Assignment.exe
```

---

## 🚀 Build & Run

**Requirements:** CMake ≥ 3.16 · C++17 compiler · Qt 6 Widgets · OpenCV 4/5

```bash
cd "Task 1"
cmake -S . -B build -G Ninja          # or any generator matching your cache
cmake --build build
./build/CV_Assignment.exe
```

The `WIN32` flag means **no console window** on Windows — qDebug output still shows in Qt Creator.

**Typical session:**

1. **Open Image** → lands in *Box 1*.
2. Pick a dropdown (e.g. *Edges → Sobel*) → set *Direction* → **Run Operation** → result appears in *Box 2*.
3. Route the next result to **Box 3** to compare two variants side-by-side.
4. Uncheck *Start each operation from the original* to chain operations (noise → filter → edges).
5. *Other → Hybrid Image* → open two images, set LP/HP cutoffs, **Create Hybrid Image**.
6. **Save Result** exports the current chain image as PNG/JPEG/BMP.

---

## 📄 Report & Legacy Docs

| Document | Content |
|---|---|
| [`report.pdf`](report.pdf) | IEEE-style report documenting every feature (Team 5) |
| [`README1.md`](README1.md) | earlier build/usage-oriented draft |
| *this file* | supersedes the original `ReadMe.md` feature/figure draft — its authors, feature list and 14-figure gallery are merged above |

---

<div align="center">

**← Back to the [repository overview](../README.md)**

</div>
