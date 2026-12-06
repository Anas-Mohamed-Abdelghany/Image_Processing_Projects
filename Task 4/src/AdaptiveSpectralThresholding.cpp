#include "SegmentationLogic.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>

// =========================================================
// PERSON 2: Spectral (> 2 modes) & Local Thresholding
// 1. Spectral Thresholding (multi-level thresholding for > 2 modes)
// 2. Local Thresholding (window-based adaptive thresholding)
// =========================================================

namespace {

    std::array<double, 256> intensityHistogram(const cv::Mat &gray)
    {
        std::array<double, 256> hist{};
        hist.fill(0.0);
        for (int y = 0; y < gray.rows; ++y) {
            const uchar *row = gray.ptr<uchar>(y);
            for (int x = 0; x < gray.cols; ++x) hist[row[x]] += 1.0;
        }
        return hist;
    }

    // 1-D k-means over the intensity histogram: finds `modes` spectral peaks.
    // Returns the ascending list of class labels per intensity level.
    std::vector<int> spectralPartition(const std::array<double, 256> &hist, int modes,
                                       std::vector<double> &centersOut)
    {
        modes = std::max(2, std::min(modes, 256));

        centersOut.assign(modes, 0.0);
        for (int c = 0; c < modes; ++c) {
            centersOut[c] = (c + 0.5) * 255.0 / modes;
        }

        std::vector<int> labels(256, 0);
        for (int iteration = 0; iteration < 100; ++iteration) {
            // Assignment step
            for (int level = 0; level < 256; ++level) {
                int best = 0;
                double bestDist = std::numeric_limits<double>::max();
                for (int c = 0; c < modes; ++c) {
                    const double d = std::fabs(level - centersOut[c]);
                    if (d < bestDist) { bestDist = d; best = c; }
                }
                labels[level] = best;
            }

            // Update step (histogram weighted means)
            std::vector<double> sums(modes, 0.0), weights(modes, 0.0);
            for (int level = 0; level < 256; ++level) {
                const int c = labels[level];
                sums[c] += level * hist[level];
                weights[c] += hist[level];
            }

            double maxShift = 0.0;
            std::vector<double> next(modes);
            for (int c = 0; c < modes; ++c) {
                next[c] = (weights[c] > 0.0) ? sums[c] / weights[c] : centersOut[c];
                maxShift = std::max(maxShift, std::fabs(next[c] - centersOut[c]));
            }
            centersOut = next;
            if (maxShift < 0.5) break;
        }

        // Final assignment with the settled centers
        for (int level = 0; level < 256; ++level) {
            int best = 0;
            double bestDist = std::numeric_limits<double>::max();
            for (int c = 0; c < modes; ++c) {
                const double d = std::fabs(level - centersOut[c]);
                if (d < bestDist) { bestDist = d; best = c; }
            }
            labels[level] = best;
        }
        return labels;
    }

} // namespace

namespace AdaptiveSpectralThresholding {

    SegmentationResult spectralThresholding(const cv::Mat &grayscaleImage,
                                            const SegmentationSettings &settings)
    {
        SegmentationResult res;
        if (grayscaleImage.empty()) return res;

        const auto t0 = std::chrono::steady_clock::now();

        cv::Mat gray;
        if (grayscaleImage.type() != CV_8UC1) {
            grayscaleImage.convertTo(gray, CV_8UC1);
        } else {
            gray = grayscaleImage;
        }

        const int modes = std::max(3, std::min(settings.spectralModes, 8));
        const std::array<double, 256> hist = intensityHistogram(gray);

        std::vector<double> centers;
        const std::vector<int> labels = spectralPartition(hist, modes, centers);

        // Build a LUT that maps every intensity to an evenly spaced grey level,
        // so the modes show up as clearly separated bands.
        std::array<uchar, 256> lut{};
        for (int level = 0; level < 256; ++level) {
            const int c = labels[level];
            lut[level] = static_cast<uchar>(std::lround(255.0 * c / (modes - 1)));
        }

        cv::Mat out(gray.size(), CV_8UC1);
        for (int y = 0; y < gray.rows; ++y) {
            const uchar *src = gray.ptr<uchar>(y);
            uchar *dst = out.ptr<uchar>(y);
            for (int x = 0; x < gray.cols; ++x) dst[x] = lut[src[x]];
        }

        // Thresholds = midpoints between neighbouring spectral centers, and the
        // population share of each mode.
        std::string info = "Modes = " + std::to_string(modes) + "  |  thresholds:";
        char buffer[32];
        for (int c = 0; c + 1 < static_cast<int>(centers.size()); ++c) {
            std::snprintf(buffer, sizeof(buffer), " %.0f", 0.5 * (centers[c] + centers[c + 1]));
            info += buffer;
        }

        int perMode[8] = {0};
        for (int level = 0; level < 256; ++level) {
            perMode[labels[level]] += static_cast<int>(hist[level]);
        }
        info += "  |  mode %:";
        for (int c = 0; c < modes; ++c) {
            std::snprintf(buffer, sizeof(buffer), " %.1f",
                          100.0 * perMode[c] / static_cast<double>(gray.total()));
            info += buffer;
        }

        res.outputImage = out;
        res.isEmpty = false;
        res.infoText = info;

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

    SegmentationResult localThresholding(const cv::Mat &grayscaleImage,
                                         const SegmentationSettings &settings)
    {
        SegmentationResult res;
        if (grayscaleImage.empty()) return res;

        const auto t0 = std::chrono::steady_clock::now();

        cv::Mat gray;
        if (grayscaleImage.type() != CV_8UC1) {
            grayscaleImage.convertTo(gray, CV_8UC1);
        } else {
            gray = grayscaleImage;
        }

        const int rows = gray.rows;
        const int cols = gray.cols;

        // Window must be odd and not larger than the image.
        int blockSize = std::max(3, settings.localBlockSize);
        if (blockSize % 2 == 0) ++blockSize;
        const int maxBlock = (std::min(rows, cols) % 2 == 0)
                                 ? std::min(rows, cols) - 1
                                 : std::min(rows, cols);
        blockSize = std::min(blockSize, std::max(3, maxBlock));
        const int half = blockSize / 2;

        // ---- 1. Integral image (summed-area table), built by hand ----
        // integral[(y+1)*(cols+1) + (x+1)] = sum of all pixels in [0..y] x [0..x]
        // The extra zero row/column lets every window sum use the same formula.
        const int stride = cols + 1;
        std::vector<long long> integral(static_cast<size_t>(rows + 1) * stride, 0);
        for (int y = 0; y < rows; ++y) {
            const uchar *row = gray.ptr<uchar>(y);
            long long rowSum = 0;
            for (int x = 0; x < cols; ++x) {
                rowSum += row[x];
                integral[static_cast<size_t>(y + 1) * stride + (x + 1)] =
                    integral[static_cast<size_t>(y) * stride + (x + 1)] + rowSum;
            }
        }

        // ---- 2. Per-pixel threshold = local mean - C, in O(1) per pixel ----
        cv::Mat mask(rows, cols, CV_8UC1);
        long long foreground = 0;
        for (int y = 0; y < rows; ++y) {
            const uchar *src = gray.ptr<uchar>(y);
            uchar *dst = mask.ptr<uchar>(y);

            // Window is clipped at the image borders.
            const int y1 = std::max(y - half, 0);
            const int y2 = std::min(y + half, rows - 1);

            for (int x = 0; x < cols; ++x) {
                const int x1 = std::max(x - half, 0);
                const int x2 = std::min(x + half, cols - 1);

                const long long sum =
                    integral[static_cast<size_t>(y2 + 1) * stride + (x2 + 1)]
                  - integral[static_cast<size_t>(y1) * stride + (x2 + 1)]
                  - integral[static_cast<size_t>(y2 + 1) * stride + x1]
                  + integral[static_cast<size_t>(y1) * stride + x1];
                const int count = (y2 - y1 + 1) * (x2 - x1 + 1);
                const double localMean = static_cast<double>(sum) / count;

                // Pixel is foreground if it is brighter than (local mean - C)
                if (src[x] > localMean - settings.localOffsetC) {
                    dst[x] = 255;
                    ++foreground;
                } else {
                    dst[x] = 0;
                }
            }
        }

        char buffer[160];
        std::snprintf(buffer, sizeof(buffer),
                      "Window = %dx%d  |  offset C = %.1f  |  foreground %% = %.2f",
                      blockSize, blockSize, settings.localOffsetC,
                      100.0 * static_cast<double>(foreground) /
                          static_cast<double>(gray.total()));

        res.outputImage = mask;
        res.isEmpty = false;
        res.infoText = buffer;

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

}
