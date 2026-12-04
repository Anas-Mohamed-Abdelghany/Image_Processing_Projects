#include "SegmentationLogic.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <array>
#include <algorithm>
#include <string>
#include <opencv2/imgproc.hpp>

// =========================================================
// PERSON 1: Global Thresholding
// 1. Optimal Thresholding (iterative background/foreground mean)
// 2. Otsu Thresholding (maximize between-class variance)
// =========================================================

namespace {

    // Cumulative histogram of a single-channel 8-bit image
    std::array<double, 256> buildHistogram(const cv::Mat &gray)
    {
        std::array<double, 256> hist{};
        hist.fill(0.0);
        for (int y = 0; y < gray.rows; ++y) {
            const uchar *row = gray.ptr<uchar>(y);
            for (int x = 0; x < gray.cols; ++x) {
                hist[row[x]] += 1.0;
            }
        }
        return hist;
    }

    // Exhaustive Otsu: the level that maximizes the between-class variance
    int otsuFromHistogram(const std::array<double, 256> &hist, double total)
    {
        double sumAll = 0.0;
        for (int i = 0; i < 256; ++i) sumAll += i * hist[i];

        double weightBackground = 0.0;
        double sumBackground = 0.0;
        double bestVariance = -1.0;
        int bestThreshold = 0;

        for (int t = 0; t < 256; ++t) {
            weightBackground += hist[t];
            if (weightBackground == 0.0) continue;

            const double weightForeground = total - weightBackground;
            if (weightForeground == 0.0) break;

            sumBackground += t * hist[t];
            const double meanBackground = sumBackground / weightBackground;
            const double meanForeground = (sumAll - sumBackground) / weightForeground;

            const double delta = meanBackground - meanForeground;
            const double variance = weightBackground * weightForeground * delta * delta;
            if (variance > bestVariance) {
                bestVariance = variance;
                bestThreshold = t;
            }
        }
        return bestThreshold;
    }

    std::string fmt(const char *pattern, double value)
    {
        char buffer[128];
        std::snprintf(buffer, sizeof(buffer), pattern, value);
        return std::string(buffer);
    }

} // namespace

namespace GlobalThresholding {

    SegmentationResult optimalThresholding(const cv::Mat &grayscaleImage,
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

        const double eps = std::max(0.01, settings.optimalEpsilon);

        // Initial guess: mean intensity of the whole image
        double sum = 0.0;
        for (int y = 0; y < gray.rows; ++y) {
            const uchar *row = gray.ptr<uchar>(y);
            for (int x = 0; x < gray.cols; ++x) sum += row[x];
        }
        double threshold = sum / static_cast<double>(gray.total());

        int iterations = 0;
        const int maxIterations = 100;
        for (; iterations < maxIterations; ++iterations) {
            double sumLow = 0.0, sumHigh = 0.0;
            double countLow = 0.0, countHigh = 0.0;

            for (int y = 0; y < gray.rows; ++y) {
                const uchar *row = gray.ptr<uchar>(y);
                for (int x = 0; x < gray.cols; ++x) {
                    const double v = row[x];
                    if (v <= threshold) { sumLow += v; countLow += 1.0; }
                    else                { sumHigh += v; countHigh += 1.0; }
                }
            }

            if (countLow == 0.0 || countHigh == 0.0) break;

            const double meanLow = sumLow / countLow;
            const double meanHigh = sumHigh / countHigh;
            const double next = 0.5 * (meanLow + meanHigh);

            const bool converged = std::fabs(next - threshold) < eps;
            threshold = next;
            if (converged) { ++iterations; break; }
        }

        const int thresholdInt = std::min(255, std::max(0, static_cast<int>(std::lround(threshold))));

        cv::Mat mask;
        cv::threshold(gray, mask, thresholdInt, 255, cv::THRESH_BINARY);

        res.outputImage = mask;
        res.isEmpty = false;
        res.infoText = "Optimal threshold = " + std::to_string(thresholdInt) +
                       "  |  iterations = " + std::to_string(iterations) +
                       "  |  epsilon = " + fmt("%.2f", eps) +
                       "  |  foreground % = " + fmt("%.2f",
                           100.0 * static_cast<double>(cv::countNonZero(mask)) /
                           static_cast<double>(gray.total()));

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

    SegmentationResult otsuThresholding(const cv::Mat &grayscaleImage,
                                        const SegmentationSettings &settings)
    {
        SegmentationResult res;
        (void)settings;
        if (grayscaleImage.empty()) return res;

        const auto t0 = std::chrono::steady_clock::now();

        cv::Mat gray;
        if (grayscaleImage.type() != CV_8UC1) {
            grayscaleImage.convertTo(gray, CV_8UC1);
        } else {
            gray = grayscaleImage;
        }

        const std::array<double, 256> hist = buildHistogram(gray);
        const int threshold = otsuFromHistogram(hist, static_cast<double>(gray.total()));

        cv::Mat mask;
        cv::threshold(gray, mask, threshold, 255, cv::THRESH_BINARY);

        res.outputImage = mask;
        res.isEmpty = false;
        res.infoText = "Otsu threshold = " + std::to_string(threshold) +
                       "  |  foreground % = " + fmt("%.2f",
                           100.0 * static_cast<double>(cv::countNonZero(mask)) /
                           static_cast<double>(gray.total()));

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

}
