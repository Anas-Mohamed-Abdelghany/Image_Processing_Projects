#include "SegmentationLogic.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <deque>
#include <limits>
#include <vector>
#include <opencv2/imgproc.hpp>

// =========================================================
// PERSON 4: Spatial / Region-Based Unsupervised Segmentation
// 1. Region Growing Segmentation (Gray / Color)
// 2. Mean Shift Segmentation (Gray / Color)
// =========================================================

namespace {

    // Squared feature distance between a pixel and a running region mean
    double featureDistance(const cv::Mat &img, int y, int x, const double mean[3])
    {
        double d2 = 0.0;
        if (img.channels() == 3) {
            const cv::Vec3b p = img.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c) {
                const double d = p[c] - mean[c];
                d2 += d * d;
            }
        } else {
            const double d = static_cast<double>(img.at<uchar>(y, x)) - mean[0];
            d2 = d * d;
        }
        return d2;
    }

} // namespace

namespace SpatialSegmentation {

    SegmentationResult regionGrowingSegmentation(const ImageData &data,
                                                 const SegmentationSettings &settings)
    {
        SegmentationResult res;
        if (!data.isLoaded) return res;

        const cv::Mat &input = settings.useColor ? data.colorImage : data.grayscaleImage;
        if (input.empty()) return res;

        const auto t0 = std::chrono::steady_clock::now();

        cv::Mat work;
        if (input.depth() != CV_8U) input.convertTo(work, CV_8U);
        else work = input;

        const int rows = work.rows;
        const int cols = work.cols;
        const int channels = work.channels();

        cv::Mat labels(rows, cols, CV_32S, cv::Scalar(-1));
        const double tolerance = std::max(0.1, settings.regionThreshold);
        const double tolerance2 = tolerance * tolerance;

        // Seeds spread on a regular grid over the image
        const int seedTarget = std::max(1, settings.numSeeds);
        int grid = static_cast<int>(std::lround(std::sqrt(static_cast<double>(seedTarget))));
        grid = std::max(1, grid);

        struct Seed { int y, x; };
        std::vector<Seed> seeds;
        seeds.reserve(static_cast<size_t>(grid * grid));
        for (int gy = 0; gy < grid; ++gy) {
            for (int gx = 0; gx < grid; ++gx) {
                const int y = std::min(rows - 1, static_cast<int>((gy + 0.5) * rows / grid));
                const int x = std::min(cols - 1, static_cast<int>((gx + 0.5) * cols / grid));
                seeds.push_back({y, x});
            }
        }

        struct RegionStat {
            double mean[3] = {0, 0, 0};
            long count = 0;
        };
        std::vector<RegionStat> regions;
        regions.reserve(seeds.size());

        const int dy[4] = {-1, 1, 0, 0};
        const int dx[4] = {0, 0, -1, 1};

        std::deque<cv::Point> queue;

        for (const Seed &seed : seeds) {
            if (labels.at<int>(seed.y, seed.x) != -1) continue;

            const int label = static_cast<int>(regions.size());
            regions.push_back(RegionStat{});

            if (channels == 3) {
                const cv::Vec3b p = work.at<cv::Vec3b>(seed.y, seed.x);
                for (int c = 0; c < 3; ++c) regions[label].mean[c] = p[c];
            } else {
                regions[label].mean[0] = work.at<uchar>(seed.y, seed.x);
            }

            labels.at<int>(seed.y, seed.x) = label;
            regions[label].count = 1;
            queue.clear();
            queue.emplace_back(seed.x, seed.y);

            while (!queue.empty()) {
                const cv::Point p = queue.front();
                queue.pop_front();

                for (int n = 0; n < 4; ++n) {
                    const int ny = p.y + dy[n];
                    const int nx = p.x + dx[n];
                    if (ny < 0 || nx < 0 || ny >= rows || nx >= cols) continue;
                    if (labels.at<int>(ny, nx) != -1) continue;
                    if (featureDistance(work, ny, nx, regions[label].mean) > tolerance2) continue;

                    labels.at<int>(ny, nx) = label;
                    queue.emplace_back(nx, ny);

                    // Incremental mean update
                    regions[label].count += 1;
                    const double k = static_cast<double>(regions[label].count);
                    if (channels == 3) {
                        const cv::Vec3b v = work.at<cv::Vec3b>(ny, nx);
                        for (int c = 0; c < 3; ++c) {
                            regions[label].mean[c] += (v[c] - regions[label].mean[c]) / k;
                        }
                    } else {
                        const double v = work.at<uchar>(ny, nx);
                        regions[label].mean[0] += (v - regions[label].mean[0]) / k;
                    }
                }
            }
        }

        // Pixels that never met the tolerance join the neighbouring region whose
        // mean is closest, so the whole image is covered by the partition.
        {
            std::deque<cv::Point> pending;
            size_t remaining = 0;
            for (int y = 0; y < rows; ++y) {
                for (int x = 0; x < cols; ++x) {
                    if (labels.at<int>(y, x) == -1) {
                        pending.emplace_back(x, y);
                        ++remaining;
                    }
                }
            }

            while (remaining > 0 && !pending.empty()) {
                bool progress = false;
                const size_t pass = pending.size();
                for (size_t i = 0; i < pass && remaining > 0; ++i) {
                    const cv::Point p = pending.front();
                    pending.pop_front();
                    if (labels.at<int>(p.y, p.x) != -1) continue;

                    int bestLabel = -1;
                    double bestDist = std::numeric_limits<double>::max();
                    for (int n = 0; n < 4; ++n) {
                        const int ny = p.y + dy[n];
                        const int nx = p.x + dx[n];
                        if (ny < 0 || nx < 0 || ny >= rows || nx >= cols) continue;
                        const int nl = labels.at<int>(ny, nx);
                        if (nl < 0) continue;
                        const double d = featureDistance(work, p.y, p.x, regions[nl].mean);
                        if (d < bestDist) { bestDist = d; bestLabel = nl; }
                    }

                    if (bestLabel >= 0) {
                        labels.at<int>(p.y, p.x) = bestLabel;
                        --remaining;
                        progress = true;
                    } else {
                        pending.push_back(p);
                    }
                }
                if (!progress) break;
            }
        }

        // Paint each region with its mean colour (colour mode) or the region
        // palette (grayscale mode, where regions share similar grey levels).
        cv::Mat out(work.size(), channels == 3 ? CV_8UC3 : CV_8UC1);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const int label = labels.at<int>(y, x);
                if (channels == 3) {
                    const RegionStat &r = regions[label];
                    out.at<cv::Vec3b>(y, x) = cv::Vec3b(
                        cv::saturate_cast<uchar>(r.mean[0]),
                        cv::saturate_cast<uchar>(r.mean[1]),
                        cv::saturate_cast<uchar>(r.mean[2]));
                } else {
                    // Map the label to a grey level so neighbouring regions differ
                    out.at<uchar>(y, x) = static_cast<uchar>(
                        cv::saturate_cast<uchar>(255 * (label % 8) / 7));
                }
            }
        }

        long unassigned = 0;
        for (int y = 0; y < rows; ++y) {
            const int *row = labels.ptr<int>(y);
            for (int x = 0; x < cols; ++x) if (row[x] < 0) ++unassigned;
        }

        char buffer[192];
        std::snprintf(buffer, sizeof(buffer),
                      "Seeds = %d  |  regions = %zu  |  tolerance = %.1f  |  unassigned px = %ld",
                      static_cast<int>(seeds.size()), regions.size(), tolerance, unassigned);

        res.outputImage = out;
        res.isEmpty = false;
        res.infoText = buffer;

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

    SegmentationResult meanShiftSegmentation(const ImageData &data,
                                             const SegmentationSettings &settings)
    {
        SegmentationResult res;
        if (!data.isLoaded) return res;

        const cv::Mat &input = settings.useColor ? data.colorImage : data.grayscaleImage;
        if (input.empty()) return res;

        const auto t0 = std::chrono::steady_clock::now();

        // Mean shift filtering works on 8-bit 3-channel images, so grayscale
        // input is temporarily promoted to three identical channels.
        cv::Mat work;
        const bool wasGray = (input.channels() == 1);
        if (wasGray) {
            cv::Mat u8;
            if (input.depth() != CV_8U) input.convertTo(u8, CV_8U);
            else u8 = input;
            cv::cvtColor(u8, work, cv::COLOR_GRAY2BGR);
        } else {
            if (input.depth() != CV_8U) input.convertTo(work, CV_8U);
            else work = input;
        }

        const double sp = std::max(1.0, settings.spatialBandwidth);
        const double sr = std::max(1.0, settings.rangeBandwidth);

        cv::Mat filtered;
        cv::pyrMeanShiftFiltering(work, filtered, sp, sr, 1,
                                  cv::TermCriteria(cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS,
                                                   5, 1.0));

        cv::Mat out;
        if (wasGray) {
            cv::cvtColor(filtered, out, cv::COLOR_BGR2GRAY);
        } else {
            out = filtered;
        }

        // Count distinct flat regions (4-connected plateaus in the filtered image)
        cv::Mat grayForLabels;
        cv::cvtColor(filtered, grayForLabels, cv::COLOR_BGR2GRAY);
        cv::Mat edges;
        cv::Laplacian(grayForLabels, edges, CV_8U);
        cv::threshold(edges, edges, 0, 255, cv::THRESH_BINARY);

        char buffer[192];
        std::snprintf(buffer, sizeof(buffer),
                      "Spatial bandwidth hs = %.1f  |  range bandwidth hr = %.1f  |  edge px % = %.2f",
                      sp, sr,
                      100.0 * static_cast<double>(cv::countNonZero(edges)) /
                          static_cast<double>(edges.total()));

        res.outputImage = out;
        res.isEmpty = false;
        res.infoText = buffer;

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

}
