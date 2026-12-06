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

        // Mean Shift is implemented below from scratch (no OpenCV mean-shift call).
        // BGR is used internally so the same code handles gray and color images.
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

        const int rows = work.rows;
        const int cols = work.cols;
        const int total = rows * cols;

        const double hs = std::max(1.0, settings.spatialBandwidth);
        const double hr = std::max(1.0, settings.rangeBandwidth);
        const double hs2 = hs * hs;
        // Grayscale is copied into B, G and R, so squared color distances are
        // 3x larger than the real intensity distance. Scale hr^2 to compensate.
        const double hr2 = hr * hr * (wasGray ? 3.0 : 1.0);

        const int maxIterations = std::max(1, settings.maxIterations);
        const double epsilon2 = 1.0; // stop when the 5-D shift is <= 1

        // Converged mode (x, y, B, G, R) of every pixel
        std::vector<float> modes(static_cast<size_t>(total) * 5);
        std::vector<long> rowIterations(static_cast<size_t>(rows), 0);

        // ---- Step 1: mean shift from every pixel (flat kernel, joint domain) ----
        // Rows are independent, so they are processed in parallel.
        cv::parallel_for_(cv::Range(0, rows), [&](const cv::Range &range) {
            for (int y = range.start; y < range.end; ++y) {
                for (int x = 0; x < cols; ++x) {
                    const cv::Vec3b initial = work.at<cv::Vec3b>(y, x);

                    double mx = x, my = y;
                    double mb = initial[0], mg = initial[1], mr = initial[2];

                    int iter = 0;
                    for (; iter < maxIterations; ++iter) {
                        // Bounding box of the spatial window, clipped to the image
                        const int y0 = std::max(0, static_cast<int>(std::ceil(my - hs)));
                        const int y1 = std::min(rows - 1, static_cast<int>(std::floor(my + hs)));

                        long long sumX = 0, sumY = 0, sumB = 0, sumG = 0, sumR = 0;
                        long long count = 0;

                        for (int ny = y0; ny <= y1; ++ny) {
                            const double ddy = ny - my;
                            const double rem = hs2 - ddy * ddy;
                            if (rem < 0.0) continue;
                            const double half = std::sqrt(rem);
                            const int x0 = std::max(0, static_cast<int>(std::ceil(mx - half)));
                            const int x1 = std::min(cols - 1, static_cast<int>(std::floor(mx + half)));
                            const cv::Vec3b *rowPtr = work.ptr<cv::Vec3b>(ny);

                            for (int nx = x0; nx <= x1; ++nx) {
                                const cv::Vec3b &p = rowPtr[nx];
                                const double db = p[0] - mb;
                                const double dg = p[1] - mg;
                                const double dr = p[2] - mr;
                                if (db * db + dg * dg + dr * dr > hr2) continue;

                                sumX += nx; sumY += ny;
                                sumB += p[0]; sumG += p[1]; sumR += p[2];
                                ++count;
                            }
                        }

                        // Possible only after the mode has moved to a spot with no
                        // sample inside both bandwidths: keep the current mode.
                        if (count == 0) break;

                        const double inv = 1.0 / static_cast<double>(count);
                        const double nxm = sumX * inv, nym = sumY * inv;
                        const double nbm = sumB * inv, ngm = sumG * inv, nrm = sumR * inv;

                        const double shift2 = (nxm - mx) * (nxm - mx) + (nym - my) * (nym - my) +
                                              (nbm - mb) * (nbm - mb) + (ngm - mg) * (ngm - mg) +
                                              (nrm - mr) * (nrm - mr);

                        mx = nxm; my = nym; mb = nbm; mg = ngm; mr = nrm;
                        if (shift2 <= epsilon2) { ++iter; break; }
                    }

                    float *m = &modes[(static_cast<size_t>(y) * cols + x) * 5];
                    m[0] = static_cast<float>(mx); m[1] = static_cast<float>(my);
                    m[2] = static_cast<float>(mb); m[3] = static_cast<float>(mg);
                    m[4] = static_cast<float>(mr);
                    rowIterations[static_cast<size_t>(y)] += iter;
                }
            }
        });

        // ---- Step 2: group pixels whose modes coincide into segments ----
        // Neighbouring pixels are merged (union-find) when their converged modes
        // are within hs (spatially) and hr (in color) of each other.
        std::vector<int> parent(static_cast<size_t>(total));
        for (int i = 0; i < total; ++i) parent[static_cast<size_t>(i)] = i;

        auto findRoot = [&parent](int a) {
            while (parent[static_cast<size_t>(a)] != a) {
                parent[static_cast<size_t>(a)] = parent[static_cast<size_t>(parent[static_cast<size_t>(a)])];
                a = parent[static_cast<size_t>(a)];
            }
            return a;
        };

        auto sameMode = [&](int a, int b) {
            const float *ma = &modes[static_cast<size_t>(a) * 5];
            const float *mb = &modes[static_cast<size_t>(b) * 5];
            const double dx = ma[0] - mb[0], dy = ma[1] - mb[1];
            if (dx * dx + dy * dy > hs2) return false;
            const double db = ma[2] - mb[2], dg = ma[3] - mb[3], dr = ma[4] - mb[4];
            return db * db + dg * dg + dr * dr <= hr2;
        };

        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const int i = y * cols + x;
                if (x + 1 < cols && sameMode(i, i + 1)) {
                    const int ra = findRoot(i), rb = findRoot(i + 1);
                    if (ra != rb) parent[static_cast<size_t>(rb)] = ra;
                }
                if (y + 1 < rows && sameMode(i, i + cols)) {
                    const int ra = findRoot(i), rb = findRoot(i + cols);
                    if (ra != rb) parent[static_cast<size_t>(rb)] = ra;
                }
            }
        }

        // Number the segments and average the mode color of each one
        std::vector<int> segmentOfRoot(static_cast<size_t>(total), -1);
        std::vector<double> sumColor;   // 3 values per segment
        std::vector<long> segmentSize;
        for (int i = 0; i < total; ++i) {
            const int r = findRoot(i);
            int &seg = segmentOfRoot[static_cast<size_t>(r)];
            if (seg < 0) {
                seg = static_cast<int>(segmentSize.size());
                segmentSize.push_back(0);
                sumColor.insert(sumColor.end(), {0.0, 0.0, 0.0});
            }
            const float *m = &modes[static_cast<size_t>(i) * 5];
            sumColor[static_cast<size_t>(seg) * 3 + 0] += m[2];
            sumColor[static_cast<size_t>(seg) * 3 + 1] += m[3];
            sumColor[static_cast<size_t>(seg) * 3 + 2] += m[4];
            segmentSize[static_cast<size_t>(seg)] += 1;
        }

        // ---- Step 3: paint every segment with its mean mode color ----
        cv::Mat painted(work.size(), CV_8UC3);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const int seg = segmentOfRoot[static_cast<size_t>(findRoot(y * cols + x))];
                const double n = static_cast<double>(segmentSize[static_cast<size_t>(seg)]);
                painted.at<cv::Vec3b>(y, x) = cv::Vec3b(
                    cv::saturate_cast<uchar>(sumColor[static_cast<size_t>(seg) * 3 + 0] / n),
                    cv::saturate_cast<uchar>(sumColor[static_cast<size_t>(seg) * 3 + 1] / n),
                    cv::saturate_cast<uchar>(sumColor[static_cast<size_t>(seg) * 3 + 2] / n));
            }
        }

        cv::Mat out;
        if (wasGray) cv::cvtColor(painted, out, cv::COLOR_BGR2GRAY);
        else out = painted;

        long totalIterations = 0;
        for (long v : rowIterations) totalIterations += v;

        char buffer[192];
        std::snprintf(buffer, sizeof(buffer),
                      "hs = %.1f  |  hr = %.1f  |  segments = %zu  |  avg iterations = %.1f",
                      hs, hr, segmentSize.size(),
                      static_cast<double>(totalIterations) / static_cast<double>(total));

        res.outputImage = out;
        res.isEmpty = false;
        res.infoText = buffer;

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

}
