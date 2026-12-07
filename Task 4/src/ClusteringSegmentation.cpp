#include "SegmentationLogic.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>

// =========================================================
// PERSON 3: Clustering-Based Unsupervised Segmentation
// 1. K-Means Segmentation (Gray / Color)       -- implemented from scratch
// 2. Agglomerative Hierarchical Segmentation (Gray / Color)
// =========================================================

namespace {

    // Result of one complete K-Means run
    struct KMeansRun {
        std::vector<double> centers;   // k * channels values
        std::vector<int> labels;       // one label per pixel
        double sse = std::numeric_limits<double>::max(); // sum of squared errors
        int iterations = 0;
    };

    // Squared Euclidean distance between a pixel and a center
    inline double sqDist(const uchar *p, const double *c, int channels)
    {
        double d2 = 0.0;
        for (int j = 0; j < channels; ++j) {
            const double d = static_cast<double>(p[j]) - c[j];
            d2 += d * d;
        }
        return d2;
    }

    // ---- K-Means++ seeding: spreads the initial centers far apart ----
    void initCentersPlusPlus(const uchar *px, size_t n, int channels, int k,
                             std::mt19937 &rng, std::vector<double> &centers)
    {
        centers.assign(static_cast<size_t>(k) * channels, 0.0);

        // First center: a uniformly random pixel
        std::uniform_int_distribution<size_t> pick(0, n - 1);
        {
            const uchar *p = px + pick(rng) * channels;
            for (int j = 0; j < channels; ++j) centers[j] = p[j];
        }

        // minDist[i] = squared distance from pixel i to its nearest chosen center
        std::vector<double> minDist(n, std::numeric_limits<double>::max());

        for (int c = 1; c < k; ++c) {
            const double *last = &centers[static_cast<size_t>(c - 1) * channels];
            double total = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double d = sqDist(px + i * channels, last, channels);
                if (d < minDist[i]) minDist[i] = d;
                total += minDist[i];
            }

            size_t chosen = pick(rng);   // fallback if every pixel is identical
            if (total > 0.0) {
                // Sample a pixel with probability proportional to minDist
                std::uniform_real_distribution<double> r(0.0, total);
                const double target = r(rng);
                double acc = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    acc += minDist[i];
                    if (acc >= target) { chosen = i; break; }
                }
            }
            const uchar *p = px + chosen * channels;
            for (int j = 0; j < channels; ++j)
                centers[static_cast<size_t>(c) * channels + j] = p[j];
        }
    }

    // ---- One full K-Means run (Lloyd's algorithm) ----
    KMeansRun runKMeans(const uchar *px, size_t n, int channels, int k,
                        int maxIter, double eps, std::mt19937 &rng)
    {
        KMeansRun run;
        run.labels.assign(n, 0);
        initCentersPlusPlus(px, n, channels, k, rng, run.centers);

        std::vector<double> sums(static_cast<size_t>(k) * channels);
        std::vector<long long> counts(static_cast<size_t>(k));

        // Assignment step: label every pixel with its nearest center.
        // Also gathers the sums needed for the update step and the SSE.
        // Returns the index of the pixel that fits its center worst.
        auto assign = [&]() -> size_t {
            std::fill(sums.begin(), sums.end(), 0.0);
            std::fill(counts.begin(), counts.end(), 0LL);
            double sse = 0.0;
            double worst = -1.0;
            size_t worstIdx = 0;

            for (size_t i = 0; i < n; ++i) {
                const uchar *p = px + i * channels;
                int best = 0;
                double bestD = std::numeric_limits<double>::max();
                for (int c = 0; c < k; ++c) {
                    const double d = sqDist(p, &run.centers[static_cast<size_t>(c) * channels], channels);
                    if (d < bestD) { bestD = d; best = c; }
                }
                run.labels[i] = best;
                sse += bestD;
                counts[best] += 1;
                for (int j = 0; j < channels; ++j)
                    sums[static_cast<size_t>(best) * channels + j] += p[j];
                if (bestD > worst) { worst = bestD; worstIdx = i; }
            }
            run.sse = sse;
            return worstIdx;
        };

        for (int it = 0; it < maxIter; ++it) {
            const size_t worstIdx = assign();
            run.iterations = it + 1;

            // Update step: each center becomes the mean of its pixels
            double maxShift2 = 0.0;
            for (int c = 0; c < k; ++c) {
                double *center = &run.centers[static_cast<size_t>(c) * channels];
                double next[3] = {0, 0, 0};

                if (counts[c] > 0) {
                    for (int j = 0; j < channels; ++j)
                        next[j] = sums[static_cast<size_t>(c) * channels + j] / static_cast<double>(counts[c]);
                } else {
                    // Empty cluster: restart it at the worst-fitting pixel
                    const uchar *p = px + worstIdx * channels;
                    for (int j = 0; j < channels; ++j) next[j] = p[j];
                }

                double shift2 = 0.0;
                for (int j = 0; j < channels; ++j) {
                    const double d = next[j] - center[j];
                    shift2 += d * d;
                    center[j] = next[j];
                }
                maxShift2 = std::max(maxShift2, shift2);
            }

            if (maxShift2 < eps * eps) break;   // converged
        }

        // Final assignment so labels and SSE match the settled centers
        assign();
        return run;
    }

    // Paint every pixel with the center (mean color) of its cluster
    cv::Mat paintClusters(const std::vector<int> &labels, const std::vector<double> &centers,
                          const cv::Size &size, int channels)
    {
        cv::Mat out(size, channels == 3 ? CV_8UC3 : CV_8UC1);
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) {
                const int label = labels[static_cast<size_t>(y) * size.width + x];
                const double *c = &centers[static_cast<size_t>(label) * channels];
                if (channels == 3) {
                    out.at<cv::Vec3b>(y, x) = cv::Vec3b(
                        cv::saturate_cast<uchar>(c[0]),
                        cv::saturate_cast<uchar>(c[1]),
                        cv::saturate_cast<uchar>(c[2]));
                } else {
                    out.at<uchar>(y, x) = cv::saturate_cast<uchar>(c[0]);
                }
            }
        }
        return out;
    }

} // namespace

namespace ClusteringSegmentation {

    SegmentationResult kmeansSegmentation(const ImageData &data,
                                          const SegmentationSettings &settings)
    {
        SegmentationResult res;
        if (!data.isLoaded) return res;

        const cv::Mat &input = settings.useColor ? data.colorImage : data.grayscaleImage;
        if (input.empty()) return res;

        const auto t0 = std::chrono::steady_clock::now();

        // Make sure we have a continuous 8-bit buffer to walk through
        cv::Mat work;
        if (input.depth() != CV_8U) input.convertTo(work, CV_8U);
        else work = input;
        if (!work.isContinuous()) work = work.clone();

        const int channels = work.channels();
        if (channels != 1 && channels != 3) return res;

        const size_t n = work.total();
        const int k = std::max(2, std::min(settings.kClusters, 16));
        const int maxIter = std::max(1, settings.maxIterations);
        const double eps = 1.0;          // stop when no center moves more than 1 level
        const int attempts = 3;          // keep the run with the lowest SSE

        std::mt19937 rng(12345);         // fixed seed -> repeatable results
        KMeansRun best;
        for (int a = 0; a < attempts; ++a) {
            KMeansRun run = runKMeans(work.data, n, channels, k, maxIter, eps, rng);
            if (run.sse < best.sse) best = std::move(run);
        }

        const cv::Mat out = paintClusters(best.labels, best.centers, work.size(), channels);

        // Population share of each cluster
        std::vector<long long> counts(static_cast<size_t>(k), 0);
        for (size_t i = 0; i < n; ++i) counts[best.labels[i]] += 1;

        char head[160];
        std::snprintf(head, sizeof(head),
                      "K = %d  |  iterations = %d  |  SSE = %.3g  |  cluster %%:",
                      k, best.iterations, best.sse);
        std::string info = head;
        char buffer[32];
        for (int c = 0; c < k; ++c) {
            std::snprintf(buffer, sizeof(buffer), " %.1f",
                          100.0 * static_cast<double>(counts[c]) / static_cast<double>(n));
            info += buffer;
        }

        res.outputImage = out;
        res.isEmpty = false;
        res.infoText = info;

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

    SegmentationResult agglomerativeSegmentation(const ImageData &data,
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

        const int channels = work.channels();
        const int k = std::max(2, std::min(settings.kClusters, 16));

        // ---- 1. Quantise the feature space into a histogram of colour bins ----
        // (a full O(N^2) agglomeration over every pixel is infeasible, so the
        //  hierarchy is built over the populated colour bins and every pixel is
        //  then mapped through its bin.)
        const int bits = (channels == 3) ? 3 : 5;      // 8^3 = 512 or 32 bins/channel
        const int shift = 8 - bits;
        const int levels = 1 << bits;

        struct Bin {
            double sum[3] = {0, 0, 0};
            long count = 0;
        };

        std::vector<Bin> bins(static_cast<size_t>(std::pow(levels, channels)));
        std::vector<int> pixelBin(static_cast<size_t>(work.total()), 0);

        for (int y = 0; y < work.rows; ++y) {
            for (int x = 0; x < work.cols; ++x) {
                int binIndex = 0;
                if (channels == 3) {
                    const cv::Vec3b p = work.at<cv::Vec3b>(y, x);
                    binIndex = ((p[0] >> shift) * levels + (p[1] >> shift)) * levels + (p[2] >> shift);
                    Bin &b = bins[binIndex];
                    b.sum[0] += p[0]; b.sum[1] += p[1]; b.sum[2] += p[2];
                    b.count += 1;
                } else {
                    const uchar p = work.at<uchar>(y, x);
                    binIndex = p >> shift;
                    Bin &b = bins[binIndex];
                    b.sum[0] += p;
                    b.count += 1;
                }
                pixelBin[static_cast<size_t>(y) * work.cols + x] = binIndex;
            }
        }

        // Keep only populated bins
        std::vector<int> active;
        active.reserve(bins.size());
        for (size_t i = 0; i < bins.size(); ++i) {
            if (bins[i].count > 0) active.push_back(static_cast<int>(i));
        }
        if (active.empty()) return res;

        const int m = static_cast<int>(active.size());
        struct Cluster {
            double mean[3] = {0, 0, 0};
            long weight = 0;
        };
        std::vector<Cluster> clusters(m);
        for (int i = 0; i < m; ++i) {
            const Bin &b = bins[active[i]];
            for (int c = 0; c < 3; ++c) {
                clusters[i].mean[c] = (c < channels) ? b.sum[c] / b.count : 0.0;
            }
            clusters[i].weight = b.count;
        }

        // ---- 2. Ward-style agglomerative merge until k clusters remain ----
        const int target = std::min(k, m);
        std::vector<bool> alive(m, true);
        int aliveCount = m;

        auto mergeCost = [&](int a, int b) {
            double dist2 = 0.0;
            for (int c = 0; c < channels; ++c) {
                const double d = clusters[a].mean[c] - clusters[b].mean[c];
                dist2 += d * d;
            }
            const double wa = static_cast<double>(clusters[a].weight);
            const double wb = static_cast<double>(clusters[b].weight);
            return dist2 * wa * wb / (wa + wb);
        };

        while (aliveCount > target) {
            int bestA = -1, bestB = -1;
            double bestCost = std::numeric_limits<double>::max();
            for (int a = 0; a < m; ++a) {
                if (!alive[a]) continue;
                for (int b = a + 1; b < m; ++b) {
                    if (!alive[b]) continue;
                    const double cost = mergeCost(a, b);
                    if (cost < bestCost) { bestCost = cost; bestA = a; bestB = b; }
                }
            }
            if (bestA < 0) break;

            const double wa = static_cast<double>(clusters[bestA].weight);
            const double wb = static_cast<double>(clusters[bestB].weight);
            for (int c = 0; c < 3; ++c) {
                clusters[bestA].mean[c] =
                    (clusters[bestA].mean[c] * wa + clusters[bestB].mean[c] * wb) / (wa + wb);
            }
            clusters[bestA].weight += clusters[bestB].weight;
            alive[bestB] = false;
            --aliveCount;
        }

        // Resolve which surviving cluster each colour bin belongs to
        std::vector<int> survivors;
        for (int i = 0; i < m; ++i) if (alive[i]) survivors.push_back(i);

        std::vector<int> binCluster(bins.size(), -1);
        for (int i = 0; i < m; ++i) {
            const Bin &b = bins[active[i]];
            double feature[3] = {0, 0, 0};
            for (int c = 0; c < channels; ++c) feature[c] = b.sum[c] / b.count;

            int bestSurvivor = 0;
            double bestDist = std::numeric_limits<double>::max();
            for (size_t s = 0; s < survivors.size(); ++s) {
                double d2 = 0.0;
                for (int c = 0; c < channels; ++c) {
                    const double d = feature[c] - clusters[survivors[s]].mean[c];
                    d2 += d * d;
                }
                if (d2 < bestDist) { bestDist = d2; bestSurvivor = static_cast<int>(s); }
            }
            binCluster[active[i]] = bestSurvivor;
        }

        // ---- 3. Paint every pixel with its cluster's mean colour ----
        cv::Mat out(work.size(), channels == 3 ? CV_8UC3 : CV_8UC1);
        for (int y = 0; y < work.rows; ++y) {
            for (int x = 0; x < work.cols; ++x) {
                const int bin = pixelBin[static_cast<size_t>(y) * work.cols + x];
                const int cluster = binCluster[bin];
                const Cluster &cl = clusters[survivors[cluster]];
                if (channels == 3) {
                    out.at<cv::Vec3b>(y, x) = cv::Vec3b(
                        cv::saturate_cast<uchar>(cl.mean[0]),
                        cv::saturate_cast<uchar>(cl.mean[1]),
                        cv::saturate_cast<uchar>(cl.mean[2]));
                } else {
                    out.at<uchar>(y, x) = cv::saturate_cast<uchar>(cl.mean[0]);
                }
            }
        }

        char buffer[192];
        std::snprintf(buffer, sizeof(buffer),
                      "K = %d  |  colour bins = %d  |  Ward linkage  |  merges = %d",
                      static_cast<int>(survivors.size()), m, m - static_cast<int>(survivors.size()));

        res.outputImage = out;
        res.isEmpty = false;
        res.infoText = buffer;

        const auto t1 = std::chrono::steady_clock::now();
        res.computationTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

}