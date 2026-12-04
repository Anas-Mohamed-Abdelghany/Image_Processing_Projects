#include "SegmentationLogic.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <limits>
#include <string>
#include <vector>
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>

// =========================================================
// PERSON 3: Clustering-Based Unsupervised Segmentation
// 1. K-Means Segmentation (Gray / Color)
// 2. Agglomerative Hierarchical Segmentation (Gray / Color)
// =========================================================

namespace {

    bool toFloatSamples(const cv::Mat &input, cv::Mat &samples)
    {
        if (input.empty()) return false;
        cv::Mat work;
        if (input.depth() != CV_8U) input.convertTo(work, CV_8U);
        else work = input;

        cv::Mat floats;
        work.convertTo(floats, CV_32F);
        samples = floats.reshape(1, static_cast<int>(work.total()));
        return !samples.empty();
    }

    // Paint every pixel with the representative value of its cluster.
    cv::Mat labelToImage(const cv::Mat &labels, const cv::Mat &centers,
                         const cv::Size &size, int channels)
    {
        cv::Mat out(size, channels == 3 ? CV_8UC3 : CV_8UC1);
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) {
                const int idx = y * size.width + x;
                const int label = labels.at<int>(idx);
                if (channels == 3) {
                    const float *c = centers.ptr<float>(label);
                    out.at<cv::Vec3b>(y, x) = cv::Vec3b(
                        cv::saturate_cast<uchar>(c[0]),
                        cv::saturate_cast<uchar>(c[1]),
                        cv::saturate_cast<uchar>(c[2]));
                } else {
                    out.at<uchar>(y, x) = cv::saturate_cast<uchar>(centers.at<float>(label, 0));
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

        cv::Mat samples;
        if (!toFloatSamples(input, samples)) return res;

        const int channels = input.channels();
        const int k = std::max(2, std::min(settings.kClusters, 16));

        cv::Mat labels, centers;
        const cv::TermCriteria criteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS,
                                        std::max(1, settings.maxIterations), 1.0);
        cv::kmeans(samples, k, labels,
                   criteria,
                   3,                                  // attempts
                   cv::KMEANS_PP_CENTERS,
                   centers);

        labels = labels.reshape(1, input.rows);
        const cv::Mat out = labelToImage(labels, centers, input.size(), channels);

        // Population share of each cluster
        std::vector<int> counts(k, 0);
        for (int y = 0; y < labels.rows; ++y) {
            const int *row = labels.ptr<int>(y);
            for (int x = 0; x < labels.cols; ++x) counts[row[x]] += 1;
        }
        std::string info = "K = " + std::to_string(k) +
                           "  |  max iter = " + std::to_string(settings.maxIterations) +
                           "  |  cluster %:";
        char buffer[32];
        for (int c = 0; c < k; ++c) {
            std::snprintf(buffer, sizeof(buffer), " %.1f",
                          100.0 * counts[c] / static_cast<double>(labels.total()));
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
