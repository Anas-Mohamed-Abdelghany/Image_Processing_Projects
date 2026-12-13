#include "FaceRecognitionLogic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>

namespace fr {
namespace {

double sampleDistance(const float* query, const float* gallery, int count,
                      DistanceMetric metric, const std::vector<double>& eigenvalues) {
    switch (metric) {
    case DistanceMetric::Cosine: {
        double dot = 0.0;
        double normQuery = 0.0;
        double normGallery = 0.0;
        for (int k = 0; k < count; ++k) {
            dot += static_cast<double>(query[k]) * gallery[k];
            normQuery += static_cast<double>(query[k]) * query[k];
            normGallery += static_cast<double>(gallery[k]) * gallery[k];
        }
        if (normQuery < 1e-12 || normGallery < 1e-12) return 1.0;
        return 1.0 - dot / std::sqrt(normQuery * normGallery);
    }
    case DistanceMetric::Mahalanobis: {
        double sum = 0.0;
        for (int k = 0; k < count; ++k) {
            const double lambda =
                k < static_cast<int>(eigenvalues.size()) && eigenvalues[k] > 1e-9
                    ? eigenvalues[k]
                    : 1e-9;
            const double diff = static_cast<double>(query[k]) - gallery[k];
            sum += diff * diff / lambda;
        }
        return std::sqrt(sum);
    }
    case DistanceMetric::Euclidean:
    default: {
        double sum = 0.0;
        for (int k = 0; k < count; ++k) {
            const double diff = static_cast<double>(query[k]) - gallery[k];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }
    }
}

// Cyclic Jacobi method for a real symmetric matrix (row-major, n x n).
// Fills values (descending) and vectors (column k is eigenvector k).
void jacobiEigen(std::vector<double> matrix, int n, std::vector<double>& values,
                 std::vector<double>& vectors) {
    vectors.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) vectors[static_cast<size_t>(i) * n + i] = 1.0;

    for (int sweep = 0; sweep < 100; ++sweep) {
        double offDiagonal = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) {
                const double value = matrix[static_cast<size_t>(p) * n + q];
                offDiagonal += value * value;
            }
        if (offDiagonal < 1e-20) break;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = matrix[static_cast<size_t>(p) * n + q];
                if (std::fabs(apq) < 1e-15) continue;
                const double app = matrix[static_cast<size_t>(p) * n + p];
                const double aqq = matrix[static_cast<size_t>(q) * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double sign = theta >= 0.0 ? 1.0 : -1.0;
                const double t = sign / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;

                for (int k = 0; k < n; ++k) {
                    const double akp = matrix[static_cast<size_t>(k) * n + p];
                    const double akq = matrix[static_cast<size_t>(k) * n + q];
                    matrix[static_cast<size_t>(k) * n + p] = c * akp - s * akq;
                    matrix[static_cast<size_t>(k) * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    const double apk = matrix[static_cast<size_t>(p) * n + k];
                    const double aqk = matrix[static_cast<size_t>(q) * n + k];
                    matrix[static_cast<size_t>(p) * n + k] = c * apk - s * aqk;
                    matrix[static_cast<size_t>(q) * n + k] = s * apk + c * aqk;
                }
                matrix[static_cast<size_t>(p) * n + q] = 0.0;
                matrix[static_cast<size_t>(q) * n + p] = 0.0;

                for (int k = 0; k < n; ++k) {
                    const double vkp = vectors[static_cast<size_t>(k) * n + p];
                    const double vkq = vectors[static_cast<size_t>(k) * n + q];
                    vectors[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    vectors[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&matrix, n](int a, int b) {
        return matrix[static_cast<size_t>(a) * n + a] >
               matrix[static_cast<size_t>(b) * n + b];
    });

    values.resize(static_cast<size_t>(n));
    std::vector<double> sortedVectors(static_cast<size_t>(n) * n, 0.0);
    for (int k = 0; k < n; ++k) {
        const int source = order[static_cast<size_t>(k)];
        values[static_cast<size_t>(k)] = matrix[static_cast<size_t>(source) * n + source];
        for (int i = 0; i < n; ++i)
            sortedVectors[static_cast<size_t>(i) * n + k] =
                vectors[static_cast<size_t>(i) * n + source];
    }
    vectors.swap(sortedVectors);
}

} // namespace

GrayImage EigenfaceRecognizer::preprocessForModel(const GrayImage& face) const {
    if (!m_model.valid) return GrayImage();
    return DatasetLoader::preprocess(face, m_model.width, m_model.height, m_equalize);
}

bool EigenfaceRecognizer::train(const FaceDataset& dataset, int numComponents,
                                std::string& error, const LogFn& log,
                                FaceDetector* detector) {
    error.clear();
    m_model = EigenModel();

    const int n = static_cast<int>(dataset.trainImages.size());
    if (n < 2) {
        error = "PCA training needs at least 2 training images.";
        return false;
    }
    if (dataset.width <= 0 || dataset.height <= 0) {
        error = "Dataset has no image size.";
        return false;
    }

    const int width = dataset.width;
    const int height = dataset.height;
    const int pixels = width * height;

    // Test-time detection only makes sense when training used the same step.
    const bool useDetection = detector != nullptr && detector->isReady();
    if (detector != nullptr && !useDetection && log)
        log("Face detector is not ready: PCA trains on the full frames instead.");
    int missedDetections = 0;

    // 1. Flatten every training face into a row vector (N x P).
    std::vector<float> data(static_cast<size_t>(n) * pixels, 0.0f);
    for (int i = 0; i < n; ++i) {
        GrayImage sample = dataset.trainImages[static_cast<size_t>(i)];
        if (useDetection) {
            const std::string path = static_cast<size_t>(i) < dataset.trainPaths.size()
                                         ? dataset.trainPaths[static_cast<size_t>(i)]
                                         : std::string();
            const Image source = DatasetLoader::loadOriginal(path, sample);
            const DetectionResult detection =
                detector->detect(ImageData{ source, path }, width, height);
            if (detection.usedFallback) ++missedDetections;
            if (!detection.faceRois.empty()) sample = detection.faceRois.front();
            if (log && (i % 25 == 0))
                log("Face detection on training images: " + std::to_string(i + 1) + "/" +
                    std::to_string(n));
        }
        const GrayImage prepared = DatasetLoader::preprocess(sample, width, height, m_equalize);
        if (prepared.empty()) {
            error = "Could not preprocess a training image.";
            return false;
        }
        float* row = data.data() + static_cast<size_t>(i) * pixels;
        for (int j = 0; j < pixels; ++j) row[j] = static_cast<float>(prepared.pixels[static_cast<size_t>(j)]);
    }

    // 2. Mean face.
    std::vector<float> meanFace(static_cast<size_t>(pixels), 0.0f);
    for (int i = 0; i < n; ++i) {
        const float* row = data.data() + static_cast<size_t>(i) * pixels;
        for (int j = 0; j < pixels; ++j) meanFace[static_cast<size_t>(j)] += row[j];
    }
    for (int j = 0; j < pixels; ++j) meanFace[static_cast<size_t>(j)] /= static_cast<float>(n);

    // 3. A = X - mean, then the small covariance C = A * A^T / (N - 1).
    for (int i = 0; i < n; ++i) {
        float* row = data.data() + static_cast<size_t>(i) * pixels;
        for (int j = 0; j < pixels; ++j) row[j] -= meanFace[static_cast<size_t>(j)];
    }

    std::vector<double> gram(static_cast<size_t>(n) * n, 0.0);
    const double divisor = static_cast<double>(std::max(1, n - 1));
    for (int i = 0; i < n; ++i) {
        const float* rowI = data.data() + static_cast<size_t>(i) * pixels;
        for (int k = i; k < n; ++k) {
            const float* rowK = data.data() + static_cast<size_t>(k) * pixels;
            double dot = 0.0;
            for (int j = 0; j < pixels; ++j) dot += static_cast<double>(rowI[j]) * rowK[j];
            gram[static_cast<size_t>(i) * n + k] = dot / divisor;
            gram[static_cast<size_t>(k) * n + i] = dot / divisor;
        }
    }

    // 4. Eigenvalues / eigenvectors of the symmetric matrix (own Jacobi solver).
    std::vector<double> eigenvalues;
    std::vector<double> eigenvectors;
    jacobiEigen(gram, n, eigenvalues, eigenvectors);

    int maxComponents = 0;
    for (int i = 0; i < n; ++i)
        if (eigenvalues[static_cast<size_t>(i)] > 1e-12) ++maxComponents;
    maxComponents = std::max(0, std::min(maxComponents, n - 1));

    int K = std::max(1, std::min(numComponents, n - 1));
    K = std::min(K, std::max(1, maxComponents));

    // 5. Eigenfaces in image space: u_k^T * A, then normalize.
    std::vector<float> eigenfaces(static_cast<size_t>(K) * pixels, 0.0f);
    for (int k = 0; k < K; ++k) {
        float* face = eigenfaces.data() + static_cast<size_t>(k) * pixels;
        for (int i = 0; i < n; ++i) {
            const double weight = eigenvectors[static_cast<size_t>(i) * n + k];
            const float* row = data.data() + static_cast<size_t>(i) * pixels;
            for (int j = 0; j < pixels; ++j) face[j] += static_cast<float>(weight * row[j]);
        }
        double length = 0.0;
        for (int j = 0; j < pixels; ++j) length += static_cast<double>(face[j]) * face[j];
        length = std::sqrt(length);
        if (length > 1e-9) {
            for (int j = 0; j < pixels; ++j) face[j] = static_cast<float>(face[j] / length);
        }
    }

    // 6. Gallery weights: project every centered training face.
    std::vector<float> weights(static_cast<size_t>(n) * K, 0.0f);
    for (int i = 0; i < n; ++i) {
        const float* row = data.data() + static_cast<size_t>(i) * pixels;
        for (int k = 0; k < K; ++k) {
            const float* face = eigenfaces.data() + static_cast<size_t>(k) * pixels;
            double dot = 0.0;
            for (int j = 0; j < pixels; ++j) dot += static_cast<double>(row[j]) * face[j];
            weights[static_cast<size_t>(i) * K + k] = static_cast<float>(dot);
        }
    }

    double totalVariance = 0.0;
    double keptVariance = 0.0;
    for (int i = 0; i < n; ++i) {
        const double value = eigenvalues[static_cast<size_t>(i)];
        if (value > 0.0) totalVariance += value;
        if (i < K && value > 0.0) keptVariance += value;
    }

    m_model.meanFace = std::move(meanFace);
    m_model.eigenfaces = std::move(eigenfaces);
    m_model.trainWeights = std::move(weights);
    m_model.trainLabels = dataset.trainLabels;
    m_model.eigenvalues = eigenvalues;
    m_model.numComponents = K;
    m_model.width = width;
    m_model.height = height;
    m_model.varianceKept = totalVariance > 0.0 ? keptVariance / totalVariance : 0.0;
    m_model.usedDetection = useDetection;
    m_model.valid = true;

    if (log) {
        std::ostringstream os;
        os << "PCA trained: " << n << " samples, " << pixels << " pixels, K=" << K
           << ", variance kept=" << (m_model.varianceKept * 100.0) << "%";
        if (useDetection) {
            os << ", face detection on training images (" << (n - missedDetections) << "/" << n
               << " detected)";
        } else {
            os << ", training on full frames";
        }
        log(os.str());
    }
    return true;
}

RecognitionResult EigenfaceRecognizer::recognize(const GrayImage& faceImage) const {
    RecognitionResult result;
    const auto start = std::chrono::steady_clock::now();
    auto finish = [&result, &start]() {
        const auto end = std::chrono::steady_clock::now();
        result.computationTimeMs =
            std::chrono::duration<double, std::milli>(end - start).count();
    };

    if (!m_model.valid || faceImage.empty() || m_model.trainWeights.empty()) {
        finish();
        return result;
    }

    const GrayImage prepared = preprocessForModel(faceImage);
    if (prepared.empty()) {
        finish();
        return result;
    }

    const int pixels = m_model.width * m_model.height;
    const int K = m_model.numComponents;
    std::vector<float> query(static_cast<size_t>(K), 0.0f);
    for (int k = 0; k < K; ++k) {
        const float* face = m_model.eigenface(k);
        double dot = 0.0;
        for (int j = 0; j < pixels; ++j) {
            const double centered =
                static_cast<double>(prepared.pixels[static_cast<size_t>(j)]) -
                m_model.meanFace[static_cast<size_t>(j)];
            dot += centered * face[j];
        }
        query[static_cast<size_t>(k)] = static_cast<float>(dot);
    }

    const int gallery = static_cast<int>(m_model.trainWeights.size() / K);
    double best = std::numeric_limits<double>::max();
    double second = std::numeric_limits<double>::max();
    int bestIndex = 0;

    result.allDistances.reserve(static_cast<size_t>(gallery));
    for (int i = 0; i < gallery; ++i) {
        const double distance = sampleDistance(query.data(), m_model.weight(i), K,
                                               m_metric, m_model.eigenvalues);
        result.allDistances.push_back(distance);
        if (distance < best) {
            second = best;
            best = distance;
            bestIndex = i;
        } else if (distance < second) {
            second = distance;
        }
    }

    result.minDistance = best;
    result.secondBestDistance = second == std::numeric_limits<double>::max() ? best : second;
    result.predictedLabel = bestIndex < static_cast<int>(m_model.trainLabels.size())
                                ? m_model.trainLabels[static_cast<size_t>(bestIndex)]
                                : -1;
    finish();
    return result;
}

GrayImage EigenfaceRecognizer::toDisplayImage(const std::vector<float>& vector, int width,
                                              int height) {
    GrayImage display;
    if (vector.size() < static_cast<size_t>(width) * height || width <= 0 || height <= 0)
        return display;

    float minValue = vector[0];
    float maxValue = vector[0];
    for (int i = 0; i < width * height; ++i) {
        minValue = std::min(minValue, vector[static_cast<size_t>(i)]);
        maxValue = std::max(maxValue, vector[static_cast<size_t>(i)]);
    }

    display.width = width;
    display.height = height;
    display.pixels.resize(static_cast<size_t>(width) * height);
    const float span = maxValue - minValue;
    for (int i = 0; i < width * height; ++i) {
        const float value = span < 1e-9f ? 0.0f : (vector[static_cast<size_t>(i)] - minValue) / span;
        display.pixels[static_cast<size_t>(i)] =
            static_cast<unsigned char>(std::max(0.0f, std::min(255.0f, value * 255.0f + 0.5f)));
    }
    return display;
}

} // namespace fr
