#include "FaceRecognitionLogic.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>

namespace fr {
namespace {

double sampleDistance(const cv::Mat& query, const cv::Mat& gallery,
                      DistanceMetric metric, const std::vector<double>& eigenvalues) {
    switch (metric) {
    case DistanceMetric::Cosine: {
        const double dot = query.dot(gallery);
        const double nq = cv::norm(query);
        const double ng = cv::norm(gallery);
        if (nq < 1e-12 || ng < 1e-12) return 1.0;
        return 1.0 - dot / (nq * ng);
    }
    case DistanceMetric::Mahalanobis: {
        double sum = 0.0;
        for (int k = 0; k < query.cols; ++k) {
            const double lambda = (k < static_cast<int>(eigenvalues.size()) &&
                                   eigenvalues[static_cast<size_t>(k)] > 1e-9)
                                      ? eigenvalues[static_cast<size_t>(k)]
                                      : 1e-9;
            const double d = query.at<float>(0, k) - gallery.at<float>(0, k);
            sum += d * d / lambda;
        }
        return std::sqrt(sum);
    }
    case DistanceMetric::Euclidean:
    default: {
        double sum = 0.0;
        for (int k = 0; k < query.cols; ++k) {
            const double d = query.at<float>(0, k) - gallery.at<float>(0, k);
            sum += d * d;
        }
        return std::sqrt(sum);
    }
    }
}

} // namespace

cv::Mat EigenfaceRecognizer::preprocessForModel(const cv::Mat& face) const {
    if (!m_model.valid) return cv::Mat();
    return DatasetLoader::preprocess(face, m_model.width, m_model.height, m_equalize);
}

bool EigenfaceRecognizer::train(const FaceDataset& dataset, int numComponents,
                                std::string& error, const LogFn& log) {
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

    // 1. Flatten every training face into a row vector (N x P).
    cv::Mat X(n, pixels, CV_32F);
    for (int i = 0; i < n; ++i) {
        cv::Mat prepared = DatasetLoader::preprocess(dataset.trainImages[static_cast<size_t>(i)],
                                                     width, height, m_equalize);
        if (prepared.empty()) {
            error = "Could not preprocess a training image.";
            return false;
        }
        cv::Mat vector;
        prepared.reshape(1, 1).convertTo(vector, CV_32F);
        vector.copyTo(X.row(i));
    }

    // 2. Mean face.
    cv::Mat meanFace = cv::Mat::zeros(1, pixels, CV_32F);
    for (int i = 0; i < n; ++i) meanFace += X.row(i);
    meanFace /= static_cast<float>(n);

    // 3. A = X - mean, then C = A * A^T (N x N, small).
    cv::Mat A = X.clone();
    for (int i = 0; i < n; ++i) A.row(i) -= meanFace;
    cv::Mat covariance = A * A.t();
    covariance /= static_cast<float>(std::max(1, n - 1));

    // Eigen decomposition of the symmetric matrix through SVD.
    cv::SVD svd(covariance, cv::SVD::FULL_UV);
    const cv::Mat& singular = svd.w; // N x 1, descending
    const cv::Mat& U = svd.u;        // N x N; columns are eigenvectors

    int K = std::max(1, std::min(numComponents, n - 1));
    K = std::min(K, U.cols);

    // 4. Eigenfaces in image space: U_k^T * A.
    cv::Mat eigenfaces = U.colRange(0, K).t() * A; // K x P
    for (int k = 0; k < K; ++k) {
        const double len = cv::norm(eigenfaces.row(k));
        if (len > 1e-9) eigenfaces.row(k) /= static_cast<float>(len);
    }

    // 5. Gallery weights.
    cv::Mat weights = A * eigenfaces.t(); // N x K

    double totalVariance = 0.0;
    double keptVariance = 0.0;
    for (int i = 0; i < singular.rows; ++i) {
        const double value = singular.at<float>(i, 0);
        totalVariance += value * value;
        if (i < K) keptVariance += value * value;
    }

    m_model.meanFace = meanFace;
    m_model.eigenfaces = eigenfaces;
    m_model.trainWeights = weights;
    m_model.trainLabels = dataset.trainLabels;
    m_model.eigenvalues.clear();
    for (int i = 0; i < singular.rows; ++i)
        m_model.eigenvalues.push_back(singular.at<float>(i, 0));
    m_model.numComponents = K;
    m_model.width = width;
    m_model.height = height;
    m_model.varianceKept = totalVariance > 0.0 ? keptVariance / totalVariance : 0.0;
    m_model.valid = true;

    if (log) {
        std::ostringstream os;
        os << "PCA trained: " << n << " samples, " << pixels << " pixels, K=" << K
           << ", variance kept=" << (m_model.varianceKept * 100.0) << "%";
        log(os.str());
    }
    return true;
}

RecognitionResult EigenfaceRecognizer::recognize(const cv::Mat& faceImage) const {
    RecognitionResult result;
    const auto start = std::chrono::steady_clock::now();
    auto finish = [&result, &start]() {
        const auto end = std::chrono::steady_clock::now();
        result.computationTimeMs =
            std::chrono::duration<double, std::milli>(end - start).count();
    };

    if (!m_model.valid || faceImage.empty() || m_model.trainWeights.rows < 1) {
        finish();
        return result;
    }

    cv::Mat prepared = preprocessForModel(faceImage);
    if (prepared.empty()) {
        finish();
        return result;
    }

    cv::Mat vector;
    prepared.reshape(1, 1).convertTo(vector, CV_32F);
    vector -= m_model.meanFace;
    cv::Mat query = vector * m_model.eigenfaces.t(); // 1 x K

    double best = std::numeric_limits<double>::max();
    double second = std::numeric_limits<double>::max();
    int bestIndex = 0;

    result.allDistances.reserve(static_cast<size_t>(m_model.trainWeights.rows));
    for (int i = 0; i < m_model.trainWeights.rows; ++i) {
        const double distance = sampleDistance(query, m_model.trainWeights.row(i),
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
    result.secondBestDistance = (second == std::numeric_limits<double>::max()) ? best : second;
    result.predictedLabel = bestIndex < static_cast<int>(m_model.trainLabels.size())
                                ? m_model.trainLabels[static_cast<size_t>(bestIndex)]
                                : -1;
    finish();
    return result;
}

cv::Mat EigenfaceRecognizer::toDisplayImage(const cv::Mat& vector, int width, int height) {
    if (vector.empty() || width <= 0 || height <= 0) return cv::Mat();
    cv::Mat row = vector.reshape(1, 1).clone();
    row.convertTo(row, CV_32F);

    double minValue = 0.0;
    double maxValue = 0.0;
    cv::minMaxLoc(row, &minValue, &maxValue);
    cv::Mat display;
    if (maxValue - minValue < 1e-9) {
        display = cv::Mat::zeros(height, width, CV_8U);
    } else {
        row.convertTo(display, CV_8U, 255.0 / (maxValue - minValue), -minValue * 255.0 / (maxValue - minValue));
    }
    return display.reshape(1, height);
}

} // namespace fr
