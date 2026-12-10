#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace fr {

// One raw input image (color or grayscale) with a name for display / logging.
struct ImageData {
    cv::Mat image;
    std::string name;
};

// Person 1 output: the split, preprocessed face dataset.
struct FaceDataset {
    std::vector<cv::Mat> trainImages;   // grayscale, fixed size
    std::vector<int> trainLabels;       // index into labelNames
    std::vector<cv::Mat> testImages;
    std::vector<int> testLabels;        // -1 means "not a known subject" (impostor)
    std::vector<std::string> labelNames;
    std::vector<std::string> trainPaths;
    std::vector<std::string> testPaths;
    std::string rootPath;
    int width = 0;
    int height = 0;
    int knownSubjectCount = 0;
    int impostorSubjectCount = 0;

    bool empty() const { return trainImages.empty() || testImages.empty(); }
};

// Person 2 output.
struct DetectionResult {
    std::vector<cv::Rect> faceBoxes;   // in coordinates of the input image
    std::vector<cv::Mat> faceRois;     // cropped, resized to the target size
    double computationTimeMs = 0.0;
    bool usedFallback = false;         // true when no face was found and the whole image was used
};

// Person 3 output: the trained PCA subspace.
struct EigenModel {
    cv::Mat meanFace;      // 1 x P, CV_32F
    cv::Mat eigenfaces;    // K x P, CV_32F (rows are orthonormal)
    cv::Mat trainWeights;  // N x K, CV_32F (gallery)
    std::vector<int> trainLabels;
    std::vector<double> eigenvalues;
    int numComponents = 0;
    int width = 0;
    int height = 0;
    double varianceKept = 0.0;
    bool valid = false;
};

enum class DistanceMetric {
    Euclidean,
    Cosine,
    Mahalanobis
};

struct RecognitionResult {
    int predictedLabel = -1;
    double minDistance = 0.0;
    double secondBestDistance = 0.0;
    std::vector<double> allDistances; // distance to every training sample
    double computationTimeMs = 0.0;
};

struct RocPoint {
    double threshold = 0.0;
    double tpr = 0.0; // sensitivity
    double fpr = 0.0; // 1 - specificity
};

// Person 4 output.
struct EvaluationMetrics {
    int testCount = 0;
    int genuineCount = 0;   // test images of known subjects
    int impostorCount = 0;  // test images of held-out subjects
    int tp = 0;
    int fp = 0;
    int tn = 0;
    int fn = 0;
    double tpr = 0.0;
    double fpr = 0.0;
    double specificity = 0.0;
    double accuracy = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double f1 = 0.0;
    double auc = 0.0;
    double eer = 0.0;
    double eerThreshold = 0.0;
    double threshold = 0.0; // operating point with the best accuracy
    double avgRecognitionTimeMs = 0.0;
    double avgDetectionTimeMs = 0.0;
};

struct EvaluationReport {
    EvaluationMetrics metrics;
    std::vector<RocPoint> rocCurve;
    std::vector<int> trueLabels;
    std::vector<int> predictedLabels;
    std::vector<double> scores; // min distance per test image (lower = closer)
    std::vector<cv::Mat> testFaces;
};

// Person 1 configuration.
struct DatasetConfig {
    int width = 100;
    int height = 100;
    int trainPerSubject = 5;
    int impostorSubjects = 0;
    bool equalizeHistogram = true;
    unsigned int seed = 42u;
};

} // namespace fr
