#pragma once

#include "ImageOps.h"

#include <string>
#include <vector>

namespace fr {

// One raw input image (color or grayscale) with a name for display / logging.
struct ImageData {
    Image image;
    std::string name;
};

// Stage 1 output: the split, preprocessed face dataset.
struct FaceDataset {
    std::vector<GrayImage> trainImages; // grayscale, fixed size
    std::vector<int> trainLabels;       // index into labelNames
    std::vector<GrayImage> testImages;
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

// Stage 2 output.
struct DetectionResult {
    std::vector<Rect> faceBoxes;    // in coordinates of the input image
    std::vector<GrayImage> faceRois; // cropped, resized to the target size
    double computationTimeMs = 0.0;
    bool usedFallback = false;      // true when no face was found and the whole image was used
};

// Stage 3 output: the trained PCA subspace.
struct EigenModel {
    std::vector<float> meanFace;     // P values
    std::vector<float> eigenfaces;   // K rows of P values (rows are orthonormal)
    std::vector<float> trainWeights; // N rows of K values (gallery)
    std::vector<int> trainLabels;
    std::vector<double> eigenvalues; // descending
    int numComponents = 0;
    int width = 0;
    int height = 0;
    double varianceKept = 0.0;
    bool usedDetection = false; // true when training images were face-detected first
    bool valid = false;

    const float* eigenface(int k) const {
        return eigenfaces.data() + static_cast<size_t>(k) * width * height;
    }
    const float* weight(int i) const {
        return trainWeights.data() + static_cast<size_t>(i) * numComponents;
    }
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

// Stage 4 output.
struct EvaluationMetrics {
    int testCount = 0;
    int genuineCount = 0;  // test images of known subjects
    int impostorCount = 0; // test images of held-out subjects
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
    std::vector<GrayImage> testFaces;
};

// Stage 1 configuration.
struct DatasetConfig {
    int width = 100;
    int height = 100;
    int trainPercent = 35; // share of each subject's images used for training
    int impostorSubjects = 0;
    bool equalizeHistogram = true;
    unsigned int seed = 42u;
};

} // namespace fr
