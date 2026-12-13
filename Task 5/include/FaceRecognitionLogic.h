#pragma once

#include "DataStructures.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fr {

using LogFn = std::function<void(const std::string&)>;

// ---------------------------------------------------------------- Stage 1
// Dataset parsing, train/test split and preprocessing.
class DatasetLoader {
public:
    using Config = DatasetConfig;

    // Reads subject folders (e.g. "s1/1.pgm", "subject01/... or a flat
    // "id_name.jpg" folder), splits each subject and preprocesses the images.
    // Returns false and fills error on failure.
    static bool load(const std::string& rootPath,
                     const Config& config,
                     FaceDataset& out,
                     std::string& error,
                     const LogFn& log = nullptr);

    // Grayscale -> resize to width x height -> optional histogram equalization.
    static GrayImage preprocess(const GrayImage& src, int width, int height, bool equalize);

    // Reads the original file behind a dataset entry. Detection runs on this
    // full-resolution image (stable face boxes) instead of the small
    // preprocessed copy; falls back to that copy when the file is unreadable.
    static Image loadOriginal(const std::string& path, const GrayImage& fallback);
};

// ---------------------------------------------------------------- Stage 2
// Haar cascade face detection for color and grayscale images.
class FaceDetector {
public:
    FaceDetector();
    ~FaceDetector();
    FaceDetector(const FaceDetector&) = delete;
    FaceDetector& operator=(const FaceDetector&) = delete;

    bool loadCascade(const std::string& xmlPath, std::string& error);
    bool isReady() const { return m_ready; }
    const std::string& cascadePath() const { return m_path; }

    void setMinNeighbors(int value) { m_minNeighbors = value; }
    void setScaleFactor(double value) { m_scaleFactor = value; }

    // targetWidth/targetHeight: size of each returned ROI.
    DetectionResult detect(const ImageData& input, int targetWidth, int targetHeight);

    // Draws the boxes on a copy of the image.
    static Image drawDetections(const Image& source, const DetectionResult& result);

    // Best guess for the cascade file on this machine.
    static std::string defaultCascadePath();

private:
    struct CascadeData;
    struct Integral;
    bool classify(const Integral& integral, int x, int y, int winWidth, int winHeight) const;
    void scan(const GrayImage& image, std::vector<Rect>& found) const;
    void scanBand(const Integral& integral, int yStart, int yEnd,
                  std::vector<Rect>& found) const;

    std::unique_ptr<CascadeData> m_cascade;
    std::string m_path;
    bool m_ready = false;
    double m_scaleFactor = 1.1;
    int m_minNeighbors = 3;
    int m_minFaceSize = 20;
};

// ---------------------------------------------------------------- Stage 3
// PCA / Eigenfaces with the A^T A trick and an own Jacobi eigensolver.
class EigenfaceRecognizer {
public:
    // detector (optional): when it is ready, every training image goes through
    // the same detect -> crop -> resize step that the evaluation applies to the
    // test images, so training and test faces share one pixel framing.
    bool train(const FaceDataset& dataset, int numComponents, std::string& error,
               const LogFn& log = nullptr, FaceDetector* detector = nullptr);

    // Accepts any color or grayscale face crop; preprocesses it like training.
    RecognitionResult recognize(const GrayImage& faceImage) const;

    const EigenModel& model() const { return m_model; }
    bool isTrained() const { return m_model.valid; }
    void setDistanceMetric(DistanceMetric metric) { m_metric = metric; }
    DistanceMetric distanceMetric() const { return m_metric; }

    // P float values -> 8-bit image for display (contrast stretched).
    static GrayImage toDisplayImage(const std::vector<float>& vector, int width, int height);

private:
    GrayImage preprocessForModel(const GrayImage& face) const;

    EigenModel m_model;
    DistanceMetric m_metric = DistanceMetric::Euclidean;
    bool m_equalize = true;
};

// ---------------------------------------------------------------- Stage 4
// Batch evaluation, threshold sweep, ROC and metrics.
class PerformanceEvaluator {
public:
    struct Options {
        bool useDetection = false; // run Stage 2 on every test image first
        int maxThresholdSteps = 300;
    };

    static EvaluationReport evaluate(const FaceDataset& dataset,
                                     const EigenfaceRecognizer& recognizer,
                                     FaceDetector* detector,
                                     const Options& options,
                                     const LogFn& log = nullptr);

    static double computeAuc(const std::vector<RocPoint>& roc);
};

} // namespace fr
