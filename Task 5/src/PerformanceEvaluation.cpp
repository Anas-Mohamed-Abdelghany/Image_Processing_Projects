#include "FaceRecognitionLogic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>

namespace fr {
namespace {

struct Sample {
    bool genuine = false;
    bool correct = false;
    double score = 0.0;
    int trueLabel = -1;
    int predicted = -1;
};

void countAtThreshold(const std::vector<Sample>& samples, double threshold,
                      int& tp, int& fp, int& tn, int& fn) {
    tp = fp = tn = fn = 0;
    for (const Sample& sample : samples) {
        const bool accepted = sample.score <= threshold;
        if (sample.genuine) {
            if (accepted && sample.correct)
                ++tp;
            else
                ++fn;
        } else {
            if (accepted)
                ++fp;
            else
                ++tn;
        }
    }
}

} // namespace

double PerformanceEvaluator::computeAuc(const std::vector<RocPoint>& roc) {
    if (roc.size() < 2) return 0.0;
    std::vector<RocPoint> sorted = roc;
    std::sort(sorted.begin(), sorted.end(), [](const RocPoint& a, const RocPoint& b) {
        if (a.fpr != b.fpr) return a.fpr < b.fpr;
        return a.tpr < b.tpr;
    });

    double area = 0.0;
    for (size_t i = 1; i < sorted.size(); ++i) {
        const double dx = sorted[i].fpr - sorted[i - 1].fpr;
        const double height = (sorted[i].tpr + sorted[i - 1].tpr) * 0.5;
        area += dx * height;
    }
    return std::max(0.0, std::min(1.0, area));
}

EvaluationReport PerformanceEvaluator::evaluate(const FaceDataset& dataset,
                                                const EigenfaceRecognizer& recognizer,
                                                FaceDetector* detector,
                                                const Options& options,
                                                const LogFn& log) {
    EvaluationReport report;
    if (!recognizer.isTrained() || dataset.testImages.empty()) {
        if (log) log("Evaluation needs a trained PCA model and test images.");
        return report;
    }

    const EigenModel& model = recognizer.model();
    std::vector<Sample> samples;
    samples.reserve(dataset.testImages.size());

    double detectionMsSum = 0.0;
    int detectionCount = 0;
    int detectionMisses = 0;
    double recognitionMsSum = 0.0;

    for (size_t i = 0; i < dataset.testImages.size(); ++i) {
        GrayImage face = dataset.testImages[i];
        if (options.useDetection && detector != nullptr && detector->isReady()) {
            // Detect on the original file, exactly like training does.
            const Image source =
                DatasetLoader::loadOriginal(dataset.testPaths[i], face);
            DetectionResult detection =
                detector->detect(ImageData{source, dataset.testPaths[i]},
                                 model.width, model.height);
            detectionMsSum += detection.computationTimeMs;
            ++detectionCount;
            if (detection.usedFallback) ++detectionMisses;
            if (!detection.faceRois.empty()) face = detection.faceRois.front();
        }

        RecognitionResult recognition = recognizer.recognize(face);
        recognitionMsSum += recognition.computationTimeMs;

        Sample sample;
        sample.trueLabel = dataset.testLabels[i];
        sample.predicted = recognition.predictedLabel;
        sample.score = recognition.minDistance;
        sample.genuine = sample.trueLabel >= 0;
        sample.correct = sample.genuine && sample.predicted == sample.trueLabel;
        samples.push_back(sample);

        report.trueLabels.push_back(sample.trueLabel);
        report.predictedLabels.push_back(sample.predicted);
        report.scores.push_back(sample.score);
        report.testFaces.push_back(face);

        if (log && (i % 100 == 0))
            log("Matching test images: " + std::to_string(i + 1) + "/" +
                std::to_string(dataset.testImages.size()));
    }

    EvaluationMetrics& metrics = report.metrics;
    metrics.testCount = static_cast<int>(samples.size());
    for (const Sample& sample : samples) {
        if (sample.genuine)
            ++metrics.genuineCount;
        else
            ++metrics.impostorCount;
    }
    metrics.avgRecognitionTimeMs = samples.empty() ? 0.0 : recognitionMsSum / samples.size();
    metrics.avgDetectionTimeMs = detectionCount > 0 ? detectionMsSum / detectionCount : 0.0;

    double minScore = std::numeric_limits<double>::max();
    double maxScore = std::numeric_limits<double>::lowest();
    for (const Sample& sample : samples) {
        minScore = std::min(minScore, sample.score);
        maxScore = std::max(maxScore, sample.score);
    }
    if (samples.empty()) {
        minScore = 0.0;
        maxScore = 1.0;
    }

    // Threshold sweep over the observed distance range.
    const int steps = std::max(10, options.maxThresholdSteps);
    const double span = std::max(maxScore - minScore, 1e-9);
    std::vector<RocPoint> roc;
    roc.reserve(static_cast<size_t>(steps) + 2);
    roc.push_back({std::max(0.0, minScore - span * 0.001), 0.0, 0.0});

    double bestAccuracy = -1.0;
    double bestThreshold = minScore;
    int bestTp = 0, bestFp = 0, bestTn = 0, bestFn = 0;
    double bestBalance = std::numeric_limits<double>::max();
    double eerThreshold = minScore;
    bool eerFound = false;

    for (int step = 0; step <= steps; ++step) {
        const double threshold = minScore + span * static_cast<double>(step) / steps;
        int tp = 0, fp = 0, tn = 0, fn = 0;
        countAtThreshold(samples, threshold, tp, fp, tn, fn);

        const double tpr = (tp + fn) > 0 ? static_cast<double>(tp) / (tp + fn) : 0.0;
        const double fpr = (fp + tn) > 0 ? static_cast<double>(fp) / (fp + tn) : 0.0;
        roc.push_back({threshold, tpr, fpr});

        const double accuracy = samples.empty()
                                    ? 0.0
                                    : static_cast<double>(tp + tn) / samples.size();
        if (accuracy > bestAccuracy + 1e-12) {
            bestAccuracy = accuracy;
            bestThreshold = threshold;
            bestTp = tp;
            bestFp = fp;
            bestTn = tn;
            bestFn = fn;
        }

        // EER: the point where FAR equals FRR, that is TPR + FPR crosses 1.
        if (!eerFound && roc.size() >= 2) {
            const RocPoint& previous = roc[roc.size() - 2];
            const double previousSum = previous.tpr + previous.fpr;
            const double currentSum = tpr + fpr;
            if (previousSum >= 1.0 && currentSum < 1.0) {
                const double denominator = currentSum - previousSum;
                const double ratio = denominator < -1e-12
                                         ? (1.0 - previousSum) / denominator
                                         : 0.0;
                const double crossingTpr = previous.tpr + ratio * (tpr - previous.tpr);
                const double crossingFpr = previous.fpr + ratio * (fpr - previous.fpr);
                metrics.eer = (crossingFpr + (1.0 - crossingTpr)) * 0.5;
                eerThreshold = previous.threshold + ratio * (threshold - previous.threshold);
                eerFound = true;
            }
        }
        // Fallback for curves that never cross FAR = FRR: the closest point.
        const double balance = std::fabs(fpr - (1.0 - tpr));
        if (balance < bestBalance) {
            bestBalance = balance;
            if (!eerFound) {
                metrics.eer = (fpr + (1.0 - tpr)) * 0.5;
                eerThreshold = threshold;
            }
        }
    }

    // Close the curve for a correct area under the ROC curve.
    roc.push_back({maxScore + span * 0.001, 1.0, 1.0});
    report.rocCurve = roc;

    // Use the "best accuracy" point as the operating threshold.
    if (bestAccuracy < 0.0) {
        int tp = 0, fp = 0, tn = 0, fn = 0;
        countAtThreshold(samples, bestThreshold, tp, fp, tn, fn);
        bestTp = tp;
        bestFp = fp;
        bestTn = tn;
        bestFn = fn;
        bestAccuracy = samples.empty()
                           ? 0.0
                           : static_cast<double>(tp + tn) / samples.size();
    }

    metrics.threshold = bestThreshold;
    metrics.tp = bestTp;
    metrics.fp = bestFp;
    metrics.tn = bestTn;
    metrics.fn = bestFn;
    metrics.accuracy = bestAccuracy;
    metrics.tpr = (bestTp + bestFn) > 0
                      ? static_cast<double>(bestTp) / (bestTp + bestFn)
                      : 0.0;
    metrics.fpr = (bestFp + bestTn) > 0
                      ? static_cast<double>(bestFp) / (bestFp + bestTn)
                      : 0.0;
    metrics.specificity = 1.0 - metrics.fpr;
    metrics.recall = metrics.tpr;
    metrics.precision = (bestTp + bestFp) > 0
                            ? static_cast<double>(bestTp) / (bestTp + bestFp)
                            : 0.0;
    metrics.f1 = (metrics.precision + metrics.recall) > 0.0
                     ? 2.0 * metrics.precision * metrics.recall /
                           (metrics.precision + metrics.recall)
                     : 0.0;
    metrics.auc = computeAuc(roc);
    metrics.eerThreshold = eerThreshold;

    if (log) {
        // Framing and split problems make the numbers meaningless, so say so.
        if (options.useDetection && !model.usedDetection)
            log("WARNING: test images are cropped to detected faces but PCA was trained "
                "on full frames. Enable face detection on the Eigenfaces page and "
                "retrain so both stages share the same framing.");
        if (!options.useDetection && model.usedDetection)
            log("WARNING: PCA was trained on detected face crops but this evaluation "
                "matches full frames. Enable detection on both stages and retrain.");
        if (metrics.impostorCount == 0)
            log("WARNING: the test set contains no impostor (unknown) subjects, so FP "
                "and TN are always 0 and the ROC curve degenerates into a line. Raise "
                "'Impostor subjects' on the Dataset page and reload.");
        if (metrics.genuineCount == 0)
            log("WARNING: the test set contains no genuine samples; accuracy, EER and "
                "the ROC curve are not meaningful.");
        if (detectionCount > 0) {
            std::ostringstream detect;
            detect << "Face detection: "
                   << (detectionCount - detectionMisses) << "/" << detectionCount
                   << " test images produced a face box, " << detectionMisses
                   << " fell back to the whole frame.";
            log(detect.str());
        }

        std::ostringstream os;
        os << "Evaluation: " << metrics.testCount << " test images ("
           << metrics.genuineCount << " genuine, " << metrics.impostorCount
           << " impostor). Accuracy=" << metrics.accuracy * 100.0
           << "%, AUC=" << metrics.auc << ", EER=" << metrics.eer * 100.0 << "%";
        log(os.str());
    }
    return report;
}

} // namespace fr
