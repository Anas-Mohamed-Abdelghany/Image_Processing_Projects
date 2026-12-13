#include "FaceRecognitionLogic.h"
#include "ImageOps.h"
#include "TaskManager.h"

#include <QApplication>
#include <QStringList>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>

namespace {

void printMetrics(const fr::EvaluationReport& report) {
    const fr::EvaluationMetrics& m = report.metrics;
    std::printf("Dataset        : %d test images (%d genuine, %d impostor)\n",
                m.testCount, m.genuineCount, m.impostorCount);
    std::printf("TP/FP/TN/FN    : %d / %d / %d / %d\n", m.tp, m.fp, m.tn, m.fn);
    std::printf("Accuracy       : %.2f %%\n", m.accuracy * 100.0);
    std::printf("Precision      : %.2f %%\n", m.precision * 100.0);
    std::printf("Recall         : %.2f %%\n", m.recall * 100.0);
    std::printf("F1             : %.2f %%\n", m.f1 * 100.0);
    std::printf("AUC            : %.4f\n", m.auc);
    std::printf("EER            : %.2f %%\n", m.eer * 100.0);
    std::printf("Threshold      : %.3f (EER %.3f)\n", m.threshold, m.eerThreshold);
    std::printf("Avg times      : recognition %.3f ms, detection %.3f ms\n",
                m.avgRecognitionTimeMs, m.avgDetectionTimeMs);
}

// Headless run of all four stages, used to check the pipeline without the GUI.
int runSelfTest(const std::string& datasetDir, int components, int trainPercent,
                int impostorSubjects, int faceSize, bool detect) {
    const auto started = std::chrono::steady_clock::now();
    auto elapsed = [&started]() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                         started)
            .count();
    };
    fr::DatasetConfig config;
    config.trainPercent = trainPercent;
    config.impostorSubjects = impostorSubjects;
    config.width = faceSize;
    config.height = faceSize;

    fr::FaceDataset dataset;
    std::string error;
    if (!fr::DatasetLoader::load(datasetDir, config, dataset, error,
                                 [](const std::string& text) {
                                     std::printf("[dataset] %s\n", text.c_str());
                                 })) {
        std::printf("SELFTEST FAILED: %s\n", error.c_str());
        return 1;
    }

    fr::FaceDetector detector;
    std::string cascade = fr::FaceDetector::defaultCascadePath();
    const bool cascadeOk = detector.loadCascade(cascade, error);
    std::printf("[detect] cascade: %s (%s)\n", cascade.c_str(),
                cascadeOk ? "loaded" : error.c_str());

    const double loadedMs = elapsed();

    fr::EigenfaceRecognizer recognizer;
    if (!recognizer.train(dataset, components, error,
                          [](const std::string& text) {
                              std::printf("[pca] %s\n", text.c_str());
                          },
                          detect ? &detector : nullptr)) {
        std::printf("SELFTEST FAILED: %s\n", error.c_str());
        return 1;
    }
    const double trainedMs = elapsed() - loadedMs;

    fr::PerformanceEvaluator::Options options;
    options.useDetection = detect;
    fr::EvaluationReport report = fr::PerformanceEvaluator::evaluate(
        dataset, recognizer, &detector, options,
        [](const std::string& text) { std::printf("[eval] %s\n", text.c_str()); });
    printMetrics(report);
    std::printf("Stage times    : load %.0f ms, PCA %.0f ms, evaluation %.0f ms\n",
                loadedMs, trainedMs, elapsed() - loadedMs - trainedMs);

    if (!report.rocCurve.empty()) {
        std::printf("ROC points     : %zu, first (%.2f, %.2f), last (%.2f, %.2f)\n",
                    report.rocCurve.size(), report.rocCurve.front().fpr,
                    report.rocCurve.front().tpr, report.rocCurve.back().fpr,
                    report.rocCurve.back().tpr);
    }

    // Box statistics on real files: crop framing only helps when the boxes are
    // consistent from image to image.
    if (cascadeOk) {
        std::printf("[detect] sample boxes (path, box in original coords):\n");
        const size_t samples = std::min<size_t>(8, dataset.testPaths.size());
        for (size_t i = 0; i < samples; ++i) {
            const fr::Image original =
                fr::DatasetLoader::loadOriginal(dataset.testPaths[i], dataset.testImages[i]);
            const fr::DetectionResult d =
                detector.detect(fr::ImageData{original, dataset.testPaths[i]},
                                dataset.width, dataset.height);
            if (d.faceBoxes.empty()) {
                std::printf("    %s: no box (fallback)\n", dataset.testPaths[i].c_str());
            } else {
                const fr::Rect& b = d.faceBoxes.front();
                std::printf("    %s: %dx%d at (%d,%d) on %dx%d%s\n",
                            dataset.testPaths[i].c_str(), b.width, b.height, b.x, b.y,
                            original.width, original.height,
                            d.usedFallback ? " [fallback]" : "");
            }
        }
    }

    // Detection stage on a real test image (boxes may be 0 for unnatural input).
    if (cascadeOk && !dataset.testImages.empty()) {
        const fr::Image color = fr::toRgb(dataset.testImages.front());
        const fr::DetectionResult detection =
            detector.detect(fr::ImageData{color, "selftest"}, dataset.width, dataset.height);
        std::printf("[detect] boxes=%zu time=%.3f ms fallback=%s\n",
                    detection.faceBoxes.size(), detection.computationTimeMs,
                    detection.usedFallback ? "yes" : "no");
    }

    if (recognizer.isTrained() && !dataset.testImages.empty()) {
        const fr::RecognitionResult single = recognizer.recognize(dataset.testImages.front());
        std::printf("Single test    : true=%d predicted=%d distance=%.3f in %.3f ms\n",
                    dataset.testLabels.front(), single.predictedLabel,
                    single.minDistance, single.computationTimeMs);
    }

    const bool ok = report.metrics.testCount > 0 && recognizer.isTrained();
    std::printf("%s\n", ok ? "SELFTEST OK" : "SELFTEST FAILED");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QApplication::setApplicationName("FaceRecognitionPipeline");

    const QStringList args = app.arguments();
    if (args.size() >= 3 && args.at(1) == "--selftest") {
        const int components = args.size() >= 4 ? args.at(3).toInt() : 50;
        const int trainPercent = args.size() >= 5 ? args.at(4).toInt() : 35;
        const int impostorSubjects = args.size() >= 6 ? args.at(5).toInt() : 2;
        const int faceSize = args.size() >= 7 ? args.at(6).toInt() : 100;
        const bool detect = args.size() >= 8 && args.at(7).toInt() != 0;
        return runSelfTest(args.at(2).toStdString(), components, trainPercent,
                           impostorSubjects, faceSize, detect);
    }

    TaskManager window;
    window.show();
    return app.exec();
}
