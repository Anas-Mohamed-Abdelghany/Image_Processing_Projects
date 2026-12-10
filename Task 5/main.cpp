#include "FaceRecognitionLogic.h"
#include "TaskManager.h"

#include <opencv2/imgproc.hpp>

#include <QApplication>
#include <QStringList>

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
int runSelfTest(const std::string& datasetDir, int components) {
    fr::DatasetConfig config;
    config.trainPerSubject = 5;
    config.impostorSubjects = 2;
    config.width = 100;
    config.height = 100;

    fr::FaceDataset dataset;
    std::string error;
    if (!fr::DatasetLoader::load(datasetDir, config, dataset, error,
                                 [](const std::string& text) {
                                     std::printf("[dataset] %s\n", text.c_str());
                                 })) {
        std::printf("SELFTEST FAILED: %s\n", error.c_str());
        return 1;
    }

    fr::EigenfaceRecognizer recognizer;
    if (!recognizer.train(dataset, components, error,
                          [](const std::string& text) {
                              std::printf("[pca] %s\n", text.c_str());
                          })) {
        std::printf("SELFTEST FAILED: %s\n", error.c_str());
        return 1;
    }

    fr::FaceDetector detector;
    std::string cascade = fr::FaceDetector::defaultCascadePath();
    const bool cascadeOk = detector.loadCascade(cascade, error);
    std::printf("[detect] cascade: %s (%s)\n", cascade.c_str(),
                cascadeOk ? "loaded" : error.c_str());

    fr::PerformanceEvaluator::Options options;
    options.useDetection = false;
    fr::EvaluationReport report = fr::PerformanceEvaluator::evaluate(
        dataset, recognizer, &detector, options,
        [](const std::string& text) { std::printf("[eval] %s\n", text.c_str()); });
    printMetrics(report);

    if (!report.rocCurve.empty()) {
        std::printf("ROC points     : %zu, first (%.2f, %.2f), last (%.2f, %.2f)\n",
                    report.rocCurve.size(), report.rocCurve.front().fpr,
                    report.rocCurve.front().tpr, report.rocCurve.back().fpr,
                    report.rocCurve.back().tpr);
    }

    // Detection stage on a real test image (boxes may be 0 for unnatural input).
    if (cascadeOk && !dataset.testImages.empty()) {
        cv::Mat color;
        cv::cvtColor(dataset.testImages.front(), color, cv::COLOR_GRAY2BGR);
        fr::DetectionResult detection =
            detector.detect(fr::ImageData{color, "selftest"}, dataset.width, dataset.height);
        std::printf("[detect] boxes=%zu time=%.3f ms fallback=%s\n",
                    detection.faceBoxes.size(), detection.computationTimeMs,
                    detection.usedFallback ? "yes" : "no");
    }

    fr::RecognitionResult single =
        recognizer.recognize(dataset.testImages.front());
    std::printf("Single test    : true=%d predicted=%d distance=%.3f in %.3f ms\n",
                dataset.testLabels.front(), single.predictedLabel, single.minDistance,
                single.computationTimeMs);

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
        return runSelfTest(args.at(2).toStdString(), components);
    }

    TaskManager window;
    window.show();
    return app.exec();
}
