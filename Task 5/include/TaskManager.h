#pragma once

#include "DataStructures.h"
#include "FaceRecognitionLogic.h"

#include <QMainWindow>
#include <QWidget>

#include <vector>

class QCheckBox;
class QComboBox;
class QGridLayout;
class QLabel;
class QLineEdit;
class QListWidget;
class QPlainTextEdit;
class QPushButton;
class QSpinBox;
class QStackedWidget;
class QFrame;
class QLayout;

// Simple QPainter ROC plot (Person 4).
class RocPlotWidget : public QWidget {
public:
    explicit RocPlotWidget(QWidget* parent = nullptr);

    void setCurve(const std::vector<fr::RocPoint>& roc, double auc);
    void clearCurve();

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    std::vector<fr::RocPoint> m_roc;
    double m_auc = 0.0;
};

// Qt sidebar UI that connects the four pipeline stages.
class TaskManager : public QMainWindow {
    Q_OBJECT

public:
    explicit TaskManager(QWidget* parent = nullptr);
    ~TaskManager() override = default;

private slots:
    void browseDataset();
    void loadDataset();
    void openImage();
    void runDetection();
    void trainPca();
    void runEvaluation();
    void recognizeCurrentImage();

private:
    QWidget* createDatasetPage();
    QWidget* createDetectionPage();
    QWidget* createPcaPage();
    QWidget* createEvaluationPage();

    void log(const QString& message);
    void showImage(QLabel* label, const fr::Image& image, int maxSide = 420);
    void clearLayout(QLayout* layout);
    void refreshDatasetPreview();
    void refreshEigenfaceGrid();
    void showMetrics(const fr::EvaluationReport& report);
    QString labelName(int label) const;

    // Pipeline state
    fr::FaceDataset m_dataset;
    fr::DatasetConfig m_config;
    fr::FaceDetector m_detector;
    fr::EigenfaceRecognizer m_recognizer;
    fr::EvaluationReport m_report;
    fr::DetectionResult m_lastDetection;
    fr::Image m_currentImage;
    fr::Image m_currentDetectionCanvas;

    // Widgets
    QListWidget* m_nav = nullptr;
    QStackedWidget* m_pages = nullptr;
    QPlainTextEdit* m_log = nullptr;

    QLineEdit* m_datasetPath = nullptr;
    QSpinBox* m_trainPercent = nullptr;
    QSpinBox* m_impostors = nullptr;
    QSpinBox* m_imageSize = nullptr;
    QComboBox* m_datasetLayoutMode = nullptr;
    QLabel* m_datasetSummary = nullptr;
    QGridLayout* m_datasetGrid = nullptr;

    QLabel* m_detectionView = nullptr;
    QLabel* m_detectionInfo = nullptr;
    QCheckBox* m_detectionGray = nullptr;
    QLabel* m_recognitionResult = nullptr;

    QSpinBox* m_componentCount = nullptr;
    QLabel* m_pcaInfo = nullptr;
    QLabel* m_meanFaceView = nullptr;
    QGridLayout* m_eigenGrid = nullptr;

    QCheckBox* m_detectTrainingFaces = nullptr;
    QCheckBox* m_useDetectionInEval = nullptr;
    QLabel* m_metricsDetail = nullptr;
    RocPlotWidget* m_rocPlot = nullptr;
    QLabel* m_headerChip = nullptr;
    QLabel* m_statAccuracy = nullptr;
    QLabel* m_statAuc = nullptr;
    QLabel* m_statEer = nullptr;
    QLabel* m_statF1 = nullptr;
};
