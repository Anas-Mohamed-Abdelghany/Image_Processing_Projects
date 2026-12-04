#include "TaskManager.h"
#include "SegmentationLogic.h"
#include <QApplication>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QMessageBox>
#include <QFrame>
#include <QImage>
#include <QKeySequence>
#include <QSize>
#include <QStringList>
#include <functional>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

TaskManager::TaskManager(QWidget *parent)
    : QMainWindow(parent)
{
    setupUI();
}

TaskManager::~TaskManager() = default;

// =========================================================
// UI Construction
// =========================================================

void TaskManager::setupUI()
{
    setWindowTitle("Thresholding & Segmentation Suite");
    resize(1200, 760);
    setMinimumSize(880, 560);

    centralWidget = new QWidget(this);
    centralWidget->setObjectName("root");
    setCentralWidget(centralWidget);

    mainLayout = new QHBoxLayout(centralWidget);
    mainLayout->setContentsMargins(0, 0, 0, 0);
    mainLayout->setSpacing(0);

    setupSidebar();
    setupContent();

    mainLayout->addWidget(sidebar);
    mainLayout->addWidget(contentWidget, 1);

    connect(btnLoadImage, &QPushButton::clicked, this, &TaskManager::onLoadImageClicked);
    connect(btnRun, &QPushButton::clicked, this, &TaskManager::runSelectedTask);
    connect(taskList, &QListWidget::currentRowChanged, this, [this](int row) {
        updateTaskTitle();
        if (row >= 0 && row < paramsStack->count()) {
            paramsStack->setCurrentIndex(row);
        }
        // The colour/grayscale choice only applies to Part B (rows 4-7)
        chkUseColor->setVisible(row >= 4);
    });

    btnLoadImage->setShortcut(QKeySequence("Ctrl+O"));
    btnLoadImage->setToolTip("Open an image (Ctrl+O)");
    btnRun->setShortcut(QKeySequence("Ctrl+Return"));
    btnRun->setToolTip("Run the selected method (Ctrl+Enter)");

    taskList->setCurrentRow(0);
    setTaskControlsEnabled(false);
    applyStyles();
}

void TaskManager::setupSidebar()
{
    sidebar = new QWidget(this);
    sidebar->setObjectName("sidebar");
    sidebar->setFixedWidth(312);

    sidebarLayout = new QVBoxLayout(sidebar);
    sidebarLayout->setContentsMargins(18, 22, 18, 20);
    sidebarLayout->setSpacing(8);

    auto addDivider = [this]() {
        auto *line = new QFrame(sidebar);
        line->setObjectName("divider");
        line->setFixedHeight(1);
        sidebarLayout->addSpacing(4);
        sidebarLayout->addWidget(line);
        sidebarLayout->addSpacing(4);
    };

    QLabel *lblBrand = new QLabel("Segmentation Suite", sidebar);
    lblBrand->setObjectName("brand");
    QLabel *lblSubtitle = new QLabel("Thresholding & Clustering", sidebar);
    lblSubtitle->setObjectName("subtitle");
    sidebarLayout->addWidget(lblBrand);
    sidebarLayout->addWidget(lblSubtitle);

    sidebarLayout->addSpacing(10);

    btnLoadImage = new QPushButton("Load Image...", sidebar);
    btnLoadImage->setObjectName("btnLoad");
    btnLoadImage->setCursor(Qt::PointingHandCursor);
    sidebarLayout->addWidget(btnLoadImage);

    addDivider();

    QLabel *lblSection = new QLabel("METHODS", sidebar);
    lblSection->setObjectName("section");
    sidebarLayout->addWidget(lblSection);

    taskList = new QListWidget(sidebar);
    taskList->setObjectName("taskList");
    taskList->setFocusPolicy(Qt::NoFocus);
    taskList->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    taskList->setUniformItemSizes(true);
    taskList->setCursor(Qt::PointingHandCursor);

    const QStringList tasks = {
        "A1. Optimal Thresholding",
        "A2. Otsu Thresholding",
        "A3. Spectral Thresholding (>2)",
        "A4. Local Thresholding",
        "B1. K-Means Segmentation",
        "B2. Agglomerative Segmentation",
        "B3. Region Growing",
        "B4. Mean Shift Segmentation"
    };
    for (const QString &t : tasks) {
        auto *item = new QListWidgetItem(t);
        item->setSizeHint(QSize(0, 36));
        taskList->addItem(item);
    }
    // Show all eight methods when there is room, and shrink into a scroll area
    // (instead of overflowing the panel) when the window gets short.
    taskList->setMinimumHeight(140);
    taskList->setMaximumHeight(8 * 36 + 16);
    sidebarLayout->addWidget(taskList, 1);

    addDivider();

    QLabel *lblParams = new QLabel("PARAMETERS", sidebar);
    lblParams->setObjectName("section");
    sidebarLayout->addWidget(lblParams);

    setupParametersStack();
    sidebarLayout->addWidget(paramsStack);

    chkUseColor = new QCheckBox("Use Color Image", sidebar);
    chkUseColor->setChecked(true);
    chkUseColor->setCursor(Qt::PointingHandCursor);
    sidebarLayout->addWidget(chkUseColor);

    sidebarLayout->addSpacing(8);

    btnRun = new QPushButton("▶");
    btnRun->setObjectName("btnRun");
    btnRun->setText("▶   Run Method");
    btnRun->setCursor(Qt::PointingHandCursor);
    btnRun->setMinimumHeight(44);
    sidebarLayout->addWidget(btnRun);
}

void TaskManager::setupParametersStack()
{
    paramsStack = new QStackedWidget(sidebar);
    paramsStack->setObjectName("paramsBox");

    auto makePage = [this](const std::function<void(QFormLayout *)> &buildForm) {
        QWidget *page = new QWidget(paramsStack);
        auto *form = new QFormLayout(page);
        form->setContentsMargins(12, 10, 12, 10);
        form->setHorizontalSpacing(12);
        form->setVerticalSpacing(8);
        form->setLabelAlignment(Qt::AlignRight | Qt::AlignVCenter);
        form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        buildForm(form);
        return page;
    };

    auto makeHint = [this](const QString &text) {
        auto *hint = new QLabel(text);
        hint->setObjectName("hint");
        hint->setWordWrap(true);
        return hint;
    };

    // 0: Optimal Thresholding
    dsbOptimalEps = new QDoubleSpinBox();
    dsbOptimalEps->setRange(0.01, 10.0);
    dsbOptimalEps->setSingleStep(0.1);
    dsbOptimalEps->setValue(0.5);
    paramsStack->addWidget(makePage([this](QFormLayout *f) {
        f->addRow("Epsilon:", dsbOptimalEps);
    }));

    // 1: Otsu Thresholding
    paramsStack->addWidget(makePage([this, makeHint](QFormLayout *f) {
        f->addRow(makeHint("Automatic global threshold — no parameters."));
    }));

    // 2: Spectral Thresholding (>2 modes)
    sbSpectralModes = new QSpinBox();
    sbSpectralModes->setRange(3, 8);
    sbSpectralModes->setValue(3);
    paramsStack->addWidget(makePage([this](QFormLayout *f) {
        f->addRow("Modes (>2):", sbSpectralModes);
    }));

    // 3: Local Thresholding
    sbLocalBlockSize = new QSpinBox();
    sbLocalBlockSize->setRange(3, 101);
    sbLocalBlockSize->setSingleStep(2);
    sbLocalBlockSize->setValue(15);
    dsbLocalOffsetC = new QDoubleSpinBox();
    dsbLocalOffsetC->setRange(-50.0, 50.0);
    dsbLocalOffsetC->setValue(5.0);
    paramsStack->addWidget(makePage([this](QFormLayout *f) {
        f->addRow("Window Size:", sbLocalBlockSize);
        f->addRow("Offset C:", dsbLocalOffsetC);
    }));

    // 4: K-Means
    sbKClusters = new QSpinBox();
    sbKClusters->setRange(2, 16);
    sbKClusters->setValue(4);
    sbMaxIter = new QSpinBox();
    sbMaxIter->setRange(10, 500);
    sbMaxIter->setValue(100);
    paramsStack->addWidget(makePage([this](QFormLayout *f) {
        f->addRow("Clusters (K):", sbKClusters);
        f->addRow("Max Iter:", sbMaxIter);
    }));

    // 5: Agglomerative (reads Clusters (K) from the K-Means page)
    paramsStack->addWidget(makePage([this, makeHint](QFormLayout *f) {
        f->addRow(makeHint("Uses Clusters (K) from the K-Means page."));
    }));

    // 6: Region Growing
    dsbRegionThresh = new QDoubleSpinBox();
    dsbRegionThresh->setRange(1.0, 100.0);
    dsbRegionThresh->setValue(15.0);
    sbNumSeeds = new QSpinBox();
    sbNumSeeds->setRange(1, 200);
    sbNumSeeds->setValue(10);
    paramsStack->addWidget(makePage([this](QFormLayout *f) {
        f->addRow("Tolerance:", dsbRegionThresh);
        f->addRow("Seeds:", sbNumSeeds);
    }));

    // 7: Mean Shift
    dsbSpatialBW = new QDoubleSpinBox();
    dsbSpatialBW->setRange(1.0, 100.0);
    dsbSpatialBW->setValue(15.0);
    dsbRangeBW = new QDoubleSpinBox();
    dsbRangeBW->setRange(1.0, 100.0);
    dsbRangeBW->setValue(20.0);
    paramsStack->addWidget(makePage([this](QFormLayout *f) {
        f->addRow("Spatial (hs):", dsbSpatialBW);
        f->addRow("Range (hr):", dsbRangeBW);
    }));
}

void TaskManager::setupContent()
{
    contentWidget = new QWidget(this);
    contentWidget->setObjectName("content");

    contentLayout = new QVBoxLayout(contentWidget);
    contentLayout->setContentsMargins(28, 22, 28, 24);
    contentLayout->setSpacing(16);

    QHBoxLayout *headerLayout = new QHBoxLayout();
    lblTaskTitle = new QLabel("Optimal Thresholding", contentWidget);
    lblTaskTitle->setObjectName("pageTitle");
    lblStatus = new QLabel("Load an image to begin.", contentWidget);
    lblStatus->setObjectName("status");
    lblStatus->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    headerLayout->addWidget(lblTaskTitle, 1);
    headerLayout->addWidget(lblStatus, 0, Qt::AlignVCenter);
    contentLayout->addLayout(headerLayout);

    // Side-by-side Input and Output boxes
    QHBoxLayout *imagesLayout = new QHBoxLayout();
    imagesLayout->setSpacing(16);

    auto makeImageColumn = [this](const QString &caption, QLabel *&boxPtr) {
        QVBoxLayout *col = new QVBoxLayout();
        col->setSpacing(6);
        QLabel *lblCap = new QLabel(caption, contentWidget);
        lblCap->setObjectName("section");
        boxPtr = new QLabel(contentWidget);
        boxPtr->setObjectName("imageBox");
        boxPtr->setAlignment(Qt::AlignCenter);
        boxPtr->setMinimumSize(340, 340);
        boxPtr->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        boxPtr->setText("No image");
        col->addWidget(lblCap);
        col->addWidget(boxPtr, 1);
        return col;
    };

    imagesLayout->addLayout(makeImageColumn("ORIGINAL IMAGE", lblInputBox), 1);
    imagesLayout->addLayout(makeImageColumn("OUTPUT IMAGE", lblOutputBox), 1);
    contentLayout->addLayout(imagesLayout, 1);

    lblResults = new QLabel("No results yet.", contentWidget);
    lblResults->setObjectName("results");
    lblResults->setWordWrap(true);
    contentLayout->addWidget(lblResults);
}

void TaskManager::applyStyles()
{
    setStyleSheet(R"(
        QWidget#root {
            background-color: #161922;
            color: #e8ecf5;
            font-family: "Segoe UI", "Inter", sans-serif;
            font-size: 13px;
        }
        QWidget#content { background-color: #161922; }
        QWidget#sidebar {
            background-color: #10131a;
            border-right: 1px solid #232838;
        }

        QLabel#brand { color: #ffffff; font-size: 18px; font-weight: 700; }
        QLabel#subtitle { color: #737f99; font-size: 12px; }
        QLabel#section {
            color: #7f8ba5;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 1.4px;
        }
        QFrame#divider { background-color: #232838; border: none; }

        QPushButton#btnLoad {
            background-color: #1e2431;
            color: #e8ecf5;
            border: 1px solid #2f3849;
            border-radius: 9px;
            padding: 11px 14px;
            font-weight: 600;
            text-align: left;
        }
        QPushButton#btnLoad:hover { background-color: #262e3f; border-color: #3a455c; }
        QPushButton#btnLoad:pressed { background-color: #1a202b; }

        QListWidget#taskList {
            background-color: #141821;
            border: 1px solid #232838;
            border-radius: 10px;
            outline: none;
            color: #b6c0d4;
            padding: 6px;
        }
        QListWidget#taskList::item {
            padding: 8px 10px;
            margin: 1px 0px;
            border-radius: 7px;
        }
        QListWidget#taskList::item:hover { background-color: #1e2431; color: #ffffff; }
        QListWidget#taskList::item:selected {
            background-color: #4f8cff;
            color: #ffffff;
            font-weight: 600;
        }

        QStackedWidget#paramsBox {
            background-color: #141821;
            border: 1px solid #232838;
            border-radius: 10px;
        }
        QStackedWidget#paramsBox > QWidget { background: transparent; }

        /* Parameter labels are white for readability on the dark panel */
        QStackedWidget#paramsBox QLabel {
            color: #ffffff;
            font-weight: 600;
        }
        QStackedWidget#paramsBox QLabel#hint {
            color: #9aa5bd;
            font-weight: 400;
            font-style: italic;
        }

        QSpinBox, QDoubleSpinBox {
            background-color: #1e2431;
            color: #ffffff;
            border: 1px solid #2f3849;
            border-radius: 6px;
            padding: 5px 8px;
            min-height: 20px;
            selection-background-color: #4f8cff;
            selection-color: #ffffff;
        }
        QSpinBox:focus, QDoubleSpinBox:focus {
            border-color: #4f8cff;
            background-color: #222a3a;
        }
        QSpinBox::up-button, QDoubleSpinBox::up-button {
            subcontrol-origin: border;
            subcontrol-position: top right;
            width: 18px;
            background-color: #262e3f;
            border-left: 1px solid #2f3849;
            border-top-right-radius: 6px;
        }
        QSpinBox::down-button, QDoubleSpinBox::down-button {
            subcontrol-origin: border;
            subcontrol-position: bottom right;
            width: 18px;
            background-color: #262e3f;
            border-left: 1px solid #2f3849;
            border-bottom-right-radius: 6px;
        }
        QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
        QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
            background-color: #313b50;
        }

        QCheckBox { color: #c9d1e0; padding: 4px 0px; spacing: 9px; }
        QCheckBox::indicator {
            width: 16px;
            height: 16px;
            border-radius: 4px;
            border: 1px solid #3a455c;
            background-color: #1e2431;
        }
        QCheckBox::indicator:hover { border-color: #4f8cff; }
        QCheckBox::indicator:checked {
            background-color: #4f8cff;
            border-color: #4f8cff;
        }

        QPushButton#btnRun {
            background-color: #4f8cff;
            color: #ffffff;
            border: none;
            border-radius: 9px;
            padding: 12px 14px;
            font-size: 14px;
            font-weight: 700;
            letter-spacing: 0.3px;
        }
        QPushButton#btnRun:hover { background-color: #5f99ff; }
        QPushButton#btnRun:pressed { background-color: #3f7ef5; }
        QPushButton#btnRun:disabled { background-color: #232a38; color: #5c667c; }

        QLabel#pageTitle { color: #ffffff; font-size: 22px; font-weight: 700; }
        QLabel#status {
            color: #9aa5bd;
            font-size: 12px;
            background-color: #1e2431;
            border: 1px solid #2a3040;
            border-radius: 12px;
            padding: 5px 12px;
        }

        QLabel#imageBox {
            background-color: #0d1015;
            border: 1px dashed #2b3342;
            border-radius: 14px;
            color: #55607a;
            font-size: 12.5px;
        }
        QLabel#results {
            background-color: #141821;
            border: 1px solid #232838;
            border-left: 3px solid #4f8cff;
            border-radius: 10px;
            padding: 12px 16px;
            color: #c9d1e0;
            font-size: 12.5px;
        }

        /* Slim, dark scrollbars instead of the native grey ones */
        QScrollBar:vertical {
            background: transparent;
            width: 9px;
            margin: 2px 0px;
        }
        QScrollBar::handle:vertical {
            background-color: rgba(125, 140, 170, 0.45);
            border-radius: 4px;
            min-height: 32px;
        }
        QScrollBar::handle:vertical:hover { background-color: rgba(150, 166, 198, 0.75); }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0px;
            background: transparent;
        }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
            background: transparent;
        }

        QScrollBar:horizontal {
            background: transparent;
            height: 9px;
            margin: 0px 2px;
        }
        QScrollBar::handle:horizontal {
            background-color: rgba(125, 140, 170, 0.45);
            border-radius: 4px;
            min-width: 32px;
        }
        QScrollBar::handle:horizontal:hover { background-color: rgba(150, 166, 198, 0.75); }
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
            width: 0px;
            background: transparent;
        }
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
            background: transparent;
        }

        QToolTip {
            background-color: #1e2431;
            color: #e8ecf5;
            border: 1px solid #2f3849;
            padding: 4px 8px;
        }
    )");
}

// =========================================================
// Helpers
// =========================================================

void TaskManager::updateTaskTitle()
{
    const int row = taskList->currentRow();
    if (row < 0) return;
    const QString text = taskList->item(row)->text();
    const int dot = text.indexOf('.');
    lblTaskTitle->setText(dot >= 0 ? text.mid(dot + 1).trimmed() : text);
}

void TaskManager::setTaskControlsEnabled(bool enabled)
{
    taskList->setEnabled(enabled);
    btnRun->setEnabled(enabled);
}

void TaskManager::updateStatus(const QString &message) { lblStatus->setText(message); }
void TaskManager::updateResults(const QString &message) { lblResults->setText(message); }

QPixmap TaskManager::matToPixmap(const cv::Mat &mat)
{
    if (mat.empty()) return QPixmap();

    cv::Mat displayMat;
    if (mat.channels() == 1) {
        cv::Mat u8;
        if (mat.depth() != CV_8U) mat.convertTo(u8, CV_8U);
        else u8 = mat;
        return QPixmap::fromImage(
            QImage(u8.data, u8.cols, u8.rows, static_cast<int>(u8.step), QImage::Format_Grayscale8).copy());
    }
    if (mat.channels() == 3) {
        cv::cvtColor(mat, displayMat, cv::COLOR_BGR2RGB);
        return QPixmap::fromImage(
            QImage(displayMat.data, displayMat.cols, displayMat.rows, static_cast<int>(displayMat.step), QImage::Format_RGB888).copy());
    }
    if (mat.channels() == 4) {
        cv::cvtColor(mat, displayMat, cv::COLOR_BGRA2RGBA);
        return QPixmap::fromImage(
            QImage(displayMat.data, displayMat.cols, displayMat.rows, static_cast<int>(displayMat.step), QImage::Format_RGBA8888).copy());
    }
    return QPixmap();
}

void TaskManager::refreshImageDisplays()
{
    auto fitLabel = [](QLabel *lbl, const QPixmap &pm, const QString &fallback) {
        if (pm.isNull()) {
            lbl->setPixmap(QPixmap());
            lbl->setText(fallback);
            return;
        }
        const QSize target = lbl->size() - QSize(16, 16);
        if (target.width() > 0 && target.height() > 0) {
            lbl->setPixmap(pm.scaled(target, Qt::KeepAspectRatio, Qt::SmoothTransformation));
        } else {
            lbl->setPixmap(pm);
        }
        lbl->setText(QString());
    };

    fitLabel(lblInputBox, inputPixmap, "Load an image to begin");
    fitLabel(lblOutputBox, outputPixmap, "Run a method to view result");
}

void TaskManager::resizeEvent(QResizeEvent *event)
{
    QMainWindow::resizeEvent(event);
    refreshImageDisplays();
}

SegmentationSettings TaskManager::collectSettings() const
{
    SegmentationSettings s;
    s.optimalEpsilon = dsbOptimalEps->value();
    s.spectralModes = sbSpectralModes->value();
    s.localBlockSize = sbLocalBlockSize->value();
    s.localOffsetC = dsbLocalOffsetC->value();
    s.useColor = chkUseColor->isChecked();
    s.kClusters = sbKClusters->value();
    s.maxIterations = sbMaxIter->value();
    s.regionThreshold = dsbRegionThresh->value();
    s.numSeeds = sbNumSeeds->value();
    s.spatialBandwidth = dsbSpatialBW->value();
    s.rangeBandwidth = dsbRangeBW->value();
    return s;
}

// =========================================================
// Image Loading & Task Dispatch
// =========================================================

void TaskManager::onLoadImageClicked()
{
    const QString filePath = QFileDialog::getOpenFileName(
        this, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)");
    if (filePath.isEmpty()) return;

    if (loadSelectedImage(filePath)) {
        updateStatus("Loaded: " + QFileInfo(filePath).fileName());
        setTaskControlsEnabled(true);
        outputPixmap = QPixmap();
        updateResults("Image loaded — choose a method and press Run.");
        refreshImageDisplays();
    }
}

bool TaskManager::loadSelectedImage(const QString &filePath)
{
    const std::string pathStr = filePath.toStdString();
    currentImageData.colorImage = cv::imread(pathStr, cv::IMREAD_COLOR);
    currentImageData.grayscaleImage = cv::imread(pathStr, cv::IMREAD_GRAYSCALE);

    if (currentImageData.colorImage.empty() || currentImageData.grayscaleImage.empty()) {
        QMessageBox::critical(this, "Error", "Could not load image.");
        return false;
    }

    currentImageData.filePath = pathStr;
    currentImageData.isLoaded = true;
    inputPixmap = matToPixmap(currentImageData.colorImage);
    return true;
}

void TaskManager::runSelectedTask()
{
    if (!currentImageData.isLoaded) return;

    const SegmentationSettings settings = collectSettings();
    SegmentationResult res;

    updateStatus("Running...");
    QApplication::setOverrideCursor(Qt::WaitCursor);

    switch (taskList->currentRow()) {
        case 0:
            res = GlobalThresholding::optimalThresholding(currentImageData.grayscaleImage, settings);
            break;
        case 1:
            res = GlobalThresholding::otsuThresholding(currentImageData.grayscaleImage, settings);
            break;
        case 2:
            res = AdaptiveSpectralThresholding::spectralThresholding(currentImageData.grayscaleImage, settings);
            break;
        case 3:
            res = AdaptiveSpectralThresholding::localThresholding(currentImageData.grayscaleImage, settings);
            break;
        case 4:
            res = ClusteringSegmentation::kmeansSegmentation(currentImageData, settings);
            break;
        case 5:
            res = ClusteringSegmentation::agglomerativeSegmentation(currentImageData, settings);
            break;
        case 6:
            res = SpatialSegmentation::regionGrowingSegmentation(currentImageData, settings);
            break;
        case 7:
            res = SpatialSegmentation::meanShiftSegmentation(currentImageData, settings);
            break;
        default:
            break;
    }

    QApplication::restoreOverrideCursor();

    if (!res.isEmpty && !res.outputImage.empty()) {
        outputPixmap = matToPixmap(res.outputImage);
        updateStatus("Completed.");
        updateResults(QString("Time: %1 ms   |   %2")
                          .arg(res.computationTimeMs, 0, 'f', 2)
                          .arg(QString::fromStdString(res.infoText)));
    } else {
        outputPixmap = QPixmap();
        updateStatus("Not implemented yet or empty output.");
        updateResults("Method returned an empty result (implement logic in src/).");
    }

    refreshImageDisplays();
}