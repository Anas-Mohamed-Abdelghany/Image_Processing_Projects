#include "TaskManager.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDockWidget>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMessageBox>
#include <QPainter>
#include <QPainterPath>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStatusBar>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace {

QPixmap imageToPixmap(const fr::Image& source) {
    if (source.empty()) return QPixmap();
    const QImage view(source.pixels.data(), source.width, source.height,
                      source.width * 3, QImage::Format_RGB888);
    return QPixmap::fromImage(view.copy());
}

QPixmap grayToPixmap(const fr::GrayImage& source) {
    return imageToPixmap(fr::toRgb(source));
}

QString toQString(const std::string& text) {
    return QString::fromStdString(text);
}

const char* kStyleSheet = R"(
QMainWindow { background: #eef2f7; }
QWidget { font-size: 13px; color: #0f172a; }
QWidget#central { background: #eef2f7; }
QWidget#header { background: #ffffff; border-bottom: 1px solid #e2e8f0; }
QLabel#appTitle { font-size: 19px; font-weight: 700; color: #0f172a; }
QLabel#appSubtitle { font-size: 12px; color: #64748b; }
QLabel#chip {
    background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe;
    border-radius: 12px; padding: 5px 12px; font-size: 12px; font-weight: 600;
}
QWidget#sidebar { background: #ffffff; border-right: 1px solid #e2e8f0; }
QLabel#sidebarTitle { color: #94a3b8; font-size: 11px; font-weight: 700; letter-spacing: 2px; }
QLabel#sidebarHint { color: #94a3b8; font-size: 11px; }
QListWidget#nav { background: transparent; border: none; outline: 0; }
QListWidget#nav::item {
    color: #475569; padding: 11px 12px; margin: 3px 8px;
    border-radius: 9px; border-left: 3px solid transparent;
}
QListWidget#nav::item:hover { background: #f1f5f9; color: #0f172a; }
QListWidget#nav::item:selected {
    background: #eff6ff; color: #1d4ed8; border-left: 3px solid #2563eb;
}
QWidget#page { background: #eef2f7; }
QFrame#card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
}
QLabel#pageTitle { font-size: 20px; font-weight: 700; color: #0f172a; }
QLabel#pageSubtitle { font-size: 12px; color: #64748b; }
QLabel#cardTitle { font-size: 13px; font-weight: 700; color: #334155; }
QLabel#muted { color: #64748b; }
QLabel#summary { font-weight: 600; color: #1e293b; }
QLabel#statValue { font-size: 24px; font-weight: 700; color: #0f172a; }
QLabel#statLabel { font-size: 11px; font-weight: 600; color: #64748b; }
QLabel#viewer {
    background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 12px;
    color: #94a3b8;
}
QPushButton {
    background: #ffffff; color: #0f172a; border: 1px solid #dbe3ef;
    border-radius: 9px; padding: 8px 16px; font-weight: 600;
}
QPushButton:hover { background: #f1f5f9; border-color: #c7d2e3; }
QPushButton:pressed { background: #e2e8f0; }
QPushButton:disabled { color: #94a3b8; background: #f8fafc; }
QPushButton#primary {
    background: #2563eb; color: #ffffff; border: 1px solid #2563eb;
}
QPushButton#primary:hover { background: #1d4ed8; border-color: #1d4ed8; }
QPushButton#primary:pressed { background: #1e40af; }
QLineEdit, QSpinBox, QComboBox {
    background: #ffffff; border: 1px solid #dbe3ef; border-radius: 9px;
    padding: 6px 10px; selection-background-color: #bfdbfe;
}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus { border-color: #2563eb; }
QSpinBox { padding-right: 20px; min-height: 18px; }
QSpinBox::up-button, QSpinBox::down-button {
    subcontrol-origin: border; width: 20px;
    background: #f1f5f9; border-left: 1px solid #e2e8f0;
}
QSpinBox::up-button {
    subcontrol-position: top right; margin: 1px 1px 0 0;
    border-top-right-radius: 8px;
}
QSpinBox::down-button {
    subcontrol-position: bottom right; margin: 0 1px 1px 0;
    border-bottom-right-radius: 8px;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover { background: #e2e8f0; }
QSpinBox::up-arrow {
    width: 0; height: 0;
    border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-bottom: 5px solid #64748b;
}
QSpinBox::down-arrow {
    width: 0; height: 0;
    border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-top: 5px solid #64748b;
}
QCheckBox { spacing: 8px; color: #334155; }
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical {
    background: #cbd5e1; border-radius: 5px; min-height: 30px;
}
QScrollBar::handle:vertical:hover { background: #94a3b8; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal {
    background: #cbd5e1; border-radius: 5px; min-width: 30px;
}
QScrollBar::handle:horizontal:hover { background: #94a3b8; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QPlainTextEdit#log {
    background: #0b1220; color: #cbd5e1; border: none;
    font-family: Consolas, "Courier New", monospace; font-size: 12px;
    padding: 6px;
}
QDockWidget { color: #334155; font-weight: 600; }
QStatusBar { background: #ffffff; border-top: 1px solid #e2e8f0; color: #475569; }
)";

// Keeps the page usable on small screens and at high display scaling: the
// content scrolls instead of squeezing the buttons away.
QWidget* wrapPageScroll(QWidget* content) {
    auto* scroll = new QScrollArea();
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    scroll->setWidget(content);
    return scroll;
}

QFrame* makeCard(QWidget* parent, QVBoxLayout** cardLayout = nullptr) {
    auto* card = new QFrame(parent);
    card->setObjectName("card");
    auto* layout = new QVBoxLayout(card);
    layout->setContentsMargins(16, 14, 16, 14);
    layout->setSpacing(10);
    if (cardLayout) *cardLayout = layout;
    return card;
}

QFrame* makeStatTile(QWidget* parent, const QString& caption, QLabel** valueOut) {
    auto* tile = new QFrame(parent);
    tile->setObjectName("card");
    auto* layout = new QVBoxLayout(tile);
    layout->setContentsMargins(16, 12, 16, 12);
    layout->setSpacing(2);
    auto* captionLabel = new QLabel(caption, tile);
    captionLabel->setObjectName("statLabel");
    auto* value = new QLabel("--", tile);
    value->setObjectName("statValue");
    layout->addWidget(captionLabel);
    layout->addWidget(value);
    if (valueOut) *valueOut = value;
    return tile;
}

QWidget* makePageTitle(QWidget* parent, const QString& title, const QString& subtitle) {
    auto* block = new QWidget(parent);
    auto* layout = new QVBoxLayout(block);
    layout->setContentsMargins(2, 0, 2, 0);
    layout->setSpacing(2);
    auto* titleLabel = new QLabel(title, block);
    titleLabel->setObjectName("pageTitle");
    auto* subtitleLabel = new QLabel(subtitle, block);
    subtitleLabel->setObjectName("pageSubtitle");
    subtitleLabel->setWordWrap(true);
    layout->addWidget(titleLabel);
    layout->addWidget(subtitleLabel);
    return block;
}

QString formatPercent(double value) {
    return QString::number(value * 100.0, 'f', 1) + " %";
}

} // namespace

// ------------------------------------------------------------------ ROC plot

RocPlotWidget::RocPlotWidget(QWidget* parent) : QWidget(parent) {
    setMinimumSize(420, 340);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

void RocPlotWidget::setCurve(const std::vector<fr::RocPoint>& roc, double auc) {
    m_roc = roc;
    m_auc = auc;
    update();
}

void RocPlotWidget::clearCurve() {
    m_roc.clear();
    m_auc = 0.0;
    update();
}

void RocPlotWidget::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.fillRect(rect(), Qt::white);

    const int left = 58;
    const int top = 18;
    const int right = 20;
    const int bottom = 58;
    const QRect plot(left, top, std::max(10, width() - left - right),
                     std::max(10, height() - top - bottom));

    auto pointToPixel = [&plot](double fpr, double tpr) {
        return QPointF(plot.left() + fpr * plot.width(),
                       plot.bottom() - tpr * plot.height());
    };

    painter.setPen(QPen(QColor(241, 245, 249), 1));
    for (int i = 0; i <= 4; ++i) {
        const double t = i / 4.0;
        const QPointF horizontal = pointToPixel(0.0, t);
        const QPointF vertical = pointToPixel(t, 0.0);
        painter.drawLine(QPointF(plot.left(), horizontal.y()),
                         QPointF(plot.right(), horizontal.y()));
        painter.drawLine(QPointF(vertical.x(), plot.top()),
                         QPointF(vertical.x(), plot.bottom()));
    }

    painter.setPen(QPen(QColor(203, 213, 225), 1));
    painter.drawRect(plot);

    QFont axisFont = font();
    axisFont.setPointSizeF(std::max(8.0, axisFont.pointSizeF() - 0.8));
    painter.setFont(axisFont);
    painter.setPen(QColor(100, 116, 139));
    painter.drawText(QRect(plot.left(), plot.bottom() + 26, plot.width(), 18),
                     Qt::AlignCenter, "False positive rate");
    painter.save();
    painter.translate(8, plot.top() + plot.height() / 2);
    painter.rotate(-90);
    painter.drawText(QRect(-plot.height() / 2, 0, plot.height(), 20), Qt::AlignCenter,
                     "True positive rate");
    painter.restore();
    for (int i = 0; i <= 4; ++i) {
        const double t = i / 4.0;
        painter.drawText(QRect(left - 46, plot.bottom() - static_cast<int>(t * plot.height()) - 9,
                               40, 18),
                         Qt::AlignRight | Qt::AlignVCenter, QString::number(t, 'f', 2));
        painter.drawText(QRect(plot.left() + static_cast<int>(t * plot.width()) - 22,
                               plot.bottom() + 6, 44, 16),
                         Qt::AlignCenter, QString::number(t, 'f', 1));
    }

    // Chance line
    QPen chance(QColor(203, 213, 225), 1, Qt::DashLine);
    painter.setPen(chance);
    painter.drawLine(pointToPixel(0.0, 0.0), pointToPixel(1.0, 1.0));

    if (m_roc.size() < 2) {
        painter.setPen(QColor(148, 163, 184));
        QFont hint = font();
        hint.setPointSizeF(hint.pointSizeF() + 1.0);
        painter.setFont(hint);
        painter.drawText(plot, Qt::AlignCenter, "Run the evaluation to plot the ROC curve");
        return;
    }

    std::vector<fr::RocPoint> sorted = m_roc;
    std::sort(sorted.begin(), sorted.end(), [](const fr::RocPoint& a, const fr::RocPoint& b) {
        if (a.fpr != b.fpr) return a.fpr < b.fpr;
        return a.tpr < b.tpr;
    });

    QPainterPath area;
    area.moveTo(pointToPixel(0.0, 0.0));
    for (const fr::RocPoint& point : sorted) area.lineTo(pointToPixel(point.fpr, point.tpr));
    area.lineTo(pointToPixel(1.0, 0.0));
    area.closeSubpath();
    painter.fillPath(area, QColor(79, 70, 229, 34));

    QPainterPath curve;
    curve.moveTo(pointToPixel(sorted.front().fpr, sorted.front().tpr));
    for (const fr::RocPoint& point : sorted) curve.lineTo(pointToPixel(point.fpr, point.tpr));
    painter.setPen(QPen(QColor(79, 70, 229), 2.4, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    painter.drawPath(curve);

    // AUC badge
    const QRect badge(plot.right() - 128, plot.top() + 10, 118, 28);
    painter.setPen(Qt::NoPen);
    painter.setBrush(QColor(79, 70, 229));
    painter.drawRoundedRect(badge, 9, 9);
    painter.setPen(Qt::white);
    QFont badgeFont = font();
    badgeFont.setBold(true);
    badgeFont.setPointSizeF(std::max(9.0, badgeFont.pointSizeF()));
    painter.setFont(badgeFont);
    painter.drawText(badge, Qt::AlignCenter, QString("AUC  %1").arg(m_auc, 0, 'f', 4));
}

// ------------------------------------------------------------------ TaskManager

TaskManager::TaskManager(QWidget* parent) : QMainWindow(parent) {
    setWindowTitle("Face Recognition Pipeline");
    setMinimumSize(960, 600);
    resize(1280, 820);
    setStyleSheet(QString::fromUtf8(kStyleSheet));

    auto* central = new QWidget(this);
    central->setObjectName("central");
    auto* root = new QVBoxLayout(central);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);

    // Top header
    auto* header = new QWidget(central);
    header->setObjectName("header");
    header->setFixedHeight(72);
    auto* headerLayout = new QHBoxLayout(header);
    headerLayout->setContentsMargins(24, 12, 24, 12);
    auto* headerText = new QVBoxLayout();
    headerText->setSpacing(1);
    auto* appTitle = new QLabel("Face Recognition Pipeline", header);
    appTitle->setObjectName("appTitle");
    auto* appSubtitle = new QLabel("Dataset  \u2192  PCA / Eigenfaces  \u2192  Detection  \u2192  Evaluation & ROC",
                                   header);
    appSubtitle->setObjectName("appSubtitle");
    headerText->addWidget(appTitle);
    headerText->addWidget(appSubtitle);
    headerLayout->addLayout(headerText);
    headerLayout->addStretch();
    m_headerChip = new QLabel("No dataset loaded", header);
    m_headerChip->setObjectName("chip");
    headerLayout->addWidget(m_headerChip);
    root->addWidget(header);

    // Body
    auto* body = new QWidget(central);
    auto* bodyLayout = new QHBoxLayout(body);
    bodyLayout->setContentsMargins(0, 0, 0, 0);
    bodyLayout->setSpacing(0);

    auto* sidebar = new QWidget(body);
    sidebar->setObjectName("sidebar");
    sidebar->setAttribute(Qt::WA_StyledBackground, true);
    sidebar->setFixedWidth(238);
    auto* sidebarLayout = new QVBoxLayout(sidebar);
    sidebarLayout->setContentsMargins(10, 18, 10, 16);
    sidebarLayout->setSpacing(6);

    auto* sidebarTitle = new QLabel("STAGES", sidebar);
    sidebarTitle->setObjectName("sidebarTitle");
    sidebarTitle->setContentsMargins(8, 0, 0, 6);
    sidebarLayout->addWidget(sidebarTitle);

    m_nav = new QListWidget(sidebar);
    m_nav->setObjectName("nav");
    m_nav->addItem("Dataset");
    m_nav->addItem("Eigenfaces");
    m_nav->addItem("Detection");
    m_nav->addItem("Evaluation");
    m_nav->setCurrentRow(0);
    m_nav->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    sidebarLayout->addWidget(m_nav);
    sidebarLayout->addStretch();

    auto* sidebarHint = new QLabel(
        "Grayscale face pipeline.\nAll stages share one dataset.", sidebar);
    sidebarHint->setObjectName("sidebarHint");
    sidebarHint->setWordWrap(true);
    sidebarHint->setContentsMargins(8, 0, 8, 0);
    sidebarLayout->addWidget(sidebarHint);

    m_pages = new QStackedWidget(body);
    m_pages->addWidget(createDatasetPage());
    m_pages->addWidget(createPcaPage());
    m_pages->addWidget(createDetectionPage());
    m_pages->addWidget(createEvaluationPage());

    bodyLayout->addWidget(sidebar);
    bodyLayout->addWidget(m_pages, 1);
    root->addWidget(body, 1);
    setCentralWidget(central);

    connect(m_nav, &QListWidget::currentRowChanged, m_pages,
            &QStackedWidget::setCurrentIndex);
    refreshDatasetPreview(); // show the empty preview hint at start

    auto* dock = new QDockWidget("Pipeline log", this);
    dock->setAllowedAreas(Qt::BottomDockWidgetArea);
    m_log = new QPlainTextEdit(dock);
    m_log->setObjectName("log");
    m_log->setReadOnly(true);
    m_log->setMaximumBlockCount(1000);
    dock->setWidget(m_log);
    addDockWidget(Qt::BottomDockWidgetArea, dock);
    resizeDocks({dock}, {150}, Qt::Vertical);

    statusBar()->showMessage("Ready.");

    std::string error;
    const std::string cascade = fr::FaceDetector::defaultCascadePath();
    if (m_detector.loadCascade(cascade, error)) {
        log("Face detector ready: " + toQString(m_detector.cascadePath()));
    } else {
        log("Face detector not ready: " + toQString(error));
    }
}

QWidget* TaskManager::createDatasetPage() {
    auto* page = new QWidget(this);
    page->setObjectName("page");
    page->setAttribute(Qt::WA_StyledBackground, true);
    auto* layout = new QVBoxLayout(page);
    layout->setContentsMargins(24, 22, 24, 22);
    layout->setSpacing(16);

    layout->addWidget(makePageTitle(
        page, "Dataset & Preprocessing",
        "Read the face database, split each subject and prepare fixed-size grayscale images."));

    // Source card
    QVBoxLayout* sourceLayout = nullptr;
    QFrame* sourceCard = makeCard(page, &sourceLayout);
    auto* sourceTitle = new QLabel("Database folder", sourceCard);
    sourceTitle->setObjectName("cardTitle");
    sourceLayout->addWidget(sourceTitle);

    auto* row = new QHBoxLayout();
    row->setSpacing(8);
    m_datasetPath = new QLineEdit(sourceCard);
    m_datasetPath->setPlaceholderText("Path to AT&T/ORL, Yale or your own subject folders");
    auto* browse = new QPushButton("Browse", sourceCard);
    auto* load = new QPushButton("Load dataset", sourceCard);
    load->setObjectName("primary");
    row->addWidget(m_datasetPath, 1);
    row->addWidget(browse);
    row->addWidget(load);
    sourceLayout->addLayout(row);

    auto* hint = new QLabel(
        "Supported: s1/1.pgm, subject01/... or a flat folder with files named "
        "<subject>_<index>.png. Images are converted to grayscale, resized and equalized.",
        sourceCard);
    hint->setObjectName("muted");
    hint->setWordWrap(true);
    sourceLayout->addWidget(hint);
    layout->addWidget(sourceCard);

    // Options card
    QVBoxLayout* optionsLayout = nullptr;
    QFrame* optionsCard = makeCard(page, &optionsLayout);
    auto* optionsTitle = new QLabel("Split and preprocessing", optionsCard);
    optionsTitle->setObjectName("cardTitle");
    optionsLayout->addWidget(optionsTitle);

    auto* optionsRow = new QHBoxLayout();
    optionsRow->setSpacing(10);
    auto addField = [&optionsRow, optionsCard](const QString& caption, QWidget* field) {
        auto* block = new QVBoxLayout();
        block->setSpacing(3);
        auto* label = new QLabel(caption, optionsCard);
        label->setObjectName("statLabel");
        block->addWidget(label);
        block->addWidget(field);
        optionsRow->addLayout(block);
    };

    m_trainPercent = new QSpinBox(optionsCard);
    m_trainPercent->setRange(5, 95);
    m_trainPercent->setSingleStep(5);
    m_trainPercent->setSuffix(" %");
    m_trainPercent->setValue(m_config.trainPercent);
    m_trainPercent->setToolTip(
        "Share of every subject's images used for training. The rest go to the test set.");
    addField("Training share / subject", m_trainPercent);

    m_impostors = new QSpinBox(optionsCard);
    m_impostors->setRange(1, 100);
    m_impostors->setValue(std::max(2, m_config.impostorSubjects));
    m_impostors->setToolTip(
        "Subjects held out of PCA training and used as unknown faces. Needed for a "
        "real ROC curve: with 0 impostors the test set has no negatives.");
    addField("Impostor subjects", m_impostors);

    m_imageSize = new QSpinBox(optionsCard);
    m_imageSize->setRange(32, 200);
    m_imageSize->setSingleStep(4);
    m_imageSize->setValue(m_config.width);
    m_imageSize->setSuffix(" px");
    addField("Face size", m_imageSize);

    auto* equalizeNote = new QLabel("Histogram equalization is always applied.", optionsCard);
    equalizeNote->setObjectName("muted");
    equalizeNote->setAlignment(Qt::AlignRight | Qt::AlignBottom);
    optionsRow->addWidget(equalizeNote, 1);
    optionsLayout->addLayout(optionsRow);
    layout->addWidget(optionsCard);

    m_datasetSummary = new QLabel("No dataset loaded yet.", page);
    m_datasetSummary->setObjectName("summary");
    m_datasetSummary->setWordWrap(true);
    layout->addWidget(m_datasetSummary);

    // Preview card
    QVBoxLayout* previewLayout = nullptr;
    QFrame* previewCard = makeCard(page, &previewLayout);
    auto* previewTitle = new QLabel("Training preview", previewCard);
    previewTitle->setObjectName("cardTitle");
    previewLayout->addWidget(previewTitle);

    auto* gridContainer = new QWidget(previewCard);
    gridContainer->setStyleSheet("background: transparent;");
    m_datasetGrid = new QGridLayout(gridContainer);
    m_datasetGrid->setContentsMargins(0, 0, 0, 0);
    m_datasetGrid->setSpacing(10);
    auto* scroll = new QScrollArea(previewCard);
    scroll->setWidgetResizable(true);
    scroll->setWidget(gridContainer);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setMinimumHeight(240);
    previewLayout->addWidget(scroll);
    layout->addWidget(previewCard, 1);

    connect(browse, &QPushButton::clicked, this, &TaskManager::browseDataset);
    connect(load, &QPushButton::clicked, this, &TaskManager::loadDataset);
    connect(m_datasetPath, &QLineEdit::returnPressed, this, &TaskManager::loadDataset);
    return wrapPageScroll(page);
}

QWidget* TaskManager::createDetectionPage() {
    auto* page = new QWidget(this);
    page->setObjectName("page");
    page->setAttribute(Qt::WA_StyledBackground, true);
    auto* layout = new QVBoxLayout(page);
    layout->setContentsMargins(24, 22, 24, 22);
    layout->setSpacing(16);

    layout->addWidget(makePageTitle(
        page, "Face Detection",
        "Find face boxes in color or grayscale images, then crop each face for recognition."));

    QVBoxLayout* toolbarLayout = nullptr;
    QFrame* toolbar = makeCard(page, &toolbarLayout);
    auto* toolbarRow = new QHBoxLayout();
    toolbarRow->setSpacing(8);
    auto* open = new QPushButton("Open image", toolbar);
    auto* detect = new QPushButton("Run detection", toolbar);
    detect->setObjectName("primary");
    m_detectionGray = new QCheckBox("Convert to grayscale", toolbar);
    auto* recognize = new QPushButton("Recognize with PCA model", toolbar);
    toolbarRow->addWidget(open);
    toolbarRow->addWidget(detect);
    toolbarRow->addWidget(m_detectionGray);
    toolbarRow->addStretch();
    toolbarRow->addWidget(recognize);
    toolbarLayout->addLayout(toolbarRow);
    layout->addWidget(toolbar);

    m_detectionView = new QLabel(page);
    m_detectionView->setObjectName("viewer");
    m_detectionView->setAlignment(Qt::AlignCenter);
    m_detectionView->setMinimumSize(520, 380);
    m_detectionView->setText("Open an image to start.");
    layout->addWidget(m_detectionView, 1);

    QVBoxLayout* infoLayout = nullptr;
    QFrame* infoCard = makeCard(page, &infoLayout);
    m_detectionInfo = new QLabel("No detection yet.", infoCard);
    m_detectionInfo->setWordWrap(true);
    m_recognitionResult = new QLabel(QString(), infoCard);
    m_recognitionResult->setWordWrap(true);
    m_recognitionResult->setObjectName("muted");
    infoLayout->addWidget(m_detectionInfo);
    infoLayout->addWidget(m_recognitionResult);
    layout->addWidget(infoCard);

    connect(open, &QPushButton::clicked, this, &TaskManager::openImage);
    connect(detect, &QPushButton::clicked, this, &TaskManager::runDetection);
    connect(recognize, &QPushButton::clicked, this, &TaskManager::recognizeCurrentImage);
    return wrapPageScroll(page);
}

QWidget* TaskManager::createPcaPage() {
    auto* page = new QWidget(this);
    page->setObjectName("page");
    page->setAttribute(Qt::WA_StyledBackground, true);
    auto* layout = new QVBoxLayout(page);
    layout->setContentsMargins(24, 22, 24, 22);
    layout->setSpacing(16);

    layout->addWidget(makePageTitle(
        page, "PCA / Eigenfaces",
        "Learn the mean face and the eigenfaces, then project every training face into the "
        "eigenspace."));

    QVBoxLayout* controlsLayout = nullptr;
    QFrame* controls = makeCard(page, &controlsLayout);
    auto* row = new QHBoxLayout();
    row->setSpacing(10);
    auto* caption = new QLabel("Components (K)", controls);
    caption->setObjectName("statLabel");
    m_componentCount = new QSpinBox(controls);
    m_componentCount->setRange(1, 300);
    m_componentCount->setValue(50);
    m_componentCount->setFixedWidth(110);
    auto* train = new QPushButton("Train PCA", controls);
    train->setObjectName("primary");
    m_detectTrainingFaces = new QCheckBox("Detect faces first", controls);
    m_detectTrainingFaces->setToolTip(
        "Run the same face detection + crop on the training images that the "
        "Evaluation page runs on the test images. Both stages must use the same "
        "framing, otherwise PCA compares misaligned faces.");
    row->addWidget(caption);
    row->addWidget(m_componentCount);
    row->addSpacing(6);
    row->addWidget(train);
    row->addSpacing(6);
    row->addWidget(m_detectTrainingFaces);
    row->addStretch();
    m_pcaInfo = new QLabel("PCA model is not trained.", controls);
    m_pcaInfo->setObjectName("muted");
    row->addWidget(m_pcaInfo);
    controlsLayout->addLayout(row);
    layout->addWidget(controls);

    auto* body = new QHBoxLayout();
    body->setSpacing(16);

    QVBoxLayout* meanLayout = nullptr;
    QFrame* meanCard = makeCard(page, &meanLayout);
    auto* meanTitle = new QLabel("Mean face", meanCard);
    meanTitle->setObjectName("cardTitle");
    m_meanFaceView = new QLabel(meanCard);
    m_meanFaceView->setObjectName("viewer");
    m_meanFaceView->setAlignment(Qt::AlignCenter);
    m_meanFaceView->setMinimumSize(220, 220);
    meanLayout->addWidget(meanTitle);
    meanLayout->addWidget(m_meanFaceView, 1);
    body->addWidget(meanCard, 1);

    QVBoxLayout* eigenLayout = nullptr;
    QFrame* eigenCard = makeCard(page, &eigenLayout);
    auto* eigenTitle = new QLabel("Top eigenfaces", eigenCard);
    eigenTitle->setObjectName("cardTitle");
    auto* gridContainer = new QWidget(eigenCard);
    gridContainer->setStyleSheet("background: transparent;");
    m_eigenGrid = new QGridLayout(gridContainer);
    m_eigenGrid->setContentsMargins(0, 0, 0, 0);
    m_eigenGrid->setSpacing(12);
    auto* scroll = new QScrollArea(eigenCard);
    scroll->setWidgetResizable(true);
    scroll->setWidget(gridContainer);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    eigenLayout->addWidget(eigenTitle);
    eigenLayout->addWidget(scroll, 1);
    body->addWidget(eigenCard, 2);

    layout->addLayout(body, 1);

    connect(train, &QPushButton::clicked, this, &TaskManager::trainPca);
    return wrapPageScroll(page);
}

QWidget* TaskManager::createEvaluationPage() {
    auto* page = new QWidget(this);
    page->setObjectName("page");
    page->setAttribute(Qt::WA_StyledBackground, true);
    auto* layout = new QVBoxLayout(page);
    layout->setContentsMargins(24, 22, 24, 22);
    layout->setSpacing(16);

    layout->addWidget(makePageTitle(
        page, "Performance Evaluation",
        "Match every test image, sweep the acceptance threshold and read the metrics and ROC "
        "curve."));

    QVBoxLayout* toolbarLayout = nullptr;
    QFrame* toolbar = makeCard(page, &toolbarLayout);
    auto* row = new QHBoxLayout();
    m_useDetectionInEval = new QCheckBox("Run face detection on each test image", toolbar);
    m_useDetectionInEval->setToolTip(
        "Crops every test image to the detected face. The Eigenfaces page uses the "
        "same setting for training, so both stages stay aligned.");
    auto* run = new QPushButton("Run evaluation", toolbar);
    run->setObjectName("primary");
    row->addWidget(m_useDetectionInEval);
    row->addStretch();
    row->addWidget(run);
    toolbarLayout->addLayout(row);
    layout->addWidget(toolbar);

    // One shared setting: keep train-time and test-time detection in lockstep.
    connect(m_detectTrainingFaces, &QCheckBox::toggled, m_useDetectionInEval,
            &QCheckBox::setChecked);
    connect(m_useDetectionInEval, &QCheckBox::toggled, m_detectTrainingFaces,
            &QCheckBox::setChecked);

    auto* stats = new QHBoxLayout();
    stats->setSpacing(12);
    stats->addWidget(makeStatTile(page, "ACCURACY", &m_statAccuracy));
    stats->addWidget(makeStatTile(page, "AUC", &m_statAuc));
    stats->addWidget(makeStatTile(page, "EER", &m_statEer));
    stats->addWidget(makeStatTile(page, "F1-SCORE", &m_statF1));
    layout->addLayout(stats);

    auto* body = new QHBoxLayout();
    body->setSpacing(16);

    QVBoxLayout* detailLayout = nullptr;
    QFrame* detailCard = makeCard(page, &detailLayout);
    auto* detailTitle = new QLabel("Metrics", detailCard);
    detailTitle->setObjectName("cardTitle");
    m_metricsDetail = new QLabel("Run an evaluation to fill the metrics.", detailCard);
    m_metricsDetail->setAlignment(Qt::AlignTop | Qt::AlignLeft);
    m_metricsDetail->setWordWrap(true);
    m_metricsDetail->setTextFormat(Qt::RichText);
    detailLayout->addWidget(detailTitle);
    detailLayout->addWidget(m_metricsDetail, 1);
    detailCard->setMinimumWidth(320);
    detailCard->setMaximumWidth(400);
    body->addWidget(detailCard);

    QVBoxLayout* rocLayout = nullptr;
    QFrame* rocCard = makeCard(page, &rocLayout);
    auto* rocTitle = new QLabel("ROC curve", rocCard);
    rocTitle->setObjectName("cardTitle");
    m_rocPlot = new RocPlotWidget(rocCard);
    rocLayout->addWidget(rocTitle);
    rocLayout->addWidget(m_rocPlot, 1);
    body->addWidget(rocCard, 1);

    layout->addLayout(body, 1);

    connect(run, &QPushButton::clicked, this, &TaskManager::runEvaluation);
    return wrapPageScroll(page);
}

void TaskManager::log(const QString& message) {
    if (!m_log) return;
    m_log->appendPlainText(message);
    statusBar()->showMessage(message, 5000);
}

void TaskManager::clearLayout(QLayout* layout) {
    if (!layout) return;
    while (QLayoutItem* item = layout->takeAt(0)) {
        if (QWidget* widget = item->widget()) widget->deleteLater();
        if (QLayout* child = item->layout()) clearLayout(child);
        delete item;
    }
}

void TaskManager::showImage(QLabel* label, const fr::Image& image, int maxSide) {
    if (!label) return;
    const QPixmap pixmap = imageToPixmap(image);
    if (pixmap.isNull()) {
        label->setText("No image.");
        return;
    }
    label->setText(QString());
    label->setPixmap(pixmap.scaled(maxSide, maxSide, Qt::KeepAspectRatio,
                                   Qt::SmoothTransformation));
}

QString TaskManager::labelName(int label) const {
    if (label >= 0 && label < static_cast<int>(m_dataset.labelNames.size()))
        return toQString(m_dataset.labelNames[static_cast<size_t>(label)]);
    return "unknown";
}

void TaskManager::browseDataset() {
    const QString dir = QFileDialog::getExistingDirectory(
        this, "Select a face dataset folder", m_datasetPath->text());
    if (!dir.isEmpty()) {
        m_datasetPath->setText(dir);
        loadDataset();
    }
}

void TaskManager::loadDataset() {
    const QString path = m_datasetPath->text().trimmed();
    if (path.isEmpty()) {
        QMessageBox::information(this, "Dataset", "Select the dataset folder first.");
        return;
    }

    m_config.width = m_imageSize->value();
    m_config.height = m_imageSize->value();
    m_config.trainPercent = m_trainPercent->value();
    m_config.impostorSubjects = m_impostors->value();
    m_config.equalizeHistogram = true;

    std::string error;
    fr::FaceDataset loaded;
    const bool ok = fr::DatasetLoader::load(
        path.toStdString(), m_config, loaded, error,
        [this](const std::string& text) { log(toQString(text)); });

    if (!ok) {
        QMessageBox::warning(this, "Dataset", toQString(error));
        log("Dataset error: " + toQString(error));
        return;
    }

    m_dataset = std::move(loaded);
    m_recognizer = fr::EigenfaceRecognizer();
    m_report = fr::EvaluationReport();
    m_rocPlot->clearCurve();
    m_pcaInfo->setText("PCA model is not trained for the new dataset.");
    m_meanFaceView->clear();
    m_meanFaceView->setText("Train PCA to see the mean face.");
    clearLayout(m_eigenGrid);
    m_metricsDetail->setText("Run an evaluation to fill the metrics.");
    m_statAccuracy->setText("--");
    m_statAuc->setText("--");
    m_statEer->setText("--");
    m_statF1->setText("--");

    m_datasetSummary->setText(
        QString("%1 training images  \u00b7  %2 test images  \u00b7  %3 known subjects  \u00b7  "
                "%4 impostor subjects  \u00b7  %5 x %5 px")
            .arg(m_dataset.trainImages.size())
            .arg(m_dataset.testImages.size())
            .arg(m_dataset.knownSubjectCount)
            .arg(m_dataset.impostorSubjectCount)
            .arg(m_dataset.width));

    if (m_headerChip) {
        m_headerChip->setText(QString("%1 subjects  \u00b7  %2 images")
                                  .arg(m_dataset.knownSubjectCount +
                                       m_dataset.impostorSubjectCount)
                                  .arg(m_dataset.trainImages.size() +
                                       m_dataset.testImages.size()));
    }

    m_nav->setCurrentRow(0);
    refreshDatasetPreview();
}

void TaskManager::refreshDatasetPreview() {
    clearLayout(m_datasetGrid);
    if (m_dataset.trainImages.empty()) {
        auto* placeholder = new QLabel("Load a dataset to preview the training faces.");
        placeholder->setObjectName("muted");
        placeholder->setAlignment(Qt::AlignCenter);
        placeholder->setMinimumHeight(180);
        m_datasetGrid->addWidget(placeholder, 0, 0);
        return;
    }

    // Five columns of 128 px fit the page even with large display scaling.
    const int columns = 5;
    const size_t limit = std::min<size_t>(m_dataset.trainImages.size(), 15);
    for (size_t i = 0; i < limit; ++i) {
        auto* cell = new QFrame();
        cell->setFixedWidth(128);
        cell->setStyleSheet(
            "QFrame { background:#f8fafc; border:1px solid #eef2f7; border-radius:12px; }");
        auto* cellLayout = new QVBoxLayout(cell);
        cellLayout->setContentsMargins(8, 8, 8, 8);
        cellLayout->setSpacing(4);

        auto* preview = new QLabel(cell);
        preview->setAlignment(Qt::AlignCenter);
        const QPixmap pixmap = grayToPixmap(m_dataset.trainImages[i]);
        preview->setPixmap(pixmap.scaled(96, 96, Qt::KeepAspectRatio,
                                         Qt::SmoothTransformation));

        const QString fileName =
            QFileInfo(QString::fromStdString(m_dataset.trainPaths[i])).fileName();
        auto* caption = new QLabel(
            QString("<b>%1</b><br/>%2")
                .arg(labelName(m_dataset.trainLabels[i]).toHtmlEscaped(),
                     fileName.toHtmlEscaped()),
            cell);
        caption->setAlignment(Qt::AlignCenter);
        caption->setFixedWidth(110);
        caption->setStyleSheet("color:#64748b; font-size:11px; border:none;");

        cellLayout->addWidget(preview);
        cellLayout->addWidget(caption);
        m_datasetGrid->addWidget(cell, static_cast<int>(i) / columns,
                                 static_cast<int>(i) % columns);
    }
    m_datasetGrid->setRowStretch(static_cast<int>(limit) / columns + 1, 1);
}

void TaskManager::openImage() {
    const QString file = QFileDialog::getOpenFileName(
        this, "Open an image", QString(),
        "Images (*.png *.jpg *.jpeg *.bmp *.pgm *.ppm *.tif *.tiff *.webp)");
    if (file.isEmpty()) return;

    fr::Image image = fr::loadImage(file.toStdString());
    if (image.empty()) {
        QMessageBox::warning(this, "Image", "Could not read this image.");
        return;
    }
    m_currentImage = image;
    m_currentDetectionCanvas = fr::Image();
    m_lastDetection = fr::DetectionResult();
    m_recognitionResult->clear();
    m_detectionInfo->setText(QString("Loaded %1  (%2 x %3). No detection yet.")
                                 .arg(QFileInfo(file).fileName())
                                 .arg(image.width)
                                 .arg(image.height));
    showImage(m_detectionView, m_currentImage, 640);
    log("Loaded image: " + file);
}

void TaskManager::runDetection() {
    if (m_currentImage.empty()) {
        QMessageBox::information(this, "Detection", "Open an image first.");
        return;
    }
    if (!m_detector.isReady()) {
        std::string error;
        if (!m_detector.loadCascade(fr::FaceDetector::defaultCascadePath(), error)) {
            QMessageBox::warning(this, "Detection", toQString(error));
            return;
        }
    }

    fr::Image input = m_currentImage;
    if (m_detectionGray->isChecked()) input = fr::toRgb(fr::toGray(input));

    const int size = m_dataset.width > 0 ? m_dataset.width : m_imageSize->value();
    m_lastDetection = m_detector.detect(fr::ImageData{input, "current"}, size, size);
    m_currentDetectionCanvas = fr::FaceDetector::drawDetections(input, m_lastDetection);
    showImage(m_detectionView, m_currentDetectionCanvas, 640);

    QString info = QString("%1 face(s) found in %2 ms. Each face is resized to %3 x %3 px.")
                       .arg(m_lastDetection.faceBoxes.size())
                       .arg(m_lastDetection.computationTimeMs, 0, 'f', 2)
                       .arg(size);
    if (m_lastDetection.usedFallback) {
        info += " No face box in this image. The whole image is used.";
    }
    m_detectionInfo->setText(info);
    log(info);
}

void TaskManager::recognizeCurrentImage() {
    if (m_currentImage.empty()) {
        QMessageBox::information(this, "Recognition", "Open an image first.");
        return;
    }
    if (!m_recognizer.isTrained()) {
        QMessageBox::information(this, "Recognition",
                                 "Train the PCA model on the Eigenfaces page first.");
        return;
    }

    const fr::EigenModel& model = m_recognizer.model();
    const double limit = m_report.metrics.threshold;
    QStringList lines;
    std::vector<std::string> labels;
    std::vector<fr::GrayImage> inputs;
    QString framing;

    if (model.usedDetection) {
        // The model learned detected face crops, so the query must be a crop too.
        if (m_lastDetection.faceRois.empty()) runDetection();
        if (m_lastDetection.faceRois.empty()) return;
        inputs = m_lastDetection.faceRois;
        framing = "a detected face";
    } else {
        // The model learned whole frames. Cropping the face here would change the
        // framing and break the match, so the whole image is used.
        inputs.push_back(fr::toGray(m_currentImage));
        framing = "the whole image";
    }

    for (size_t i = 0; i < inputs.size(); ++i) {
        const fr::RecognitionResult result = m_recognizer.recognize(inputs[i]);
        QString name = labelName(result.predictedLabel);
        if (limit > 0.0 && result.minDistance > limit) name = "unknown";
        const QString line = QString("Face %1: %2  (distance %3)")
                                 .arg(i + 1)
                                 .arg(name)
                                 .arg(result.minDistance, 0, 'f', 2);
        lines << line;
        labels.push_back(name.toStdString());
    }

    m_currentDetectionCanvas =
        fr::FaceDetector::drawDetections(m_currentImage, m_lastDetection);
    for (size_t i = 0; i < labels.size(); ++i) {
        int x = 12;
        int y = 12;
        if (i < m_lastDetection.faceBoxes.size()) {
            x = m_lastDetection.faceBoxes[i].x + 2;
            y = std::max(0, m_lastDetection.faceBoxes[i].y - 18);
        }
        fr::drawText(m_currentDetectionCanvas, x + 1, y + 1, labels[i], 15, 23, 42, 2);
        fr::drawText(m_currentDetectionCanvas, x, y, labels[i], 74, 222, 128, 2);
    }
    showImage(m_detectionView, m_currentDetectionCanvas, 640);
    m_recognitionResult->setText(
        QString("Model: %1 components, %2 x %3 px. Matched using %4.\n%5")
            .arg(model.numComponents)
            .arg(model.width)
            .arg(model.height)
            .arg(framing)
            .arg(lines.join("\n")));
    for (const QString& line : lines) log(line);
}

void TaskManager::trainPca() {
    if (m_dataset.trainImages.empty()) {
        QMessageBox::information(this, "PCA", "Load a dataset first.");
        return;
    }

    // Match the evaluation: when test images are face-detected, the training
    // images must be detected, cropped and resized exactly the same way.
    fr::FaceDetector* detector = nullptr;
    if (m_detectTrainingFaces->isChecked()) {
        if (!m_detector.isReady()) {
            std::string cascadeError;
            if (!m_detector.loadCascade(fr::FaceDetector::defaultCascadePath(),
                                        cascadeError)) {
                QMessageBox::warning(this, "PCA", toQString(cascadeError));
                return;
            }
        }
        detector = &m_detector;
    }

    // Detection on every training image takes a moment, so show progress and
    // keep the window painted while it runs.
    statusBar()->showMessage("Training PCA...");
    QApplication::setOverrideCursor(Qt::WaitCursor);
    std::string error;
    const bool trained = m_recognizer.train(
        m_dataset, m_componentCount->value(), error,
        [this](const std::string& text) {
            log(toQString(text));
            QApplication::processEvents();
        },
        detector);
    QApplication::restoreOverrideCursor();
    if (!trained) {
        QMessageBox::warning(this, "PCA", toQString(error));
        return;
    }

    const fr::EigenModel& model = m_recognizer.model();
    m_pcaInfo->setText(QString("K = %1  \u00b7  %2 % variance kept  \u00b7  %3")
                           .arg(model.numComponents)
                           .arg(model.varianceKept * 100.0, 0, 'f', 1)
                           .arg(model.usedDetection ? "detected faces"
                                                    : "full frames"));

    showImage(m_meanFaceView,
              fr::toRgb(fr::EigenfaceRecognizer::toDisplayImage(model.meanFace, model.width,
                                                                model.height)),
              220);
    refreshEigenfaceGrid();
    m_nav->setCurrentRow(1);
}

void TaskManager::refreshEigenfaceGrid() {
    clearLayout(m_eigenGrid);
    const fr::EigenModel& model = m_recognizer.model();
    if (!model.valid) return;

    const int count = std::min(10, model.numComponents);
    const int columns = 4;
    for (int i = 0; i < count; ++i) {
        auto* cell = new QFrame();
        cell->setStyleSheet(
            "QFrame { background:#f8fafc; border:1px solid #eef2f7; border-radius:12px; }");
        auto* cellLayout = new QVBoxLayout(cell);
        cellLayout->setContentsMargins(8, 8, 8, 8);
        cellLayout->setSpacing(4);

        auto* view = new QLabel(cell);
        view->setAlignment(Qt::AlignCenter);
        const size_t pixels = static_cast<size_t>(model.width) * model.height;
        const float* source = model.eigenface(i);
        const std::vector<float> row(source, source + pixels);
        const QPixmap pixmap = grayToPixmap(
            fr::EigenfaceRecognizer::toDisplayImage(row, model.width, model.height));
        view->setPixmap(pixmap.scaled(112, 112, Qt::KeepAspectRatio,
                                      Qt::SmoothTransformation));

        auto* caption = new QLabel(QString("Eigenface %1").arg(i + 1), cell);
        caption->setAlignment(Qt::AlignCenter);
        caption->setStyleSheet("color:#64748b; font-size:11px; border:none;");
        cellLayout->addWidget(view);
        cellLayout->addWidget(caption);
        m_eigenGrid->addWidget(cell, i / columns, i % columns);
    }
    m_eigenGrid->setRowStretch(count / columns + 1, 1);
}

void TaskManager::runEvaluation() {
    if (m_dataset.testImages.empty()) {
        QMessageBox::information(this, "Evaluation", "Load a dataset first.");
        return;
    }
    if (!m_recognizer.isTrained()) {
        QMessageBox::information(this, "Evaluation", "Train the PCA model first.");
        return;
    }

    statusBar()->showMessage("Running evaluation...");
    QApplication::setOverrideCursor(Qt::WaitCursor);

    fr::PerformanceEvaluator::Options options;
    options.useDetection = m_useDetectionInEval->isChecked();

    m_report = fr::PerformanceEvaluator::evaluate(
        m_dataset, m_recognizer, &m_detector, options, [this](const std::string& text) {
            log(toQString(text));
            QApplication::processEvents();
        });

    QApplication::restoreOverrideCursor();
    statusBar()->showMessage("Evaluation done.", 5000);

    showMetrics(m_report);
    m_rocPlot->setCurve(m_report.rocCurve, m_report.metrics.auc);
    m_nav->setCurrentRow(3);
}

void TaskManager::showMetrics(const fr::EvaluationReport& report) {
    const fr::EvaluationMetrics& m = report.metrics;
    m_statAccuracy->setText(formatPercent(m.accuracy));
    m_statAuc->setText(QString::number(m.auc, 'f', 4));
    m_statEer->setText(formatPercent(m.eer));
    m_statF1->setText(formatPercent(m.f1));

    const QString row = "<tr><td style='color:#64748b;padding:5px 12px 5px 0;'>%1</td>"
                        "<td style='color:#0f172a;font-weight:600;'>%2</td></tr>";
    QString html = "<table cellspacing='0' cellpadding='0'>";
    html += row.arg("Test images").arg(m.testCount);
    html += row.arg("Genuine / impostor").arg(QString("%1 / %2").arg(m.genuineCount).arg(m.impostorCount));
    html += row.arg("TP / FP / TN / FN")
                .arg(QString("%1 / %2 / %3 / %4").arg(m.tp).arg(m.fp).arg(m.tn).arg(m.fn));
    html += row.arg("Precision").arg(formatPercent(m.precision));
    html += row.arg("Recall").arg(formatPercent(m.recall));
    html += row.arg("Operating threshold").arg(QString::number(m.threshold, 'f', 2));
    html += row.arg("EER threshold").arg(QString::number(m.eerThreshold, 'f', 2));
    html += row.arg("Avg recognition time")
                .arg(QString::number(m.avgRecognitionTimeMs, 'f', 2) + " ms");
    html += row.arg("Avg detection time")
                .arg(QString::number(m.avgDetectionTimeMs, 'f', 2) + " ms");
    html += "</table>";
    m_metricsDetail->setText(html);
}
