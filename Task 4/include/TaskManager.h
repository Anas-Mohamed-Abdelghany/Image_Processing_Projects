#ifndef TASKMANAGER_H
#define TASKMANAGER_H

#include <QMainWindow>
#include <QPushButton>
#include <QLabel>
#include <QListWidget>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QStackedWidget>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QCheckBox>
#include <QPixmap>
#include <QResizeEvent>
#include "DataStructures.h"

class TaskManager : public QMainWindow
{
    Q_OBJECT

public:
    explicit TaskManager(QWidget *parent = nullptr);
    ~TaskManager() override;

protected:
    void resizeEvent(QResizeEvent *event) override;

private:
    // Root layout
    QWidget *centralWidget;
    QHBoxLayout *mainLayout;

    // Sidebar
    QWidget *sidebar;
    QVBoxLayout *sidebarLayout;
    QPushButton *btnLoadImage;
    QListWidget *taskList;
    QStackedWidget *paramsStack;
    QPushButton *btnRun;

    // Content area
    QWidget *contentWidget;
    QVBoxLayout *contentLayout;
    QLabel *lblTaskTitle;
    QLabel *lblStatus;
    QLabel *lblInputBox;
    QLabel *lblOutputBox;
    QLabel *lblResults;

    // Parameter controls
    QDoubleSpinBox *dsbOptimalEps;
    QSpinBox *sbSpectralModes;
    QSpinBox *sbLocalBlockSize;
    QDoubleSpinBox *dsbLocalOffsetC;
    QCheckBox *chkUseColor;
    QSpinBox *sbKClusters;
    QSpinBox *sbMaxIter;
    QDoubleSpinBox *dsbRegionThresh;
    QSpinBox *sbNumSeeds;
    QDoubleSpinBox *dsbSpatialBW;
    QDoubleSpinBox *dsbRangeBW;

    // Data state
    ImageData currentImageData;
    QPixmap inputPixmap;
    QPixmap outputPixmap;

    // UI builders
    void setupUI();
    void setupSidebar();
    void setupParametersStack();
    void setupContent();
    void applyStyles();

    // Helpers
    void updateTaskTitle();
    void setTaskControlsEnabled(bool enabled);
    void updateStatus(const QString &message);
    void updateResults(const QString &message);
    void refreshImageDisplays();
    bool loadSelectedImage(const QString &filePath);
    SegmentationSettings collectSettings() const;
    static QPixmap matToPixmap(const cv::Mat &mat);

private slots:
    void onLoadImageClicked();
    void runSelectedTask();
};

#endif // TASKMANAGER_H