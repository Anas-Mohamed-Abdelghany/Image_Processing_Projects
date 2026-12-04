#ifndef SEGMENTATIONLOGIC_H
#define SEGMENTATIONLOGIC_H

#include "DataStructures.h"

// =========================================================
// Person 1: Global Thresholding
// Implement in src/GlobalThresholding.cpp
// =========================================================
namespace GlobalThresholding {
    SegmentationResult optimalThresholding(const cv::Mat &grayscaleImage,
                                           const SegmentationSettings &settings);

    SegmentationResult otsuThresholding(const cv::Mat &grayscaleImage,
                                        const SegmentationSettings &settings);
}

// =========================================================
// Person 2: Spectral (> 2 modes) & Local Thresholding
// Implement in src/AdaptiveSpectralThresholding.cpp
// =========================================================
namespace AdaptiveSpectralThresholding {
    SegmentationResult spectralThresholding(const cv::Mat &grayscaleImage,
                                            const SegmentationSettings &settings);

    SegmentationResult localThresholding(const cv::Mat &grayscaleImage,
                                         const SegmentationSettings &settings);
}

// =========================================================
// Person 3: Clustering-Based Segmentation
// Implement in src/ClusteringSegmentation.cpp
// =========================================================
namespace ClusteringSegmentation {
    SegmentationResult kmeansSegmentation(const ImageData &data,
                                          const SegmentationSettings &settings);

    SegmentationResult agglomerativeSegmentation(const ImageData &data,
                                                 const SegmentationSettings &settings);
}

// =========================================================
// Person 4: Spatial / Region-Based Segmentation
// Implement in src/SpatialSegmentation.cpp
// =========================================================
namespace SpatialSegmentation {
    SegmentationResult regionGrowingSegmentation(const ImageData &data,
                                                 const SegmentationSettings &settings);

    SegmentationResult meanShiftSegmentation(const ImageData &data,
                                             const SegmentationSettings &settings);
}

#endif // SEGMENTATIONLOGIC_H