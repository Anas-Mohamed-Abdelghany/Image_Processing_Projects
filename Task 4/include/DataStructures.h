#ifndef DATASTRUCTURES_H
#define DATASTRUCTURES_H

#include <string>
#include <vector>
#include <opencv2/core.hpp>

// Input image container (provides both grayscale and color)
struct ImageData {
    std::string filePath;
    cv::Mat grayscaleImage; // CV_8UC1 (used by Part A and Grayscale Part B)
    cv::Mat colorImage;     // CV_8UC3 (used for display and Color Part B)
    bool isLoaded = false;
};

// Configurable parameters passed from the UI to each algorithm
struct SegmentationSettings {
    // Part A: Thresholding
    double optimalEpsilon = 0.5;   // Convergence tolerance for Optimal Thresholding
    int spectralModes = 3;         // Number of modes/classes (> 2) for Spectral Thresholding
    int localBlockSize = 15;       // Window size (odd) for Local Thresholding
    double localOffsetC = 5.0;     // Constant subtracted from local mean/threshold

    // Part B: Unsupervised Segmentation
    bool useColor = true;          // Run segmentation on color or grayscale
    int kClusters = 4;             // Number of clusters (K-Means / Agglomerative)
    int maxIterations = 100;       // Max iterations (K-Means / Mean Shift)
    double regionThreshold = 15.0; // Similarity tolerance for Region Growing
    int numSeeds = 10;             // Number of automatic seeds (or grid step) for Region Growing
    double spatialBandwidth = 15.0;// Mean Shift spatial radius (hs)
    double rangeBandwidth = 20.0;  // Mean Shift color/intensity radius (hr)
};

// Standard output returned by all 8 algorithms
struct SegmentationResult {
    cv::Mat outputImage;           // Binary/multi-level mask (CV_8UC1) or segmented image (CV_8UC3)
    double computationTimeMs = 0.0;
    std::string infoText;          // Optional summary (e.g., "Threshold = 118", "Clusters = 4")
    bool isEmpty = true;
};

#endif // DATASTRUCTURES_H