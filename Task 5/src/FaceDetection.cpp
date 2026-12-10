#include "FaceRecognitionLogic.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/xobjdetect.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>

namespace fr {
namespace {

bool fileExists(const std::string& path) {
    if (path.empty()) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

cv::Rect clampRect(const cv::Rect& rect, const cv::Size& size) {
    cv::Rect box = rect & cv::Rect(0, 0, size.width, size.height);
    if (box.width < 2 || box.height < 2) return cv::Rect();
    return box;
}

} // namespace

FaceDetector::FaceDetector() = default;

std::string FaceDetector::defaultCascadePath() {
    std::vector<std::string> candidates;
    if (const char* env = std::getenv("OPENCV_CASCADE_FILE")) candidates.emplace_back(env);
#ifdef FR_CASCADE_PATH
    candidates.emplace_back(FR_CASCADE_PATH);
#endif
    candidates.emplace_back("haarcascades/haarcascade_frontalface_default.xml");
    candidates.emplace_back("../share/opencv5/haarcascades/haarcascade_frontalface_default.xml");
    candidates.emplace_back("/ucrt64/share/opencv5/haarcascades/haarcascade_frontalface_default.xml");

    for (const std::string& candidate : candidates) {
        if (fileExists(candidate)) return candidate;
    }
    return candidates.empty() ? std::string()
                              : candidates[std::min<size_t>(1, candidates.size() - 1)];
}

bool FaceDetector::loadCascade(const std::string& xmlPath, std::string& error) {
    m_ready = false;
    error.clear();
    if (xmlPath.empty()) {
        error = "Cascade file path is empty.";
        return false;
    }
    if (!m_cascade.load(xmlPath)) {
        error = "Could not load cascade file: " + xmlPath;
        return false;
    }
    m_path = xmlPath;
    m_ready = true;
    return true;
}

DetectionResult FaceDetector::detect(const ImageData& input, int targetWidth, int targetHeight) {
    DetectionResult result;
    const auto start = std::chrono::steady_clock::now();
    auto finish = [&result, &start]() {
        const auto end = std::chrono::steady_clock::now();
        result.computationTimeMs =
            std::chrono::duration<double, std::milli>(end - start).count();
    };

    if (input.image.empty() || targetWidth <= 0 || targetHeight <= 0) {
        finish();
        return result;
    }

    cv::Mat gray;
    if (input.image.channels() == 1) {
        gray = input.image;
    } else if (input.image.channels() == 3) {
        cv::cvtColor(input.image, gray, cv::COLOR_BGR2GRAY);
    } else if (input.image.channels() == 4) {
        cv::cvtColor(input.image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        finish();
        return result;
    }
    if (gray.depth() != CV_8U) {
        cv::Mat tmp;
        gray.convertTo(tmp, CV_8U);
        gray = tmp;
    }

    // Equalization helps the Haar cascade on dark or low-contrast scans.
    cv::Mat detectImage;
    cv::equalizeHist(gray, detectImage);

    std::vector<cv::Rect> found;
    if (m_ready) {
        const int minSide = std::max(m_minFaceSize,
                                     std::min(detectImage.cols, detectImage.rows) / 16);
        m_cascade.detectMultiScale(detectImage, found, m_scaleFactor, m_minNeighbors, 0,
                                   cv::Size(minSide, minSide), cv::Size());
    }

    // Largest face first, so the ROI vector starts with the main subject.
    std::sort(found.begin(), found.end(), [](const cv::Rect& a, const cv::Rect& b) {
        return static_cast<long long>(a.width) * a.height >
               static_cast<long long>(b.width) * b.height;
    });

    for (const cv::Rect& box : found) {
        cv::Rect clipped = clampRect(box, detectImage.size());
        if (clipped.empty()) continue;
        result.faceBoxes.push_back(clipped);
        cv::Mat roi;
        cv::resize(gray(clipped), roi, cv::Size(targetWidth, targetHeight), 0.0, 0.0,
                   cv::INTER_AREA);
        result.faceRois.push_back(roi);
    }

    if (result.faceBoxes.empty()) {
        // Edge case: nothing found. Still give the pipeline a ROI.
        result.usedFallback = true;
        cv::Mat roi;
        cv::resize(gray, roi, cv::Size(targetWidth, targetHeight), 0.0, 0.0, cv::INTER_AREA);
        result.faceRois.push_back(roi);
    }

    finish();
    return result;
}

cv::Mat FaceDetector::drawDetections(const cv::Mat& source,
                                     const DetectionResult& result,
                                     const std::vector<std::string>& labels) {
    cv::Mat canvas;
    if (source.channels() == 1) {
        cv::cvtColor(source, canvas, cv::COLOR_GRAY2BGR);
    } else {
        canvas = source.clone();
    }

    for (size_t i = 0; i < result.faceBoxes.size(); ++i) {
        const cv::Rect& box = result.faceBoxes[i];
        cv::rectangle(canvas, box, cv::Scalar(0, 255, 0), 2);
        if (i < labels.size() && !labels[i].empty()) {
            const cv::Point origin(box.x + 2, std::max(box.y - 6, 12));
            cv::putText(canvas, labels[i], origin, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
            cv::putText(canvas, labels[i], origin, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
        }
    }
    return canvas;
}

} // namespace fr
