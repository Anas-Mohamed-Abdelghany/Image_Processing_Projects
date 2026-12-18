#include "FaceRecognitionLogic.h"

#include <opencv2/core.hpp>
#if CV_VERSION_MAJOR >= 5
#include <opencv2/xobjdetect.hpp> // OpenCV 5 moved CascadeClassifier here
#else
#include <opencv2/objdetect.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>

namespace fr {
namespace {

bool fileExists(const std::string& path) {
    if (path.empty()) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

} // namespace

// Holds the OpenCV Haar cascade classifier.
struct FaceDetector::CascadeData {
    cv::CascadeClassifier classifier;
};

FaceDetector::FaceDetector() = default;
FaceDetector::~FaceDetector() = default;

std::string FaceDetector::defaultCascadePath() {
    std::vector<std::string> candidates;
    if (const char* env = std::getenv("OPENCV_CASCADE_FILE")) candidates.emplace_back(env);
#ifdef FR_CASCADE_PATH
    candidates.emplace_back(FR_CASCADE_PATH);
#endif
    candidates.emplace_back("haarcascades/haarcascade_frontalface_default.xml");
    candidates.emplace_back("assets/haarcascade_frontalface_default.xml");
    candidates.emplace_back(
        "../share/opencv5/haarcascades/haarcascade_frontalface_default.xml");
    candidates.emplace_back(
        "/ucrt64/share/opencv5/haarcascades/haarcascade_frontalface_default.xml");

    for (const std::string& candidate : candidates) {
        if (fileExists(candidate)) return candidate;
    }
    return candidates.size() > 1 ? candidates[1] : std::string();
}

bool FaceDetector::loadCascade(const std::string& xmlPath, std::string& error) {
    m_ready = false;
    m_cascade.reset();
    error.clear();
    if (xmlPath.empty()) {
        error = "Cascade file path is empty.";
        return false;
    }

    auto data = std::make_unique<CascadeData>();
    bool loaded = false;
    try {
        loaded = data->classifier.load(xmlPath);
    } catch (const cv::Exception&) {
        loaded = false;
    }
    if (!loaded) {
        error = "Could not load cascade file: " + xmlPath;
        return false;
    }

    m_cascade = std::move(data);
    m_path = xmlPath;
    m_ready = true;
    return true;
}

void FaceDetector::scan(const GrayImage& image, std::vector<Rect>& found) const {
    if (!m_cascade || image.empty()) return;

    GrayImage equalized = image;
    equalizeHistogram(equalized);

    // Wraps our pixels in an OpenCV matrix (no copy).
    const cv::Mat view(equalized.height, equalized.width, CV_8UC1, equalized.pixels.data());
    const int minSide =
        std::max(m_minFaceSize, std::min(equalized.width, equalized.height) / 10);

    std::vector<cv::Rect> boxes;
    m_cascade->classifier.detectMultiScale(view, boxes, m_scaleFactor, m_minNeighbors, 0,
                                           cv::Size(minSide, minSide));

    found.clear();
    for (const cv::Rect& box : boxes)
        found.push_back(Rect{ box.x, box.y, box.width, box.height });
}

DetectionResult FaceDetector::detect(const ImageData& input, int targetWidth,
                                     int targetHeight) {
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

    const GrayImage gray = toGray(input.image);
    if (gray.empty()) {
        finish();
        return result;
    }

    // Scan a reduced copy: big photos only waste time, the cascade windows are
    // small and the boxes are scaled back to the original coordinates after.
    const int maxSide = 400;
    double workingScale = 1.0;
    GrayImage work = gray;
    const int longest = std::max(gray.width, gray.height);
    if (longest > maxSide) {
        workingScale = static_cast<double>(maxSide) / longest;
        work = resizeGray(gray, std::max(1, static_cast<int>(std::lround(gray.width * workingScale))),
                          std::max(1, static_cast<int>(std::lround(gray.height * workingScale))));
    }

    std::vector<Rect> found;
    if (m_ready) scan(work, found);

    // Tight dataset crops (ORL, Yale, ...) carry no head contour, so the
    // cascade often finds nothing. Replicate a small border to give it the
    // missing margin, detect again, then map the boxes back to the input.
    if (found.empty() && m_ready) {
        const int border =
            std::max(20, std::min(40, std::min(work.width, work.height) / 3));
        const GrayImage padded = padReplicate(work, border);
        std::vector<Rect> paddedFound;
        scan(padded, paddedFound);
        for (const Rect& box : paddedFound) {
            found.push_back(Rect{ box.x - border, box.y - border, box.width, box.height });
        }
    }

    if (workingScale != 1.0 && !found.empty()) {
        const double inverse = 1.0 / workingScale;
        for (Rect& box : found) {
            const int x0 = static_cast<int>(std::lround(box.x * inverse));
            const int y0 = static_cast<int>(std::lround(box.y * inverse));
            const int x1 = static_cast<int>(std::lround(box.right() * inverse));
            const int y1 = static_cast<int>(std::lround(box.bottom() * inverse));
            box = Rect{ x0, y0, x1 - x0, y1 - y0 };
        }
    }

    // Last chance: scan the full-resolution image. The reduced copy smooths
    // away small or soft faces, so a miss there is not always a real miss.
    if (found.empty() && m_ready && workingScale != 1.0) {
        std::vector<Rect> fullSize;
        scan(gray, fullSize);
        found = std::move(fullSize);
    }

    // One framing for every face: a square around the box with a margin. A
    // square crop of the head keeps training and test faces aligned even when
    // different scans return slightly different box sizes.
    std::vector<Rect> framed;
    framed.reserve(found.size());
    for (const Rect& box : found) {
        const int side = static_cast<int>(
            std::lround(std::max(box.width, box.height) * 1.4));
        const int cx = box.x + box.width / 2;
        const int cy = box.y + box.height / 2;
        framed.push_back(Rect{ cx - side / 2, cy - side / 2, side, side });
    }
    found.swap(framed);

    // Largest face first, so the ROI vector starts with the main subject.
    std::sort(found.begin(), found.end(), [](const Rect& a, const Rect& b) {
        return a.area() > b.area();
    });

    for (const Rect& box : found) {
        const int x0 = std::max(0, box.x);
        const int y0 = std::max(0, box.y);
        const int x1 = std::min(gray.width, box.right());
        const int y1 = std::min(gray.height, box.bottom());
        if (x1 - x0 < 2 || y1 - y0 < 2) continue;

        const Rect clipped{ x0, y0, x1 - x0, y1 - y0 };
        result.faceBoxes.push_back(clipped);
        result.faceRois.push_back(
            resizeGray(cropGray(gray, clipped), targetWidth, targetHeight));
    }

    if (result.faceBoxes.empty()) {
        // Edge case: nothing found. Still give the pipeline a ROI.
        result.usedFallback = true;
        result.faceRois.push_back(resizeGray(gray, targetWidth, targetHeight));
    }

    finish();
    return result;
}

Image FaceDetector::drawDetections(const Image& source, const DetectionResult& result) {
    if (source.empty()) return source;
    Image canvas = source;
    for (const Rect& box : result.faceBoxes) {
        drawRect(canvas, box, 34, 197, 94, std::max(2, std::min(box.width, box.height) / 60));
    }
    return canvas;
}

} // namespace fr
