#include "FaceRecognitionLogic.h"

#include <QFile>
#include <QString>
#include <QXmlStreamReader>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <thread>

namespace fr {
namespace {

struct HaarRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    float weight = 0.0f;
};

struct HaarFeature {
    std::vector<HaarRect> rects;
};

struct WeakClassifier {
    int feature = -1;
    float threshold = 0.0f;
    float leftLeaf = 0.0f;
    float rightLeaf = 0.0f;
};

struct CascadeStage {
    float threshold = 0.0f;
    std::vector<WeakClassifier> weak;
};

// Small DOM used to parse the cascade XML file.
struct XmlNode {
    std::string name;
    std::string text;
    std::vector<XmlNode> children;
};

XmlNode readElement(QXmlStreamReader& reader) {
    XmlNode node;
    node.name = reader.name().toString().toStdString();
    while (!reader.atEnd()) {
        reader.readNext();
        if (reader.isEndElement()) break;
        if (reader.isStartElement()) {
            node.children.push_back(readElement(reader));
        } else if (reader.isCharacters()) {
            node.text += reader.text().toString().toStdString();
        }
    }
    return node;
}

const XmlNode* findChild(const XmlNode& node, const char* name) {
    for (const XmlNode& child : node.children) {
        if (child.name == name) return &child;
    }
    return nullptr;
}

bool fileExists(const std::string& path) {
    if (path.empty()) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

bool overlaps(const Rect& a, const Rect& b, double eps) {
    const int x0 = std::max(a.x, b.x);
    const int y0 = std::max(a.y, b.y);
    const int x1 = std::min(a.right(), b.right());
    const int y1 = std::min(a.bottom(), b.bottom());
    if (x1 <= x0 || y1 <= y0) return false;
    const double intersection = static_cast<double>(x1 - x0) * (y1 - y0);
    const double smaller = static_cast<double>(std::min(a.area(), b.area()));
    return smaller > 0.0 && intersection > eps * smaller;
}

// Merges overlapping detections and keeps groups that are confirmed by at
// least minNeighbors windows. This is the classic cascade post-processing.
std::vector<Rect> groupRectangles(const std::vector<Rect>& rects, int minNeighbors,
                                  double eps = 0.2) {
    std::vector<int> labels(rects.size(), -1);
    std::vector<std::vector<size_t>> clusters;
    for (size_t i = 0; i < rects.size(); ++i) {
        if (labels[i] >= 0) continue;
        const int label = static_cast<int>(clusters.size());
        clusters.push_back({});
        std::vector<size_t> stack{ i };
        labels[i] = label;
        while (!stack.empty()) {
            const size_t current = stack.back();
            stack.pop_back();
            clusters[static_cast<size_t>(label)].push_back(current);
            for (size_t j = 0; j < rects.size(); ++j) {
                if (labels[j] >= 0) continue;
                if (overlaps(rects[current], rects[j], eps)) {
                    labels[j] = label;
                    stack.push_back(j);
                }
            }
        }
    }

    std::vector<Rect> out;
    for (const std::vector<size_t>& cluster : clusters) {
        if (static_cast<int>(cluster.size()) < std::max(1, minNeighbors)) continue;
        long long x = 0;
        long long y = 0;
        long long w = 0;
        long long h = 0;
        for (size_t index : cluster) {
            x += rects[index].x;
            y += rects[index].y;
            w += rects[index].width;
            h += rects[index].height;
        }
        const long long count = static_cast<long long>(cluster.size());
        out.push_back(Rect{ static_cast<int>(x / count), static_cast<int>(y / count),
                            static_cast<int>(w / count), static_cast<int>(h / count) });
    }
    return out;
}

} // namespace

struct FaceDetector::CascadeData {
    int windowWidth = 24;
    int windowHeight = 24;
    std::vector<HaarFeature> features;
    std::vector<CascadeStage> stages;
};

struct FaceDetector::Integral {
    int width = 0;  // source width
    int height = 0; // source height
    std::vector<long long> sum;
    std::vector<double> squareSum;

    long long rectSum(int x, int y, int w, int h) const {
        const int x1 = std::max(0, std::min(width, x));
        const int y1 = std::max(0, std::min(height, y));
        const int x2 = std::max(0, std::min(width, x + w));
        const int y2 = std::max(0, std::min(height, y + h));
        if (x2 <= x1 || y2 <= y1) return 0;
        const int stride = width + 1;
        return sum[static_cast<size_t>(y2) * stride + x2] -
               sum[static_cast<size_t>(y1) * stride + x2] -
               sum[static_cast<size_t>(y2) * stride + x1] +
               sum[static_cast<size_t>(y1) * stride + x1];
    }

    double rectSquareSum(int x, int y, int w, int h) const {
        const int x1 = std::max(0, std::min(width, x));
        const int y1 = std::max(0, std::min(height, y));
        const int x2 = std::max(0, std::min(width, x + w));
        const int y2 = std::max(0, std::min(height, y + h));
        if (x2 <= x1 || y2 <= y1) return 0.0;
        const int stride = width + 1;
        return squareSum[static_cast<size_t>(y2) * stride + x2] -
               squareSum[static_cast<size_t>(y1) * stride + x2] -
               squareSum[static_cast<size_t>(y2) * stride + x1] +
               squareSum[static_cast<size_t>(y1) * stride + x1];
    }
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

    QFile file(QString::fromStdString(xmlPath));
    if (!file.open(QIODevice::ReadOnly)) {
        error = "Could not open cascade file: " + xmlPath;
        return false;
    }
    QXmlStreamReader reader(&file);
    if (reader.readNextStartElement()) {
        if (reader.name() != QStringLiteral("opencv_storage")) {
            error = "Cascade file is not an OpenCV cascade: " + xmlPath;
            return false;
        }
        const XmlNode root = readElement(reader);
        const XmlNode* cascade = findChild(root, "cascade");
        if (!cascade) {
            error = "Cascade file has no <cascade> section: " + xmlPath;
            return false;
        }

        auto data = std::make_unique<CascadeData>();
        if (const XmlNode* node = findChild(*cascade, "height")) {
            data->windowHeight = std::atoi(node->text.c_str());
        }
        if (const XmlNode* node = findChild(*cascade, "width")) {
            data->windowWidth = std::atoi(node->text.c_str());
        }
        if (data->windowWidth < 8 || data->windowHeight < 8) {
            error = "Cascade window size is invalid.";
            return false;
        }

        const XmlNode* features = findChild(*cascade, "features");
        if (!features) {
            error = "Cascade file has no <features> section.";
            return false;
        }
        for (const XmlNode& featureNode : features->children) {
            const XmlNode* rects = findChild(featureNode, "rects");
            if (!rects) continue;
            HaarFeature feature;
            for (const XmlNode& rectNode : rects->children) {
                HaarRect rect;
                std::istringstream stream(rectNode.text);
                stream >> rect.x >> rect.y >> rect.width >> rect.height >> rect.weight;
                if (rect.width > 0 && rect.height > 0) feature.rects.push_back(rect);
            }
            data->features.push_back(std::move(feature));
        }

        const XmlNode* stages = findChild(*cascade, "stages");
        if (!stages) {
            error = "Cascade file has no <stages> section.";
            return false;
        }
        for (const XmlNode& stageNode : stages->children) {
            CascadeStage stage;
            if (const XmlNode* threshold = findChild(stageNode, "stageThreshold")) {
                stage.threshold = static_cast<float>(std::atof(threshold->text.c_str()));
            }
            const XmlNode* weaks = findChild(stageNode, "weakClassifiers");
            if (!weaks) continue;
            for (const XmlNode& weakNode : weaks->children) {
                WeakClassifier weak;
                const XmlNode* nodes = findChild(weakNode, "internalNodes");
                const XmlNode* leaves = findChild(weakNode, "leafValues");
                if (!nodes || !leaves) continue;
                int left = 0;
                int right = 0;
                std::istringstream nodeStream(nodes->text);
                nodeStream >> left >> right >> weak.feature >> weak.threshold;
                std::istringstream leafStream(leaves->text);
                leafStream >> weak.leftLeaf >> weak.rightLeaf;
                if (weak.feature >= 0 && weak.feature < static_cast<int>(data->features.size()))
                    stage.weak.push_back(weak);
            }
            if (!stage.weak.empty()) data->stages.push_back(std::move(stage));
        }

        if (data->stages.empty()) {
            error = "Cascade file has no usable stages.";
            return false;
        }

        m_cascade = std::move(data);
        m_path = xmlPath;
        m_ready = true;
        return true;
    }

    error = "Cascade file is empty or not valid XML: " + xmlPath;
    return false;
}

bool FaceDetector::classify(const Integral& integral, int x, int y, int winWidth,
                            int winHeight) const {
    const double area = static_cast<double>(winWidth) * winHeight;
    const double windowSum = static_cast<double>(integral.rectSum(x, y, winWidth, winHeight));
    const double windowSquareSum = integral.rectSquareSum(x, y, winWidth, winHeight);

    // Normalize by the window contrast, like the reference cascade evaluator.
    double norm = area * windowSquareSum - windowSum * windowSum;
    const double normFactor = norm > 0.0 ? 1.0 / std::sqrt(norm) : 1.0;

    const double scaleX = static_cast<double>(winWidth) / m_cascade->windowWidth;
    const double scaleY = static_cast<double>(winHeight) / m_cascade->windowHeight;

    for (const CascadeStage& stage : m_cascade->stages) {
        double sum = 0.0;
        for (const WeakClassifier& weak : stage.weak) {
            const HaarFeature& feature = m_cascade->features[static_cast<size_t>(weak.feature)];
            double value = 0.0;
            for (const HaarRect& rect : feature.rects) {
                const int rx = x + static_cast<int>(rect.x * scaleX);
                const int ry = y + static_cast<int>(rect.y * scaleY);
                const int rw = std::max(1, static_cast<int>(rect.width * scaleX));
                const int rh = std::max(1, static_cast<int>(rect.height * scaleY));
                value += static_cast<double>(integral.rectSum(rx, ry, rw, rh)) * rect.weight;
            }
            value *= normFactor;
            sum += value < weak.threshold ? weak.leftLeaf : weak.rightLeaf;
        }
        if (sum < stage.threshold) return false;
    }
    return true;
}

void FaceDetector::scan(const GrayImage& image, std::vector<Rect>& found) const {
    if (!m_cascade || image.empty()) return;

    GrayImage equalized = image;
    equalizeHistogram(equalized);

    Integral integral;
    integral.width = equalized.width;
    integral.height = equalized.height;
    const int stride = integral.width + 1;
    integral.sum.assign(static_cast<size_t>(stride) * (integral.height + 1), 0);
    integral.squareSum.assign(static_cast<size_t>(stride) * (integral.height + 1), 0.0);
    for (int y = 0; y < equalized.height; ++y) {
        long long rowSum = 0;
        double rowSquareSum = 0.0;
        for (int x = 0; x < equalized.width; ++x) {
            const int value = equalized.at(x, y);
            rowSum += value;
            rowSquareSum += static_cast<double>(value) * value;
            integral.sum[static_cast<size_t>(y + 1) * stride + (x + 1)] =
                integral.sum[static_cast<size_t>(y) * stride + (x + 1)] + rowSum;
            integral.squareSum[static_cast<size_t>(y + 1) * stride + (x + 1)] =
                integral.squareSum[static_cast<size_t>(y) * stride + (x + 1)] + rowSquareSum;
        }
    }

    // The scan is split into horizontal bands that run on several threads;
    // every band collects its own windows and they merge afterwards.
    unsigned hardware = std::thread::hardware_concurrency();
    if (hardware == 0) hardware = 1;
    int bands = static_cast<int>(std::min<unsigned>(hardware, 6));
    if (equalized.height < 160) bands = 1;

    std::vector<std::vector<Rect>> parts(static_cast<size_t>(bands));
    std::vector<std::thread> pool;
    for (int b = 0; b < bands; ++b) {
        const int y0 = equalized.height * b / bands;
        const int y1 = equalized.height * (b + 1) / bands;
        if (y1 - y0 < 1) continue;
        pool.emplace_back([this, &integral, &parts, b, y0, y1]() {
            scanBand(integral, y0, y1, parts[static_cast<size_t>(b)]);
        });
    }
    for (std::thread& worker : pool) worker.join();

    std::vector<Rect> raw;
    for (const std::vector<Rect>& part : parts) raw.insert(raw.end(), part.begin(), part.end());
    found = groupRectangles(raw, m_minNeighbors);
}

void FaceDetector::scanBand(const Integral& integral, int yStart, int yEnd,
                            std::vector<Rect>& found) const {
    const int baseWidth = m_cascade->windowWidth;
    const int baseHeight = m_cascade->windowHeight;
    // Small windows are both the slowest and the least likely to hold a face,
    // so the pyramid starts at a sensible size for the image.
    const int minSide =
        std::max(m_minFaceSize, std::min(integral.width, integral.height) / 10);

    for (double scale = 1.0; scale < 64.0; scale *= m_scaleFactor) {
        const int winWidth = static_cast<int>(std::lround(baseWidth * scale));
        const int winHeight = static_cast<int>(std::lround(baseHeight * scale));
        if (winWidth > integral.width || winHeight > integral.height) break;
        if (winWidth < minSide || winHeight < minSide) continue;

        // Coarse grid: a face is much larger than the step, so a few windows
        // per face still overlap and merge. This keeps the scan fast.
        const int stepX = std::max(2, winWidth / 10);
        const int stepY = std::max(2, winHeight / 10);
        int y = yStart - (yStart % stepY);
        for (; y + winHeight <= integral.height && y < yEnd; y += stepY) {
            for (int x = 0; x + winWidth <= integral.width; x += stepX) {
                if (classify(integral, x, y, winWidth, winHeight))
                    found.push_back(Rect{ x, y, winWidth, winHeight });
            }
        }
    }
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
