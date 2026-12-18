#include "FaceRecognitionLogic.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <random>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

namespace fr {
namespace {

const std::set<std::string> kImageExtensions = {
    ".pgm", ".ppm", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"};

bool isImageFile(const fs::path& p) {
    if (!fs::is_regular_file(p)) return false;
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return kImageExtensions.count(ext) > 0;
}

bool naturalLess(const std::string& a, const std::string& b);

std::vector<fs::path> imagesInDirectory(const fs::path& dir) {
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!ec && isImageFile(entry.path())) out.push_back(entry.path());
    }
    std::sort(out.begin(), out.end(), [](const fs::path& a, const fs::path& b) {
        return naturalLess(a.filename().string(), b.filename().string());
    });
    return out;
}

// "s2" sorts before "s10" (plain string compare puts "s10" first).
bool naturalLess(const std::string& a, const std::string& b) {
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() && j < b.size()) {
        const bool digitA = std::isdigit(static_cast<unsigned char>(a[i])) != 0;
        const bool digitB = std::isdigit(static_cast<unsigned char>(b[j])) != 0;
        if (digitA && digitB) {
            size_t endA = i;
            size_t endB = j;
            while (endA < a.size() && std::isdigit(static_cast<unsigned char>(a[endA]))) ++endA;
            while (endB < b.size() && std::isdigit(static_cast<unsigned char>(b[endB]))) ++endB;
            std::string numA = a.substr(i, endA - i);
            std::string numB = b.substr(j, endB - j);
            const size_t firstA = numA.find_first_not_of('0');
            const size_t firstB = numB.find_first_not_of('0');
            numA = firstA == std::string::npos ? std::string("0") : numA.substr(firstA);
            numB = firstB == std::string::npos ? std::string("0") : numB.substr(firstB);
            if (numA.size() != numB.size()) return numA.size() < numB.size();
            if (numA != numB) return numA < numB;
            i = endA;
            j = endB;
            continue;
        }
        if (a[i] != b[j]) return a[i] < b[j];
        ++i;
        ++j;
    }
    return a.size() < b.size();
}

struct SubjectFolder {
    std::string name;
    std::vector<fs::path> images;
};

// Label taken from a file name when the folder is flat: "12_face.png" -> "12".
std::string flatLabelOf(const fs::path& file) {
    std::string stem = file.stem().string();
    size_t cut = stem.find_first_of("_-.");
    if (cut != std::string::npos) stem = stem.substr(0, cut);
    return stem.empty() ? std::string("unknown") : stem;
}

std::vector<SubjectFolder> scanSubjects(const fs::path& root, std::string& error) {
    std::vector<SubjectFolder> subjects;
    if (!fs::exists(root) || !fs::is_directory(root)) {
        error = "Dataset folder does not exist: " + root.string();
        return subjects;
    }

    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        if (ec || !entry.is_directory()) continue;
        std::vector<fs::path> images = imagesInDirectory(entry.path());
        if (!images.empty()) subjects.push_back({entry.path().filename().string(), images});
    }

    // Some archives wrap everything in one extra folder (att_faces/att_faces/...).
    if (subjects.empty()) {
        for (const auto& entry : fs::directory_iterator(root, ec)) {
            if (ec || !entry.is_directory()) continue;
            std::vector<SubjectFolder> nested = scanSubjects(entry.path(), error);
            if (!nested.empty()) {
                subjects = std::move(nested);
                break;
            }
        }
    }

    // Flat folder: group images by the label prefix in the file name.
    if (subjects.empty()) {
        std::vector<fs::path> files = imagesInDirectory(root);
        std::vector<std::string> order;
        std::vector<SubjectFolder> grouped;
        for (const auto& f : files) {
            std::string label = flatLabelOf(f);
            auto it = std::find(order.begin(), order.end(), label);
            size_t index = static_cast<size_t>(std::distance(order.begin(), it));
            if (it == order.end()) {
                order.push_back(label);
                grouped.push_back({label, {}});
            }
            grouped[index].images.push_back(f);
        }
        subjects = std::move(grouped);
        if (!subjects.empty()) error.clear(); // flat layout is acceptable
    }

    std::sort(subjects.begin(), subjects.end(),
              [](const SubjectFolder& a, const SubjectFolder& b) {
                  return naturalLess(a.name, b.name);
              });
    return subjects;
}

} // namespace

GrayImage DatasetLoader::preprocess(const GrayImage& src, int width, int height, bool equalize) {
    if (src.empty() || width <= 0 || height <= 0) return GrayImage();
    GrayImage resized = resizeGray(src, width, height);
    if (equalize) equalizeHistogram(resized);
    return resized;
}

Image DatasetLoader::loadOriginal(const std::string& path, const GrayImage& fallback) {
    if (!path.empty()) {
        Image raw = loadImage(path);
        if (!raw.empty()) return raw;
    }
    return toRgb(fallback);
}

bool DatasetLoader::load(const std::string& rootPath,
                         const Config& config,
                         FaceDataset& out,
                         std::string& error,
                         const LogFn& log) {
    out = FaceDataset();
    error.clear();

    if (config.width < 16 || config.height < 16) {
        error = "Image size must be at least 16 x 16.";
        return false;
    }
    if (config.trainPercent < 1 || config.trainPercent > 99) {
        error = "Training share must be between 1 % and 99 % of each subject.";
        return false;
    }

    std::vector<SubjectFolder> subjects = scanSubjects(rootPath, error);
    if (subjects.empty()) {
        if (error.empty())
            error = "No images found in the dataset folder. Expected subject sub-folders "
                    "or files named <label>_<index>.jpg.";
        return false;
    }

    int impostors = std::min(config.impostorSubjects, static_cast<int>(subjects.size()) - 2);
    impostors = std::max(0, impostors);
    const int knownCount = static_cast<int>(subjects.size()) - impostors;
    if (knownCount < 2) {
        error = "Need at least 2 known subjects (and 1 image each).";
        return false;
    }

    out.rootPath = rootPath;
    out.width = config.width;
    out.height = config.height;
    out.knownSubjectCount = knownCount;
    out.impostorSubjectCount = impostors;
    out.labelNames.reserve(knownCount);
    for (int i = 0; i < knownCount; ++i) out.labelNames.push_back(subjects[i].name);

    std::mt19937 rng(config.seed);
        FaceDetector detector;
    std::string cascadeError;
    if (!detector.loadCascade(FaceDetector::defaultCascadePath(), cascadeError)) {
        error = cascadeError;
        return false;
    }
    for (int s = 0; s < static_cast<int>(subjects.size()); ++s) {
        const SubjectFolder& subject = subjects[s];
        std::vector<size_t> indices(subject.images.size());
        for (size_t i = 0; i < indices.size(); ++i) indices[i] = i;
        std::shuffle(indices.begin(), indices.end(), rng);

        const bool isImpostor = (s >= knownCount);
        size_t trainCount = 0;
        if (!isImpostor) {
            const size_t total = indices.size();
            if (total <= 1) {
                trainCount = total;
            } else {
                // Round the requested share up to at least one image and keep
                // at least one image of every subject for the test set.
                const double share = static_cast<double>(config.trainPercent) / 100.0;
                trainCount = static_cast<size_t>(std::lround(static_cast<double>(total) * share));
                trainCount = std::max<size_t>(1, std::min(trainCount, total - 1));
            }
        }

        for (size_t k = 0; k < indices.size(); ++k) {
            const fs::path& file = subject.images[indices[k]];
            const Image raw = loadImage(file.string());
            if (raw.empty()) {
                if (log) log("Skip unreadable image: " + file.string());
                continue;
            }
            DetectionResult det = detector.detect(ImageData{raw, file.string()},
                                                   config.width, config.height);
            if (det.faceBoxes.empty()) {
                if (log) log("No face found, skipped: " + file.string());
                continue;
            }
                        const GrayImage prepared =
                preprocess(cropGray(toGray(raw), det.faceBoxes.front()),
                           config.width, config.height, config.equalizeHistogram);
            if (prepared.empty()) {
                if (log) log("Skip unsupported image: " + file.string());
                continue;
            }

            if (!isImpostor && k < trainCount) {
                out.trainImages.push_back(prepared);
                out.trainLabels.push_back(s);
                out.trainPaths.push_back(file.string());
            } else {
                out.testImages.push_back(prepared);
                out.testLabels.push_back(isImpostor ? -1 : s);
                out.testPaths.push_back(file.string());
            }
        }
    }

    if (out.trainImages.empty()) {
        error = "No training images were loaded. Lower the training share or check the images.";
        return false;
    }
    if (out.testImages.empty()) {
        error = "No test images were loaded. Add more images per subject.";
        return false;
    }

    if (impostors == 0 && log)
        log("Warning: no impostor subjects selected, so every test image belongs to a "
            "known subject. FP and TN stay 0 and the ROC curve becomes a straight "
            "line - raise 'Impostor subjects'.");

    if (log) {
        std::ostringstream os;
        os << "Loaded dataset: " << subjects.size() << " subjects (" << knownCount
           << " known, " << impostors << " impostors), " << out.trainImages.size()
           << " train / " << out.testImages.size() << " test images, "
           << config.width << "x" << config.height;
        log(os.str());
    }
    return true;
}

} // namespace fr
