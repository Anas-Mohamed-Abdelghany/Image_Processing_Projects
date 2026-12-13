#include "ImageOps.h"

#include <QImage>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fr {
namespace {

// 5 x 7 bitmap font: only the characters a face label can contain.
struct Glyph {
    char c;
    unsigned char rows[7]; // low 5 bits of every row, bit 4 = leftmost pixel
};

const Glyph kFont[] = {
    {'A', {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}},
    {'B', {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}},
    {'C', {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}},
    {'D', {0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E}},
    {'E', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}},
    {'F', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}},
    {'G', {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}},
    {'H', {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}},
    {'I', {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x1F}},
    {'J', {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C}},
    {'K', {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}},
    {'L', {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}},
    {'M', {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}},
    {'N', {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11}},
    {'O', {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}},
    {'P', {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}},
    {'Q', {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}},
    {'R', {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}},
    {'S', {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}},
    {'T', {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}},
    {'U', {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}},
    {'V', {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}},
    {'W', {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}},
    {'X', {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}},
    {'Y', {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}},
    {'Z', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}},
    {'0', {0x0E, 0x13, 0x15, 0x15, 0x15, 0x19, 0x0E}},
    {'1', {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}},
    {'2', {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F}},
    {'3', {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E}},
    {'4', {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}},
    {'5', {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}},
    {'6', {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}},
    {'7', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}},
    {'8', {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}},
    {'9', {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}},
    {'-', {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00}},
    {'.', {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}},
    {'_', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F}},
    {':', {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00}},
    {'?', {0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04}},
    {' ', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
};

const Glyph* findGlyph(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    for (const Glyph& glyph : kFont) {
        if (glyph.c == c) return &glyph;
    }
    return nullptr;
}

unsigned char blend(unsigned char a, unsigned char b, int alpha) {
    const int value = (a * (255 - alpha) + b * alpha) / 255;
    return static_cast<unsigned char>(std::max(0, std::min(255, value)));
}

} // namespace

Image loadImage(const std::string& path) {
    QImage loaded(QString::fromStdString(path));
    if (loaded.isNull()) return Image();
    loaded = loaded.convertToFormat(QImage::Format_RGB888);

    Image out;
    out.width = loaded.width();
    out.height = loaded.height();
    out.pixels.resize(static_cast<size_t>(out.width) * out.height * 3);
    for (int y = 0; y < out.height; ++y) {
        const unsigned char* line = loaded.constScanLine(y);
        std::memcpy(out.pixels.data() + static_cast<size_t>(y) * out.width * 3, line,
                    static_cast<size_t>(out.width) * 3);
    }
    return out;
}

GrayImage toGray(const Image& source) {
    GrayImage out;
    if (source.empty()) return out;
    out.width = source.width;
    out.height = source.height;
    out.pixels.resize(static_cast<size_t>(out.width) * out.height);
    for (int y = 0; y < source.height; ++y) {
        const unsigned char* src = source.at(0, y);
        unsigned char* dst = &out.pixels[static_cast<size_t>(y) * out.width];
        for (int x = 0; x < source.width; ++x) {
            // ITU-R BT.601 luma weights.
            const int value = (src[x * 3] * 299 + src[x * 3 + 1] * 587 + src[x * 3 + 2] * 114) / 1000;
            dst[x] = static_cast<unsigned char>(std::min(255, value));
        }
    }
    return out;
}

Image toRgb(const GrayImage& source) {
    Image out;
    if (source.empty()) return out;
    out.width = source.width;
    out.height = source.height;
    out.pixels.resize(static_cast<size_t>(out.width) * out.height * 3);
    for (int y = 0; y < source.height; ++y) {
        for (int x = 0; x < source.width; ++x) {
            unsigned char* dst = out.at(x, y);
            const unsigned char value = source.at(x, y);
            dst[0] = value;
            dst[1] = value;
            dst[2] = value;
        }
    }
    return out;
}

GrayImage resizeGray(const GrayImage& source, int width, int height) {
    GrayImage out;
    if (source.empty() || width <= 0 || height <= 0) return out;
    if (source.width == width && source.height == height) return source;

    out.width = width;
    out.height = height;
    out.pixels.resize(static_cast<size_t>(width) * height);

    const double scaleX = static_cast<double>(source.width) / width;
    const double scaleY = static_cast<double>(source.height) / height;
    for (int y = 0; y < height; ++y) {
        const double srcY = (y + 0.5) * scaleY - 0.5;
        int y0 = static_cast<int>(std::floor(srcY));
        const double fy = srcY - y0;
        y0 = std::max(0, std::min(source.height - 1, y0));
        const int y1 = std::max(0, std::min(source.height - 1, y0 + 1));
        for (int x = 0; x < width; ++x) {
            const double srcX = (x + 0.5) * scaleX - 0.5;
            int x0 = static_cast<int>(std::floor(srcX));
            const double fx = srcX - x0;
            x0 = std::max(0, std::min(source.width - 1, x0));
            const int x1 = std::max(0, std::min(source.width - 1, x0 + 1));

            const double top = source.at(x0, y0) * (1.0 - fx) + source.at(x1, y0) * fx;
            const double bottom = source.at(x0, y1) * (1.0 - fx) + source.at(x1, y1) * fx;
            const double value = top * (1.0 - fy) + bottom * fy;
            out.at(x, y) = static_cast<unsigned char>(std::max(0.0, std::min(255.0, value + 0.5)));
        }
    }
    return out;
}

GrayImage cropGray(const GrayImage& source, const Rect& roi) {
    GrayImage out;
    if (source.empty() || roi.empty()) return out;
    const int x0 = std::max(0, roi.x);
    const int y0 = std::max(0, roi.y);
    const int x1 = std::min(source.width, roi.right());
    const int y1 = std::min(source.height, roi.bottom());
    if (x1 - x0 < 1 || y1 - y0 < 1) return out;

    out.width = x1 - x0;
    out.height = y1 - y0;
    out.pixels.resize(static_cast<size_t>(out.width) * out.height);
    for (int y = 0; y < out.height; ++y) {
        std::memcpy(&out.pixels[static_cast<size_t>(y) * out.width],
                    &source.pixels[static_cast<size_t>(y0 + y) * source.width + x0],
                    static_cast<size_t>(out.width));
    }
    return out;
}

GrayImage padReplicate(const GrayImage& source, int border) {
    if (source.empty() || border <= 0) return source;
    GrayImage out;
    out.width = source.width + border * 2;
    out.height = source.height + border * 2;
    out.pixels.resize(static_cast<size_t>(out.width) * out.height);
    for (int y = 0; y < out.height; ++y) {
        const int srcY = std::max(0, std::min(source.height - 1, y - border));
        for (int x = 0; x < out.width; ++x) {
            const int srcX = std::max(0, std::min(source.width - 1, x - border));
            out.at(x, y) = source.at(srcX, srcY);
        }
    }
    return out;
}

void equalizeHistogram(GrayImage& image) {
    if (image.empty()) return;
    long long histogram[256] = {0};
    for (unsigned char value : image.pixels) ++histogram[value];

    const double total = static_cast<double>(image.pixels.size());
    double cdf[256] = {0.0};
    double running = 0.0;
    double cdfMin = -1.0;
    for (int i = 0; i < 256; ++i) {
        running += histogram[i];
        cdf[i] = running;
        if (cdfMin < 0.0 && histogram[i] > 0) cdfMin = running;
    }
    if (cdfMin < 0.0 || total - cdfMin < 1e-9) return;

    unsigned char table[256];
    for (int i = 0; i < 256; ++i) {
        const double value = (cdf[i] - cdfMin) / (total - cdfMin) * 255.0;
        table[i] = static_cast<unsigned char>(std::max(0.0, std::min(255.0, value + 0.5)));
    }
    for (unsigned char& value : image.pixels) value = table[value];
}

void drawRect(Image& target, const Rect& box, unsigned char r, unsigned char g,
              unsigned char b, int thickness) {
    if (target.empty() || box.empty()) return;
    const int t = std::max(1, thickness);
    const int x0 = std::max(0, box.x);
    const int y0 = std::max(0, box.y);
    const int x1 = std::min(target.width - 1, box.right() - 1);
    const int y1 = std::min(target.height - 1, box.bottom() - 1);
    if (x1 < x0 || y1 < y0) return;

    for (int y = y0; y <= y1; ++y) {
        const bool horizontal = (y - y0) < t || (y1 - y) < t;
        for (int x = x0; x <= x1; ++x) {
            const bool vertical = (x - x0) < t || (x1 - x) < t;
            if (!horizontal && !vertical) continue;
            unsigned char* pixel = target.at(x, y);
            pixel[0] = r;
            pixel[1] = g;
            pixel[2] = b;
        }
    }
}

void drawText(Image& target, int x, int y, const std::string& text,
              unsigned char r, unsigned char g, unsigned char b, int scale) {
    if (target.empty() || text.empty()) return;
    const int s = std::max(1, scale);
    int penX = x;
    for (char c : text) {
        const Glyph* glyph = findGlyph(c);
        if (!glyph) {
            penX += 6 * s;
            continue;
        }
        for (int row = 0; row < 7; ++row) {
            for (int column = 0; column < 5; ++column) {
                if ((glyph->rows[row] & (1 << (4 - column))) == 0) continue;
                for (int dy = 0; dy < s; ++dy) {
                    for (int dx = 0; dx < s; ++dx) {
                        const int px = penX + column * s + dx;
                        const int py = y + row * s + dy;
                        if (px < 0 || py < 0 || px >= target.width || py >= target.height) continue;
                        unsigned char* pixel = target.at(px, py);
                        pixel[0] = blend(pixel[0], r, 255);
                        pixel[1] = blend(pixel[1], g, 255);
                        pixel[2] = blend(pixel[2], b, 255);
                    }
                }
            }
        }
        penX += 6 * s;
    }
}

} // namespace fr
