#pragma once

#include <string>
#include <vector>

// Small image layer written for this project. It replaces the OpenCV matrix
// type and the image operations the pipeline needs (no OpenCV code is used).
namespace fr {

struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;

    int right() const { return x + width; }
    int bottom() const { return y + height; }
    long long area() const { return static_cast<long long>(width) * height; }
    bool empty() const { return width <= 0 || height <= 0; }
};

// 8-bit RGB image, pixels stored row by row.
struct Image {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels; // width * height * 3

    bool empty() const { return width <= 0 || height <= 0 || pixels.empty(); }
    unsigned char* at(int x, int y) {
        return &pixels[(static_cast<size_t>(y) * width + x) * 3];
    }
    const unsigned char* at(int x, int y) const {
        return &pixels[(static_cast<size_t>(y) * width + x) * 3];
    }
};

// 8-bit grayscale image, pixels stored row by row.
struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels; // width * height

    bool empty() const { return width <= 0 || height <= 0 || pixels.empty(); }
    unsigned char& at(int x, int y) {
        return pixels[static_cast<size_t>(y) * width + x];
    }
    unsigned char at(int x, int y) const {
        return pixels[static_cast<size_t>(y) * width + x];
    }
};

// Reads a PNG, JPEG, BMP, PGM or PPM file into an 8-bit RGB image.
// The file decoding uses Qt's image reader; every pixel operation below is
// written here.
Image loadImage(const std::string& path);

GrayImage toGray(const Image& source);
Image toRgb(const GrayImage& source);

// Bilinear resize to an exact width x height.
GrayImage resizeGray(const GrayImage& source, int width, int height);

// Copies one rectangle. Boxes outside the source are clipped.
GrayImage cropGray(const GrayImage& source, const Rect& roi);

// Repeats the border pixels to grow the image on all four sides.
GrayImage padReplicate(const GrayImage& source, int border);

// Standard histogram equalization over the 0..255 range.
void equalizeHistogram(GrayImage& image);

void drawRect(Image& target, const Rect& box, unsigned char r, unsigned char g,
              unsigned char b, int thickness = 2);

// 5 x 7 bitmap font, drawn with the given pixel scale.
void drawText(Image& target, int x, int y, const std::string& text,
              unsigned char r, unsigned char g, unsigned char b, int scale = 2);

} // namespace fr
