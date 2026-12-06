#pragma once

#include <opencv2/opencv.hpp>

class Pixel {
private:
    int x_;
    int y_;

public:
    Pixel(int x, int y) : x_(x), y_(y) {}

    int x() const {
        return x_;
    }

    int y() const {
        return y_;
    }

    bool isInsideImage(int width, int height) const {
        return x_ >= 0 && x_ < width && y_ >= 0 && y_ < height;
    }

    Pixel getNeighbor(int dx, int dy) const {
        return Pixel(x_ + dx, y_ + dy);
    }

    int getValue(const cv::Mat& image) const {
        return image.at<uchar>(y_, x_);
    }
};
