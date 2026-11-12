#include "Utils.h"
#include <iostream>
#include <exception>

namespace Utils {

    cv::Mat loadImage(const std::string& path) {
        cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
        if (img.empty()) {
            throw std::invalid_argument("couldn't read image");
        }
        return img;
    }

    cv::Mat convertColorSpace(const cv::Mat& src, int conversion_code) {
        cv::Mat dst;
        cv::cvtColor(src, dst, conversion_code);
        return dst;
    }
}