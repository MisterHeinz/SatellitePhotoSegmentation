#pragma once

#include <opencv2/opencv.hpp>
#include <string>

namespace Utils {
    cv::Mat loadImage(const std::string& path);
    cv::Mat convertColorSpace(const cv::Mat& src, int conversion_code);
}