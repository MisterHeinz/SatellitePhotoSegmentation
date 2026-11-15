#pragma once

#include <opencv2/opencv.hpp>
#include <string>

const float X_AXIS_SHRINKAGE_MULTIPLIER = 0.25f;
const float Y_AXIS_SHRINKAGE_MULTIPLIER = 0.25f;
const int GRAY_CONVERSION_CODE = cv::COLOR_BGR2GRAY;

namespace Utils {
    cv::Mat loadImage(const std::string& path);
    cv::Mat convertToHSV(const cv::Mat& src);
    cv::Mat shrinkImage(const cv::Mat& original);
    cv::Mat getGrayImage(const cv::Mat& original);
}