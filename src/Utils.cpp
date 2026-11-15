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

    cv::Mat convertToHSV(const cv::Mat& src) {
        cv::Mat dst;
        cv::cvtColor(src, dst, cv::COLOR_BGR2HSV);
        return dst;
    }

    cv::Mat shrinkImage(const cv::Mat& original){
        cv::Mat small_image;
        cv::resize(original, small_image, cv::Size(), X_AXIS_SHRINKAGE_MULTIPLIER, Y_AXIS_SHRINKAGE_MULTIPLIER);
        return small_image;
    }   

    cv::Mat getGrayImage(const cv::Mat& original){
        cv::Mat gray_image;
        cv::cvtColor(original, gray_image, GRAY_CONVERSION_CODE);
        return gray_image;
    }
}