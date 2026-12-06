#pragma once

#include <opencv2/opencv.hpp>
#include <string>

namespace Utils {
    cv::Mat loadImage(const std::string& path);
    cv::Mat blurImage(const cv::Mat& src);
    cv::Mat convertToHSV(const cv::Mat& src);
    cv::Mat getGrayImage(const cv::Mat& original);
    cv::Mat colorizeClusters(const cv::Mat& labels, int);
    cv::Mat reshapeLabelsToMap(const cv::Mat& flat_labels, const cv::Size& image_size);
    int getNumberOfClusters(const cv::Mat& labels);
}