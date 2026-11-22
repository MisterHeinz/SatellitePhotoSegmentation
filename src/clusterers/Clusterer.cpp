#include "Clusterer.h"
#include <cmath>

float Clusterer::calculateDistance(const cv::Mat& first, const cv::Mat& second) {
    float distance = 0.0f;
    for (int i = 0; i < first.cols; ++i) {
        float difference = first.at<float>(0, i) - second.at<float>(0, i);
        distance += difference * difference;
    }
    return std::sqrt(distance);
}