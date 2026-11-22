#include "Clusterer.h"
#include <cmath>
#include <limits>

float Clusterer::calculateDistance(const cv::Mat& first, const cv::Mat& second) {
    float distance = 0.0f;
    for (int i = 0; i < first.cols; ++i) {
        float difference = first.at<float>(0, i) - second.at<float>(0, i);
        distance += difference * difference;
    }
    return std::sqrt(distance);
}

int Clusterer::findNearestCenter(const cv::Mat& pixel, const cv::Mat& centers) {
    float min_distance = std::numeric_limits<float>::max();
    int nearest_center = -1;

    for (int i = 0; i < centers.rows; ++i) {
        float distance = calculateDistance(pixel, centers.row(i));
        if (distance < min_distance) {
            min_distance = distance;
            nearest_center = i;
        }
    }
    return nearest_center;
}