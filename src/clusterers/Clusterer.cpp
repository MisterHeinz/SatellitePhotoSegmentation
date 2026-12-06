#include "Clusterer.h"
#include <limits>

Clusterer::Clusterer(const cv::Mat& features) {
    features_ = features;
}

float Clusterer::squaredDistance(const float* first, const float* second, int dimensions) {
    float distance = 0.0f;
    for (int i = 0; i < dimensions; ++i) {
        float difference = first[i] - second[i];
        distance += difference * difference;
    }
    return distance;
}

int Clusterer::findNearestCenter(const float* pixel, const cv::Mat& centers) {
    float min_distance_sq = std::numeric_limits<float>::max();
    int nearest_center = -1;

    for (int i = 0; i < centers.rows; ++i) {
        float distance_sq = squaredDistance(pixel, centers.ptr<float>(i), centers.cols);
        if (distance_sq < min_distance_sq) {
            min_distance_sq = distance_sq;
            nearest_center = i;
        }
    }
    return nearest_center;
}