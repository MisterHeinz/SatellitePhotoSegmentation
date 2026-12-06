#pragma once

#include <opencv2/opencv.hpp>

class Clusterer {
public:
    Clusterer(const cv::Mat& features);
    virtual ~Clusterer() = default;
    virtual cv::Mat fit() = 0;
protected:
    cv::Mat features_;
    float squaredDistance(const float* first, const float* second, int dimensions);
    int findNearestCenter(const float* pixel, const cv::Mat& centers);
};