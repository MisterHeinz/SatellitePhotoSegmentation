#pragma once

#include <opencv2/opencv.hpp>

class Clusterer {
public:
    virtual ~Clusterer() = default;
    virtual cv::Mat fit(const cv::Mat& features) = 0;
protected:
    static float squaredDistance(const float* first, const float* second, int dimensions);
    static int findNearestCenter(const float* pixel, const cv::Mat& centers);
};