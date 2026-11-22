#pragma once

#include <opencv2/opencv.hpp>

class Clusterer {
public:
    virtual ~Clusterer() = default;
    virtual cv::Mat fit(const cv::Mat& features) = 0;
protected:
    static float calculateDistance(const cv::Mat& first, const cv::Mat& second);
    static int findNearestCenter(const cv::Mat& pixel, const cv::Mat& centers);
};