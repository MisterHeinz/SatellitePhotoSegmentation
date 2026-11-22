#pragma once

#include "Clusterer.h"
#include <vector>

class MeanShift : public Clusterer {
private:
    float bandwidth_;
    int max_iterations_;
    float epsilon_;
    int num_samples_;

    cv::Mat shiftToMode(const cv::Mat& features, cv::Mat point) const;
    std::vector<cv::Mat> findModes(const cv::Mat& features, int num_samples) const;

public:
    MeanShift(float bandwidth = 0.15f, int max_iterations = 30, float epsilon = 1e-3f, int num_samples = 3000);
    cv::Mat fit(const cv::Mat& features) override;
};