#pragma once

#include "Clusterer.h"
#include <vector>

class MeanShift : public Clusterer {
private:
    float bandwidth_;
    int max_iterations_;
    float epsilon_;
    int num_samples_;

    cv::Mat shiftToMode(const cv::Mat& features, cv::Mat point);
    cv::Mat getMeanOfNeighbors(const cv::Mat& features, const cv::Mat& point);
    int getStep(const cv::Mat& features, int num_samples);
    bool isNewMode(const cv::Mat& mode, const std::vector<cv::Mat>& modes);
    
    std::vector<cv::Mat> findModes(const cv::Mat& features, int num_samples);

public:
    MeanShift(float bandwidth = 0.15f, int max_iterations = 15, float epsilon = 1e-3f, int num_samples = 1000);
    cv::Mat fit(const cv::Mat& features) override;
};