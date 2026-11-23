#pragma once

#include "Clusterer.h"
#include <vector>

class MeanShift : public Clusterer {
private:
    float bandwidth_;
    int max_iterations_;
    float epsilon_;
    int num_samples_;

    cv::Mat shiftToMode(const cv::Mat& candidates, const cv::Mat& point);
    bool getMeanOfNeighbors(const cv::Mat& candidates, const std::vector<float>& point, std::vector<float>& mean);
    int getStep(const cv::Mat& features, int num_samples);
    bool isNewMode(const cv::Mat& mode, const std::vector<cv::Mat>& modes);

    std::vector<cv::Mat> findModes(const cv::Mat& features, int num_samples);

public:
    MeanShift(float bandwidth = 0.15f, int max_iterations = 15, float epsilon = 1e-3f, int num_samples = 2000);
    cv::Mat fit(const cv::Mat& features) override;
};