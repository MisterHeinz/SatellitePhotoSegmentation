#pragma once

#include "Clusterer.h"
#include <vector>

class MeanShift : public Clusterer {
private:
    const float BANDWIDTH = 0.15f;
    const float BANDWIDTH_SQUARED = BANDWIDTH * BANDWIDTH;
    const int MAX_ITERATIONS = 15;
    const float EPSILON = 1e-3f;
    const float EPSILON_SQUARED = EPSILON * EPSILON;
    const int NUM_SAMPLES = 2000;
    const int SEARCH_STEP = 5;
    const unsigned int MIN_THREADS = 1;
    const int ACTUAL_SAMPLES = std::min(NUM_SAMPLES, num_points_);

    cv::Mat candidates_;
    int step_ = 1;
    int total_samples_ = 0;

    bool stepTowardsMode(std::vector<float>& current, std::vector<float>& next);
    cv::Mat shiftToMode(const cv::Mat& point);
    bool getMeanOfNeighbors(const std::vector<float>& point, std::vector<float>& mean);
    int getStep(int num_samples);
    bool isNewMode(const cv::Mat& mode, const std::vector<cv::Mat>& modes);
    std::vector<cv::Mat> findModes(int num_samples);

    cv::Mat buildCandidates();
    int countSamples();
    int computeNumThreads();
    void processSampleRange(int start_sample, int end_sample, std::vector<cv::Mat>& thread_mode);
    std::vector<std::vector<cv::Mat>> runWorkers();
    std::vector<cv::Mat> mergeModes(const std::vector<std::vector<cv::Mat>>& thread_modes);
    cv::Mat assignLabels(const cv::Mat& modes_mat);

public:
    MeanShift(const cv::Mat& features) : Clusterer(features) {}
    cv::Mat fit() override;
};