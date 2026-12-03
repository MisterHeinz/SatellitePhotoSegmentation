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

    bool stepTowardsMode(const cv::Mat& candidates, std::vector<float>& current, std::vector<float>& next, int feature_count);
    cv::Mat shiftToMode(const cv::Mat& candidates, const cv::Mat& point);
    bool getMeanOfNeighbors(const cv::Mat& candidates, const std::vector<float>& point, std::vector<float>& mean);
    int getStep(const cv::Mat& features, int num_samples);
    bool isNewMode(const cv::Mat& mode, const std::vector<cv::Mat>& modes);
    std::vector<cv::Mat> findModes(const cv::Mat& features, int num_samples);

    cv::Mat buildCandidates(const cv::Mat& features);
    int countSamples(const cv::Mat& features, int step);
    int computeNumThreads(int total_samples);
    void processSampleRange(const cv::Mat& candidates, const cv::Mat& features, int step, int start_sample, int end_sample, std::vector<cv::Mat>& thread_mode);
    std::vector<std::vector<cv::Mat>> runWorkers(const cv::Mat& candidates, const cv::Mat& features, int total_samples, int step, int num_threads);
    std::vector<cv::Mat> mergeModes(const std::vector<std::vector<cv::Mat>>& thread_modes, int total_samples);
    cv::Mat assignLabels(const cv::Mat& features, const cv::Mat& modes_mat);

public:
    cv::Mat fit(const cv::Mat& features) override;
};