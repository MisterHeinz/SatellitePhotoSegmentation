#pragma once

#include "Clusterer.h"
#include <random>
#include <vector>

class KMeans : public Clusterer {
private:
    const int CLUSTERS = 5;
    const int MAX_ITERATIONS = 100;
    const float EPSILON = 1e-4;
    const float EPSILON_SQUARED = EPSILON * EPSILON;
    const int RANDOM_SEED = 42;
    const int INITIAL_LABEL = -1;

    cv::Mat initializeCentroids(const cv::Mat& features, std::mt19937& random_generator);
    bool updatePixelLabel(cv::Mat& labels, int pixel, int cluster);
    bool assignClusters(const cv::Mat& features, const cv::Mat& centroids, cv::Mat& labels);
    cv::Mat calculateNewCentroids(const cv::Mat& features, const cv::Mat& labels, std::mt19937& random_generator);
    void addFeaturesToCentroids(const cv::Mat& features, const cv::Mat& labels, cv::Mat& centroids, std::vector<int>& cluster_sizes);
    void calculateAverageCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes);
    void initializeEmptyCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes, const cv::Mat& features, std::mt19937& random_generator);
    float calculateMaxCentroidShiftSquared(const cv::Mat& old_centroids, const cv::Mat& new_centroids);

public:
    KMeans() {};
    
    cv::Mat fit(const cv::Mat& features) override;
};