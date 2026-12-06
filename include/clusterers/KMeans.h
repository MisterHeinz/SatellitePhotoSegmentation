#pragma once

#include "Clusterer.h"
#include <random>
#include <vector>

class KMeans : public Clusterer {
private:
    const int CLUSTERS_NUMBER = 5;
    const int MAX_ITERATIONS = 100;
    const float EPSILON = 1e-4;
    const float EPSILON_SQUARED = EPSILON * EPSILON;
    const int RANDOM_SEED = 42;
    const int INITIAL_LABEL = -1;

    cv::Mat labels_;
    std::mt19937 random_generator_;

    cv::Mat initializeCentroids();
    bool updatePixelLabel(int pixel, int cluster);
    bool assignClusters(const cv::Mat& centroids);
    cv::Mat calculateNewCentroids();
    void addFeaturesToCentroids(cv::Mat& centroids, std::vector<int>& cluster_sizes);
    void calculateAverageCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes);
    void initializeEmptyCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes);
    float calculateMaxCentroidShiftSquared(const cv::Mat& old_centroids, const cv::Mat& new_centroids);

public:
    KMeans(const cv::Mat& features) : Clusterer(features), random_generator_(RANDOM_SEED) {}
    cv::Mat fit() override;
};