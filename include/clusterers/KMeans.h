#pragma once

#include "Clusterer.h"
#include <random>
#include <vector>

class KMeans : public Clusterer {
private:
    int k_;
    int max_iterations_;
    float epsilon_;

    cv::Mat initializeCentroids(const cv::Mat& features, std::mt19937& random_generator);
    int findNearestCluster(const cv::Mat& pixel, const cv::Mat& centroids);
    bool updatePixelLabel(cv::Mat& labels, int pixel, int cluster);
    bool assignClusters(const cv::Mat& features, const cv::Mat& centroids, cv::Mat& labels);
    cv::Mat calculateNewCentroids(const cv::Mat& features, const cv::Mat& labels, std::mt19937& random_generator);
    void addFeaturesToCentroids(const cv::Mat& features, const cv::Mat& labels, cv::Mat& centroids, std::vector<int>& cluster_sizes);
    void calculateAverageCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes);
    void initializeEmptyCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes, const cv::Mat& features, std::mt19937& random_generator);
    float calculateMaxCentroidShift(const cv::Mat& old_centroids, const cv::Mat& new_centroids);

public:
    KMeans(int k, int max_iterations = 100, float epsilon = 1e-4);
    
    cv::Mat fit(const cv::Mat& features) override;
};