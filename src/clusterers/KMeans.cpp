#include "KMeans.h"

#include <iostream>
#include <cstring>

cv::Mat KMeans::initializeCentroids(const cv::Mat& features, std::mt19937& random_generator) {
    int num_pixels = features.rows;
    int num_features = features.cols;
    cv::Mat centroids(CLUSTERS, num_features, CV_32F);
    std::uniform_int_distribution<int> random_pixel(0, num_pixels - 1);

    for (int cluster = 0; cluster < CLUSTERS; ++cluster) {
        int pixel = random_pixel(random_generator);
        std::memcpy(centroids.ptr<float>(cluster), features.ptr<float>(pixel), num_features * sizeof(float));
    }
    return centroids;
}

bool KMeans::updatePixelLabel(cv::Mat& labels, int pixel, int cluster) {
    if (labels.at<int>(pixel, 0) == cluster) return false;
    labels.at<int>(pixel, 0) = cluster;
    return true;
}

bool KMeans::assignClusters(const cv::Mat& features, const cv::Mat& centroids, cv::Mat& labels) {
    bool labels_changed = false;
    for (int pixel = 0; pixel < features.rows; ++pixel) {
        int nearest_cluster = findNearestCenter(features.ptr<float>(pixel), centroids);
        if (updatePixelLabel(labels, pixel, nearest_cluster)) {
            labels_changed = true;
        }
    }
    return labels_changed;
}

void KMeans::addFeaturesToCentroids(const cv::Mat& features, const cv::Mat& labels, cv::Mat& centroids, std::vector<int>& cluster_sizes) {
    int num_features = features.cols;
    for (int pixel = 0; pixel < features.rows; ++pixel) {
        int cluster = labels.at<int>(pixel, 0);
        const float* feature_ptr = features.ptr<float>(pixel);
        float* centroid_ptr = centroids.ptr<float>(cluster);
        for (int feature = 0; feature < num_features; ++feature) {
            centroid_ptr[feature] += feature_ptr[feature];
        }
        cluster_sizes[cluster]++;
    }
}

void KMeans::calculateAverageCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes) {
    for (int cluster = 0; cluster < CLUSTERS; ++cluster) {
        if (cluster_sizes[cluster] > 0) {
            float* centroid_ptr = centroids.ptr<float>(cluster);
            for (int feature = 0; feature < centroids.cols; ++feature) {
                centroid_ptr[feature] /= static_cast<float>(cluster_sizes[cluster]);
            }
        }
    }
}

void KMeans::initializeEmptyCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes, const cv::Mat& features, std::mt19937& random_generator) {
    std::uniform_int_distribution<int> random_pixel(0, features.rows - 1);
    int num_features = features.cols;
    for (int cluster = 0; cluster < CLUSTERS; ++cluster) {
        if (cluster_sizes[cluster] == 0) {
            int pixel = random_pixel(random_generator);
            std::memcpy(centroids.ptr<float>(cluster), features.ptr<float>(pixel), num_features * sizeof(float));
        }
    }
}

cv::Mat KMeans::calculateNewCentroids(const cv::Mat& features, const cv::Mat& labels, std::mt19937& random_generator) {
    cv::Mat new_centroids = cv::Mat::zeros(CLUSTERS, features.cols, CV_32F);
    std::vector<int> cluster_sizes(CLUSTERS, 0);

    addFeaturesToCentroids(features, labels, new_centroids, cluster_sizes);
    calculateAverageCentroids(new_centroids, cluster_sizes);
    initializeEmptyCentroids(new_centroids, cluster_sizes, features, random_generator);
    return new_centroids;
}

float KMeans::calculateMaxCentroidShiftSquared(const cv::Mat& old_centroids, const cv::Mat& new_centroids) {
    float max_shift_sq = 0.0f;
    int num_features = old_centroids.cols;
    for (int cluster = 0; cluster < CLUSTERS; ++cluster) {
        float shift_sq = squaredDistance(old_centroids.ptr<float>(cluster), new_centroids.ptr<float>(cluster), num_features);
        if (shift_sq > max_shift_sq) max_shift_sq = shift_sq;
    }
    return max_shift_sq;
}

cv::Mat KMeans::fit(const cv::Mat& features) {
    if (features.empty() || features.type() != CV_32F) {
        throw std::invalid_argument("K-Means expects a non-empty CV_32F feature matrix");
    }

    std::mt19937 random_generator(RANDOM_SEED);
    cv::Mat centroids = initializeCentroids(features, random_generator);
    cv::Mat labels(features.rows, 1, CV_32S, cv::Scalar(INITIAL_LABEL));

    for (int iteration = 0; iteration < MAX_ITERATIONS; ++iteration) {
        bool labels_changed = assignClusters(features, centroids, labels);
        if (!labels_changed) {
            std::cout << "K-Means converged" << std::endl;
            return labels;
        }

        cv::Mat new_centroids = calculateNewCentroids(features, labels, random_generator);
        float max_shift_sq = calculateMaxCentroidShiftSquared(centroids, new_centroids);
        if (max_shift_sq < EPSILON_SQUARED) {
            std::cout << "K-Means converged by threshold" << std::endl;
            return labels;
        }
        centroids = new_centroids;
    }
    return labels;
}