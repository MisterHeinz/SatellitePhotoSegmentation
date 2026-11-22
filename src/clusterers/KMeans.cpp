#include "KMeans.h"

#include <iostream>
#include <limits>
#include <cmath>

KMeans::KMeans(int k, int max_iterations, float epsilon)
    : k_(k), max_iterations_(max_iterations), epsilon_(epsilon) {}

cv::Mat KMeans::initializeCentroids(const cv::Mat& features, std::mt19937& random_generator) {
    int num_pixels = features.rows;
    int num_features = features.cols;
    cv::Mat centroids(k_, num_features, CV_32F);
    std::uniform_int_distribution<int> random_pixel(0, num_pixels - 1);

    for (int cluster = 0; cluster < k_; ++cluster) {
        int pixel = random_pixel(random_generator);
        features.row(pixel).copyTo(centroids.row(cluster));
    }
    return centroids;
}

int KMeans::findNearestCluster(const cv::Mat& pixel, const cv::Mat& centroids) {
    float min_distance = std::numeric_limits<float>::max();
    int nearest_cluster = -1;

    for (int cluster = 0; cluster < k_; ++cluster) {
        float distance = calculateDistance(pixel, centroids.row(cluster));
        if (distance < min_distance) {
            min_distance = distance;
            nearest_cluster = cluster;
        }
    }
    return nearest_cluster;
}

bool KMeans::updatePixelLabel(cv::Mat& labels, int pixel, int cluster) {
    if (labels.at<int>(pixel, 0) == cluster) return false;
    labels.at<int>(pixel, 0) = cluster;
    return true;
}

bool KMeans::assignClusters(const cv::Mat& features, const cv::Mat& centroids, cv::Mat& labels) {
    bool labels_changed = false;
    for (int pixel = 0; pixel < features.rows; ++pixel) {
        int nearest_cluster = findNearestCluster(features.row(pixel), centroids);
        if (updatePixelLabel(labels, pixel, nearest_cluster)) {
            labels_changed = true;
        }
    }
    return labels_changed;
}

void KMeans::addFeaturesToCentroids(const cv::Mat& features, const cv::Mat& labels, cv::Mat& centroids, std::vector<int>& cluster_sizes) {
    for (int pixel = 0; pixel < features.rows; ++pixel) {
        int cluster = labels.at<int>(pixel, 0);
        for (int feature = 0; feature < features.cols; ++feature) {
            centroids.at<float>(cluster, feature) += features.at<float>(pixel, feature);
        }
        cluster_sizes[cluster]++;
    }
}

void KMeans::calculateAverageCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes) {
    for (int cluster = 0; cluster < k_; ++cluster) {
        if (cluster_sizes[cluster] > 0) {
            for (int feature = 0; feature < centroids.cols; ++feature) {
                centroids.at<float>(cluster, feature) /= static_cast<float>(cluster_sizes[cluster]);
            }
        }
    }
}

void KMeans::initializeEmptyCentroids(cv::Mat& centroids, const std::vector<int>& cluster_sizes, const cv::Mat& features, std::mt19937& random_generator) {
    std::uniform_int_distribution<int> random_pixel(0, features.rows - 1);
    for (int cluster = 0; cluster < k_; ++cluster) {
        if (cluster_sizes[cluster] == 0) {
            int pixel = random_pixel(random_generator);
            features.row(pixel).copyTo(centroids.row(cluster));
        }
    }
}

cv::Mat KMeans::calculateNewCentroids(const cv::Mat& features, const cv::Mat& labels, std::mt19937& random_generator) {
    cv::Mat new_centroids = cv::Mat::zeros(k_, features.cols, CV_32F);
    std::vector<int> cluster_sizes(k_, 0);

    addFeaturesToCentroids(features, labels, new_centroids, cluster_sizes);
    calculateAverageCentroids(new_centroids, cluster_sizes);
    initializeEmptyCentroids(new_centroids, cluster_sizes, features, random_generator);
    return new_centroids;
}

float KMeans::calculateMaxCentroidShift(const cv::Mat& old_centroids, const cv::Mat& new_centroids) {
    float max_shift = 0.0f;
    for (int cluster = 0; cluster < k_; ++cluster) {
        float shift = calculateDistance(old_centroids.row(cluster), new_centroids.row(cluster));
        if (shift > max_shift) max_shift = shift;
    }
    return max_shift;
}

cv::Mat KMeans::fit(const cv::Mat& features) {
    std::mt19937 random_generator(42);
    cv::Mat centroids = initializeCentroids(features, random_generator);
    cv::Mat labels(features.rows, 1, CV_32S, cv::Scalar(-1));

    for (int iteration = 0; iteration < max_iterations_; ++iteration) {
        bool labels_changed = assignClusters(features, centroids, labels);
        if (!labels_changed) {
            std::cout << "K-Means converged" << std::endl;
            return labels;
        }

        cv::Mat new_centroids = calculateNewCentroids(features, labels, random_generator);
        float max_shift = calculateMaxCentroidShift(centroids, new_centroids);
        if (max_shift < epsilon_) {
            std::cout << "K-Means converged by threshold" << std::endl;
            return labels;
        }
        centroids = new_centroids;
    }
    return labels;
}