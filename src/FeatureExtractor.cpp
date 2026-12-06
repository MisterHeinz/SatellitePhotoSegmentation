#include "FeatureExtractor.h"
#include <cmath>

FeatureExtractor::FeatureExtractor(TextureFeatureExtractor& texture_extractor)
    : texture_extractor_(texture_extractor) {}

std::array<cv::Mat, FeatureExtractor::COLOR_FEATURE_COUNT> FeatureExtractor::normalizeColorFeatures(const std::vector<cv::Mat>& hsv_channels) {
    std::array<cv::Mat, COLOR_FEATURE_COUNT> color_maps;
    color_maps[0] = cv::Mat(hsv_channels[0].size(), CV_32F);
    color_maps[1] = cv::Mat(hsv_channels[0].size(), CV_32F);
    for (int y = 0; y < hsv_channels[0].rows; ++y) {
        for (int x = 0; x < hsv_channels[0].cols; ++x) {
            float hue = static_cast<float>(hsv_channels[0].at<uchar>(y, x));
            float saturation = static_cast<float>(hsv_channels[1].at<uchar>(y, x)) / S_MAX_VALUE;
            float angle = 2.0f * CV_PI * hue / 180.0f;
            color_maps[0].at<float>(y, x) = saturation * std::cos(angle);
            color_maps[1].at<float>(y, x) = saturation * std::sin(angle);
        }
    }
    hsv_channels[1].convertTo(color_maps[2], CV_32F, 1.0f / S_MAX_VALUE);
    hsv_channels[2].convertTo(color_maps[3], CV_32F, 1.0f / V_MAX_VALUE);
    return color_maps;
}

std::array<cv::Mat, FeatureExtractor::COLOR_FEATURE_COUNT> FeatureExtractor::extractAllColorMaps(const cv::Mat& hsv_image) {
    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv_image, hsv_channels);
    return normalizeColorFeatures(hsv_channels);
}

int FeatureExtractor::getNumberOfPixels(const std::array<cv::Mat, COLOR_FEATURE_COUNT>& map) {
    int height = map[0].rows;
    int width = map[0].cols;
    return width * height;
}

cv::Mat FeatureExtractor::buildFeatureMatrix(const cv::Mat& gray_image, const cv::Mat& hsv_image) {
    std::vector<cv::Mat> texture_maps = texture_extractor_.extractTextureFeatures(gray_image);
    std::array<cv::Mat, COLOR_FEATURE_COUNT> color_maps = extractAllColorMaps(hsv_image);
    int num_pixels = getNumberOfPixels(color_maps);

    std::vector<cv::Mat> feature_columns;
    for (int i = 0; i < COLOR_FEATURE_COUNT; ++i) {
        feature_columns.push_back(color_maps[i].reshape(1, num_pixels));
    }
    for (const cv::Mat& texture_map : texture_maps) {
        feature_columns.push_back(texture_map.reshape(1, num_pixels));
    }

    cv::Mat features;
    cv::hconcat(feature_columns, features);
    return features;
}