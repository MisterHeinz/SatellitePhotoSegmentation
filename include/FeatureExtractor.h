#pragma once
#include <array>
#include <vector>
#include <opencv2/opencv.hpp>
#include "texture-extractors/TextureExtractor.h"

class FeatureExtractor {
private:
    const float S_MAX_VALUE = 255.0f;
    const float V_MAX_VALUE = 255.0f;
    static const int COLOR_FEATURE_COUNT = 4;

    TextureFeatureExtractor& texture_extractor_;

    std::array<cv::Mat, COLOR_FEATURE_COUNT> normalizeColorFeatures(const std::vector<cv::Mat>& hsv_channels);
    int getNumberOfPixels(const std::array<cv::Mat, COLOR_FEATURE_COUNT>& map);
    std::array<cv::Mat, COLOR_FEATURE_COUNT> extractAllColorMaps(const cv::Mat& hsv_image);

public:
    FeatureExtractor(TextureFeatureExtractor& texture_extractor);
    cv::Mat buildFeatureMatrix(const cv::Mat& gray_image, const cv::Mat& hsv_image);
};