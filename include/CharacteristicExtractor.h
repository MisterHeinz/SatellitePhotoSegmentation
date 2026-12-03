
#pragma once

#include <array>
#include <vector>
#include <thread>

#include <opencv2/opencv.hpp>
#include "HaralicCharachteristicks.h"

class CharacteristicExtractor {
private:
    const float S_MAX_VALUE = 255.0f;
    const float V_MAX_VALUE = 255.0f;
    const int WINDOW_SIZE = 7;
    const int LEVELS_OF_QUANTATION = 8;
    static const int COLOR_FEATURE_COUNT = 4;
    static const int TEXTURE_FEATURE_COUNT = static_cast<int>(Haralick::FeatureType::COUNT);

    void rethrowExceptions(std::array<std::thread, TEXTURE_FEATURE_COUNT>& threads, const std::array<std::exception_ptr, TEXTURE_FEATURE_COUNT>& exceptions);
    std::array<cv::Mat, TEXTURE_FEATURE_COUNT> normalizeTextureFeatures(const std::array<cv::Mat, TEXTURE_FEATURE_COUNT>& texture_maps);
    std::array<cv::Mat, TEXTURE_FEATURE_COUNT> extractAllTextureMaps(const cv::Mat& gray_image, int window_size, int levels);
    std::array<cv::Mat, COLOR_FEATURE_COUNT> normalizeColorFeatures(const std::vector<cv::Mat>& hsv_channels);
    int getNumberOfPixels(const std::array<cv::Mat, COLOR_FEATURE_COUNT>& map);
    std::array<cv::Mat, COLOR_FEATURE_COUNT> extractAllColorMaps(const cv::Mat& hsv_image);
public:
    cv::Mat buildFeatureMatrix(const cv::Mat& gray_image, const cv::Mat& hsv_image);
};
