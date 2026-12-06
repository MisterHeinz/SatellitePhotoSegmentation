#pragma once
#include <opencv2/opencv.hpp>
#include <array>
#include <vector>
#include "TextureExtractor.h"

enum class LawsFeatureType {
    LEVEL_EDGE = 0,
    LEVEL_SPOT = 1,
    EDGE_SPOT = 2,
    LEVEL_RIPPLE = 3,
    EDGE_RIPPLE = 4,
    COUNT = 5
};

class Laws : public TextureFeatureExtractor {
public:
    std::vector<cv::Mat> extractTextureFeatures(const cv::Mat& gray_image) override;

private:
    static const int MASK_SIZE = 5;

    const std::array<float, MASK_SIZE> LEVEL_VECTOR = {1.0f, 4.0f, 6.0f, 4.0f, 1.0f};
    const std::array<float, MASK_SIZE> EDGE_VECTOR = {-1.0f, -2.0f, 0.0f, 2.0f, 1.0f};
    const std::array<float, MASK_SIZE> SPOT_VECTOR = {-1.0f, 0.0f, 2.0f, 0.0f, -1.0f};
    const std::array<float, MASK_SIZE> RIPPLE_VECTOR = {1.0f, -4.0f, 6.0f, -4.0f, 1.0f};

    void getVectorPair(LawsFeatureType feature_type, std::array<float, MASK_SIZE>& first_vector, std::array<float, MASK_SIZE>& second_vector);
    static cv::Mat buildMask(const std::array<float, MASK_SIZE>& first_vector, const std::array<float, MASK_SIZE>& second_vector);
    static cv::Mat calculateResponse(const cv::Mat& image, const cv::Mat& mask);
    cv::Mat averageOverWindow(const cv::Mat& map);
    cv::Mat calculateMaskEnergy(const cv::Mat& image, const cv::Mat& mask);
    cv::Mat extractTextureFeatureMap(const cv::Mat& image, LawsFeatureType feature_type);

    std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)> extractAllTextureMaps(const cv::Mat& gray_image);
    std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)> normalizeTextureFeatures(const std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)>& texture_maps);
};