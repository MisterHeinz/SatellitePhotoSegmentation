#pragma once
#include <opencv2/opencv.hpp>
#include <array>
#include <vector>
#include "Pixel.h"
#include "TextureExtractor.h"

enum class AngleDegrees {
    ZERO_DEGREE_ANGLE,
    FORTY_FIVE_DEGREE_ANGLE,
    NINETY_DEGREE_ANGLE,
    HUNDRED_THIRTY_FIVE_DEGREE_ANGLE
};

enum class FeatureType {
    CONTRAST = 0,
    HOMOGENEITY = 1,
    ENERGY = 2,
    ENTROPY = 3,
    COUNT = 4
};

class Haralick : public TextureFeatureExtractor {
private:
    const int LEVELS_OF_QUANTATION = 8;
    const int HALF_WINDOW_SIZE = WINDOW_SIZE / 2;
    const float MAX_CONTRAST = static_cast<float>((LEVELS_OF_QUANTATION - 1) * (LEVELS_OF_QUANTATION - 1));
    const float MIN_HOMOGENEITY = 1.0f / (1.0f + MAX_CONTRAST);
    const float MIN_ENERGY = 1.0f / (LEVELS_OF_QUANTATION * LEVELS_OF_QUANTATION);
    const float MAX_ENTROPY = std::log2(static_cast<float>(LEVELS_OF_QUANTATION * LEVELS_OF_QUANTATION));

    const std::array<AngleDegrees, 4> ALL_ANGLES = {
        AngleDegrees::ZERO_DEGREE_ANGLE,
        AngleDegrees::FORTY_FIVE_DEGREE_ANGLE,
        AngleDegrees::NINETY_DEGREE_ANGLE,
        AngleDegrees::HUNDRED_THIRTY_FIVE_DEGREE_ANGLE
    };

    void getNeighborDirection(int& dx, int& dy, AngleDegrees angle);
    bool arePixelsInsideImage(const Pixel& first, const Pixel& second, const cv::Mat& image);
    int quantizeValue(int value);
    void addPairToGLCM(cv::Mat& glcm, int first_value, int second_value);
    void normalizeGLCM(cv::Mat& glcm, int count);
    float calculateContrast(const cv::Mat& glcm);
    float calculateHomogeneity(const cv::Mat& glcm);
    float calculateEnergy(const cv::Mat& glcm);
    float calculateEntropy(const cv::Mat& glcm);
    cv::Mat calculateGLCM(const cv::Mat& image, int x, int y, AngleDegrees angle);
    float calculateFeature(const cv::Mat& glcm, FeatureType feature_type);
    float calculateAverageFeature(const cv::Mat& image, int x, int y, FeatureType feature_type);

    std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> extractAllTextureMaps(const cv::Mat& gray_image);
    std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> normalizeTextureFeatures(
        const std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)>& texture_maps);
        
public:
    std::vector<cv::Mat> extractTextureFeatures(const cv::Mat& gray_image) override;
    cv::Mat extractTextureFeatureMap(const cv::Mat& image, FeatureType feature_type);

};