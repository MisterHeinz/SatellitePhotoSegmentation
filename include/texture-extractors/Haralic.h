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
public:
    std::vector<cv::Mat> extractTextureFeatures(const cv::Mat& gray_image) override;
    static cv::Mat extractTextureFeatureMap(const cv::Mat& image, int window_size, int levels, FeatureType feature_type);

private:
    const int LEVELS_OF_QUANTATION = 8;

    static void getNeighborDirection(int& dx, int& dy, AngleDegrees angle);
    static bool arePixelsInsideImage(const Pixel& first, const Pixel& second, const cv::Mat& image);
    static int quantizeValue(int value, int levels);
    static void addPairToGLCM(cv::Mat& glcm, int first_value, int second_value);
    static void normalizeGLCM(cv::Mat& glcm, int count);
    static float calculateContrast(const cv::Mat& glcm);
    static float calculateHomogeneity(const cv::Mat& glcm);
    static float calculateEnergy(const cv::Mat& glcm);
    static float calculateEntropy(const cv::Mat& glcm);
    static cv::Mat calculateGLCM(const cv::Mat& image, int x, int y, int window_size, int levels, AngleDegrees angle);
    static float calculateFeature(const cv::Mat& glcm, FeatureType feature_type);
    static float calculateAverageFeature(const cv::Mat& image, int x, int y, int window_size, int levels, FeatureType feature_type);

    std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> extractAllTextureMaps(const cv::Mat& gray_image);
    std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> normalizeTextureFeatures(const std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)>& texture_maps);
};