
#include "HaralicCharachteristicks.h"

#include <cmath>
#include <algorithm>

void Haralick::getNeighborDirection(int& dx, int& dy, AngleDegrees angle) {
    switch (angle) {
        case AngleDegrees::ZERO_DEGREE_ANGLE: dx = 1; dy = 0; break;
        case AngleDegrees::FORTY_FIVE_DEGREE_ANGLE: dx = 1; dy = -1; break;
        case AngleDegrees::NINETY_DEGREE_ANGLE: dx = 0; dy = -1; break;
        case AngleDegrees::HUNDRED_FORTY_FIVE_DEGREE_ANGLE: dx = -1; dy = -1; break;
    }
}

bool Haralick::arePixelsInsideImage(const Pixel& first, const Pixel& second, const cv::Mat& image) {
    return first.isInsideImage(image.cols, image.rows) && second.isInsideImage(image.cols, image.rows);
}

int Haralick::quantizeValue(int value, int levels) {
    return std::min(value * levels / 256, levels - 1);
}

void Haralick::addPairToGLCM(cv::Mat& glcm, int first_value, int second_value) {
    glcm.at<float>(first_value, second_value) += 1.0f;
    glcm.at<float>(second_value, first_value) += 1.0f;
}

void Haralick::normalizeGLCM(cv::Mat& glcm, int count) {
    if (count > 0) {
        glcm /= static_cast<float>(count);
    }
}

cv::Mat Haralick::calculateGLCM(const cv::Mat& image, int x, int y, int window_size, int levels, AngleDegrees angle) {
    cv::Mat glcm = cv::Mat::zeros(levels, levels, CV_32F);

    int half = window_size / 2;
    int count = 0;

    int dx = 0;
    int dy = 0;

    getNeighborDirection(dx, dy, angle);

    for (int wy = -half; wy <= half; ++wy) {
        for (int wx = -half; wx <= half; ++wx) {
            Pixel current_pixel(x + wx, y + wy);
            Pixel neighbor_pixel = current_pixel.getNeighbor(dx, dy);

            if (arePixelsInsideImage(current_pixel, neighbor_pixel, image)) {
                int first_value = current_pixel.getValue(image);
                int second_value = neighbor_pixel.getValue(image);

                int first_quantized = quantizeValue(first_value, levels);
                int second_quantized = quantizeValue(second_value, levels);

                addPairToGLCM(glcm, first_quantized, second_quantized);

                count += 2;
            }
        }
    }

    normalizeGLCM(glcm, count);

    return glcm;
}

float Haralick::calculateContrast(const cv::Mat& glcm) {
    float result = 0.0f;

    for (int i = 0; i < glcm.rows; ++i) {
        for (int j = 0; j < glcm.cols; ++j) {
            float probability = glcm.at<float>(i, j);
            result += probability * std::pow(i - j, 2);
        }
    }

    return result;
}

float Haralick::calculateHomogeneity(const cv::Mat& glcm) {
    float result = 0.0f;

    for (int i = 0; i < glcm.rows; ++i) {
        for (int j = 0; j < glcm.cols; ++j) {
            float probability = glcm.at<float>(i, j);
            result += probability / (1.0f + std::pow(i - j, 2));
        }
    }

    return result;
}

float Haralick::calculateEnergy(const cv::Mat& glcm) {
    float result = 0.0f;

    for (int i = 0; i < glcm.rows; ++i) {
        for (int j = 0; j < glcm.cols; ++j) {
            float probability = glcm.at<float>(i, j);
            result += std::pow(probability, 2);
        }
    }

    return result;
}

float Haralick::calculateEntropy(const cv::Mat& glcm) {
    float result = 0.0f;

    for (int i = 0; i < glcm.rows; ++i) {
        for (int j = 0; j < glcm.cols; ++j) {
            float probability = glcm.at<float>(i, j);

            if (probability > 0.0f) {
                result -= probability * std::log2(probability);
            }
        }
    }

    return result;
}

float Haralick::calculateFeature(const cv::Mat& glcm, FeatureType feature_type) {
    switch (feature_type) {
        case FeatureType::CONTRAST: return calculateContrast(glcm);
        case FeatureType::HOMOGENEITY: return calculateHomogeneity(glcm);
        case FeatureType::ENERGY: return calculateEnergy(glcm);
        case FeatureType::ENTROPY: return calculateEntropy(glcm);
        default: return 0.0f;
    }
}

float Haralick::calculateAverageFeature(const cv::Mat& image, int x, int y, int window_size, int levels, FeatureType feature_type) {
    const std::array<AngleDegrees, 4> all_angles = {
        AngleDegrees::ZERO_DEGREE_ANGLE,
        AngleDegrees::FORTY_FIVE_DEGREE_ANGLE,
        AngleDegrees::NINETY_DEGREE_ANGLE,
        AngleDegrees::HUNDRED_FORTY_FIVE_DEGREE_ANGLE
    };

    float sum = 0.0f;

    for (const AngleDegrees& angle : all_angles) {
        cv::Mat glcm = calculateGLCM(image, x, y, window_size, levels, angle);
        sum += calculateFeature(glcm, feature_type);
    }

    return sum / static_cast<float>(all_angles.size());
}

cv::Mat Haralick::extractTextureFeatureMap(const cv::Mat& image, int window_size, int levels, FeatureType feature_type) {
    int half = window_size / 2;

    cv::Mat padded;
    cv::copyMakeBorder(image, padded, half, half, half, half, cv::BORDER_REPLICATE);

    cv::Mat feature_map(image.size(), CV_32F);

    for (int y = 0; y < image.rows; ++y) {
        for (int x = 0; x < image.cols; ++x) {
            feature_map.at<float>(y, x) = calculateAverageFeature(padded, x + half, y + half, window_size, levels, feature_type);
        }
    }

    return feature_map;
}
