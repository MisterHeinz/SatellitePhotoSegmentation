#include "Haralic.h"
#include <cmath>
#include <algorithm>
#include <thread>
#include <exception>

void Haralick::getNeighborDirection(int& dx, int& dy, AngleDegrees angle) {
    switch (angle) {
        case AngleDegrees::ZERO_DEGREE_ANGLE: dx = 1; dy = 0; break;
        case AngleDegrees::FORTY_FIVE_DEGREE_ANGLE: dx = 1; dy = -1; break;
        case AngleDegrees::NINETY_DEGREE_ANGLE: dx = 0; dy = -1; break;
        case AngleDegrees::HUNDRED_THIRTY_FIVE_DEGREE_ANGLE: dx = -1; dy = -1; break;
    }
}

bool Haralick::arePixelsInsideImage(const Pixel& first, const Pixel& second, const cv::Mat& image) {
    return first.isInsideImage(image.cols, image.rows) && second.isInsideImage(image.cols, image.rows);
}

int Haralick::quantizeValue(int value) {
    return std::min(value * LEVELS_OF_QUANTATION / 256, LEVELS_OF_QUANTATION - 1);
}

void Haralick::addPairToGLCM(cv::Mat& glcm, int first_value, int second_value) {
    glcm.at<float>(first_value, second_value) += 1.0f;
    glcm.at<float>(second_value, first_value) += 1.0f;
}

void Haralick::normalizeGLCM(cv::Mat& glcm, int count) {
    if (count > 0) {
        glcm /= count;
    }
}

cv::Mat Haralick::calculateGLCM(const cv::Mat& image, int x, int y, AngleDegrees angle) {
    cv::Mat glcm = cv::Mat::zeros(LEVELS_OF_QUANTATION, LEVELS_OF_QUANTATION, CV_32F);
    int count = 0;
    int dx = 0;
    int dy = 0;
    getNeighborDirection(dx, dy, angle);

    for (int wy = -HALF_WINDOW_SIZE; wy <= HALF_WINDOW_SIZE; ++wy) {
        for (int wx = -HALF_WINDOW_SIZE; wx <= HALF_WINDOW_SIZE; ++wx) {
            Pixel current_pixel(x + wx, y + wy);
            Pixel neighbor_pixel = current_pixel.getNeighbor(dx, dy);

            if (arePixelsInsideImage(current_pixel, neighbor_pixel, image)) {
                int first_value = current_pixel.getValue(image);
                int second_value = neighbor_pixel.getValue(image);

                int first_quantized = quantizeValue(first_value);
                int second_quantized = quantizeValue(second_value);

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

float Haralick::calculateAverageFeature(const cv::Mat& image, int x, int y, FeatureType feature_type) {
    float sum = 0.0f;
    for (const AngleDegrees& angle : ALL_ANGLES) {
        cv::Mat glcm = calculateGLCM(image, x, y, angle);
        sum += calculateFeature(glcm, feature_type);
    }
    return sum / ALL_ANGLES.size();
}

cv::Mat Haralick::extractTextureFeatureMap(const cv::Mat& padded_image, const cv::Size& original_size, FeatureType feature_type) {
    cv::Mat feature_map(original_size, CV_32F);
    for (int y = 0; y < feature_map.rows; ++y) {
        for (int x = 0; x < feature_map.cols; ++x) {
            feature_map.at<float>(y, x) = calculateAverageFeature(padded_image, x + HALF_WINDOW_SIZE, y + HALF_WINDOW_SIZE, feature_type);
        }
    }
    return feature_map;
}

std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> 
Haralick::normalizeTextureFeatures(const std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)>& texture_maps) {
    std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> normalized_texture_maps;

    texture_maps[0].convertTo(normalized_texture_maps[0], CV_32F, 1.0f / MAX_CONTRAST);
    texture_maps[1].convertTo(normalized_texture_maps[1], CV_32F, 1.0f / (1.0f - MIN_HOMOGENEITY), -MIN_HOMOGENEITY / (1.0f - MIN_HOMOGENEITY));
    texture_maps[2].convertTo(normalized_texture_maps[2], CV_32F, 1.0f / (1.0f - MIN_ENERGY), -MIN_ENERGY / (1.0f - MIN_ENERGY));
    texture_maps[3].convertTo(normalized_texture_maps[3], CV_32F, 1.0f / MAX_ENTROPY);

    return normalized_texture_maps;
}

std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> Haralick::extractAllTextureMaps(const cv::Mat& gray_image) {
    std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> texture_maps;
    std::vector<std::thread> threads(static_cast<int>(FeatureType::COUNT));
    std::vector<std::exception_ptr> exceptions(static_cast<int>(FeatureType::COUNT));

    cv::Mat padded;
    cv::copyMakeBorder(gray_image, padded, HALF_WINDOW_SIZE, HALF_WINDOW_SIZE, HALF_WINDOW_SIZE, HALF_WINDOW_SIZE, cv::BORDER_REPLICATE);

    for (int i = 0; i < static_cast<int>(FeatureType::COUNT); ++i) {
        FeatureType type = static_cast<FeatureType>(i);
        threads[i] = std::thread(
            [&padded, gray_image, &texture_maps, &exceptions, this, i, type]() {
                try {
                    texture_maps[i] = extractTextureFeatureMap(padded, gray_image.size() , type);
                }
                catch (...) {
                    exceptions[i] = std::current_exception();
                }
            }
        );
    }
    rethrowExceptions(threads, exceptions);
    return texture_maps;
}

std::vector<cv::Mat> Haralick::extractTextureFeatures(const cv::Mat& gray_image) {
    std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> texture_maps = extractAllTextureMaps(gray_image);
    std::array<cv::Mat, static_cast<int>(FeatureType::COUNT)> normalized_maps = normalizeTextureFeatures(texture_maps);
    return std::vector<cv::Mat>(normalized_maps.begin(), normalized_maps.end());
}