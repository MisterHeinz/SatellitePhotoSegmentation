
#include "CharacteristicExtractor.h"
#include <exception>
#include <array>
#include <cmath>

std::array<cv::Mat, CharacteristicExtractor::TEXTURE_FEATURE_COUNT>
CharacteristicExtractor::normalizeTextureFeatures(const std::array<cv::Mat, TEXTURE_FEATURE_COUNT>& texture_maps)
{
    std::array<cv::Mat, TEXTURE_FEATURE_COUNT> normalized_texture_maps;

    float max_contrast = static_cast<float>((LEVELS_OF_QUANTATION - 1) * (LEVELS_OF_QUANTATION - 1));
    float min_homogeneity = 1.0f / (1.0f + max_contrast);
    float min_energy = 1.0f / (LEVELS_OF_QUANTATION * LEVELS_OF_QUANTATION);
    float max_entropy = std::log2(static_cast<float>(LEVELS_OF_QUANTATION * LEVELS_OF_QUANTATION));

    texture_maps[0].convertTo(normalized_texture_maps[0], CV_32F, 1.0f / max_contrast);
    texture_maps[1].convertTo(normalized_texture_maps[1], CV_32F, 1.0f / (1.0f - min_homogeneity), -min_homogeneity / (1.0f - min_homogeneity));
    texture_maps[2].convertTo(normalized_texture_maps[2], CV_32F, 1.0f / (1.0f - min_energy), -min_energy / (1.0f - min_energy));
    texture_maps[3].convertTo(normalized_texture_maps[3], CV_32F, 1.0f / max_entropy);

    return normalized_texture_maps;
}

void CharacteristicExtractor::rethrowExceptions(std::array<std::thread, TEXTURE_FEATURE_COUNT>& threads,
                                                const std::array<std::exception_ptr, TEXTURE_FEATURE_COUNT>& exceptions)
{
    for (auto& thread : threads) {
        thread.join();
    }

    for (const auto& exception : exceptions) {
        if (exception) {
            std::rethrow_exception(exception);
        }
    }
}

std::array<cv::Mat, CharacteristicExtractor::TEXTURE_FEATURE_COUNT>
CharacteristicExtractor::extractAllTextureMaps(const cv::Mat& gray_image, int window_size, int levels)
{
    std::array<cv::Mat, TEXTURE_FEATURE_COUNT> texture_maps;
    std::array<std::thread, TEXTURE_FEATURE_COUNT> threads;
    std::array<std::exception_ptr, TEXTURE_FEATURE_COUNT> exceptions{};

    for (int i = 0; i < TEXTURE_FEATURE_COUNT; ++i) {
        Haralick::FeatureType type = static_cast<Haralick::FeatureType>(i);

        threads[i] = std::thread(
            [&gray_image, &texture_maps, &exceptions, window_size, levels, i, type]() {
                try {
                    texture_maps[i] = Haralick::extractTextureFeatureMap(gray_image, window_size, levels, type);
                }
                catch (...) {
                    exceptions[i] = std::current_exception();
                }
            }
        );
    }

    rethrowExceptions(threads, exceptions);

    return normalizeTextureFeatures(texture_maps);
}


std::array<cv::Mat, CharacteristicExtractor::COLOR_FEATURE_COUNT>
CharacteristicExtractor::normalizeColorFeatures(const std::vector<cv::Mat>& hsv_channels)
{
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


std::array<cv::Mat, CharacteristicExtractor::COLOR_FEATURE_COUNT>
CharacteristicExtractor::extractAllColorMaps(const cv::Mat& hsv_image)
{
    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv_image, hsv_channels);
    return normalizeColorFeatures(hsv_channels);
}

int CharacteristicExtractor::getNumberOfPixels(const std::array<cv::Mat, COLOR_FEATURE_COUNT>& map){
    int height = map[0].rows;
    int width = map[0].cols;
    return width * height;
}

cv::Mat CharacteristicExtractor::buildFeatureMatrix(const cv::Mat& gray_image, const cv::Mat& hsv_image) {
    std::array<cv::Mat, TEXTURE_FEATURE_COUNT> texture_maps = extractAllTextureMaps(gray_image, WINDOW_SIZE, LEVELS_OF_QUANTATION);
    std::array<cv::Mat, COLOR_FEATURE_COUNT> color_maps = extractAllColorMaps(hsv_image);

    int num_pixels = getNumberOfPixels(color_maps);

    std::vector<cv::Mat> feature_columns;

    for (int i = 0; i < COLOR_FEATURE_COUNT; ++i) {
        feature_columns.push_back(color_maps[i].reshape(1, num_pixels));
    }

    for (int i = 0; i < TEXTURE_FEATURE_COUNT; ++i) {
        feature_columns.push_back(texture_maps[i].reshape(1, num_pixels));
    }

    cv::Mat features;
    cv::hconcat(feature_columns, features);

    return features;
}
