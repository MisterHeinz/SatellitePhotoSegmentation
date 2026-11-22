#include "CharacteristicExtractor.h"
#include <exception>
#include <array>

std::array<cv::Mat, CharacteristicExtractor::TEXTURE_FEATURE_COUNT> 
CharacteristicExtractor::normalizeTextureFeatures(const std::array<cv::Mat, TEXTURE_FEATURE_COUNT>& texture_maps) 
{
    std::array<cv::Mat, TEXTURE_FEATURE_COUNT> normalized_texture_maps;
    for (int i = 0; i < TEXTURE_FEATURE_COUNT; ++i) {
        cv::normalize(texture_maps[i], normalized_texture_maps[i], 0.0, 1.0, cv::NORM_MINMAX, CV_32F);
    }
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
        auto type = static_cast<Haralick::FeatureType>(i);

        threads[i] = std::thread(
            [&gray_image, &texture_maps, &exceptions,window_size, levels, i, type]() {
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
    const std::array<float, COLOR_FEATURE_COUNT> hsv_max_values = {H_MAX_VALUE, S_MAX_VALUE, V_MAX_VALUE};
    std::array<cv::Mat, COLOR_FEATURE_COUNT> color_maps;
    for (int i = 0; i < COLOR_FEATURE_COUNT; ++i) {
        hsv_channels[i].convertTo(color_maps[i], CV_32F, 1.0 / hsv_max_values[i]);
    }
    return color_maps; 
}

std::array<cv::Mat, CharacteristicExtractor::COLOR_FEATURE_COUNT> 
CharacteristicExtractor::extractAllColorMaps(const cv::Mat& hsv_image) 
{
    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv_image, hsv_channels);
    return normalizeColorFeatures(hsv_channels);
}

cv::Mat CharacteristicExtractor::buildFeatureMatrix(const cv::Mat& gray_image, const cv::Mat& hsv_image) {
    std::array<cv::Mat, TEXTURE_FEATURE_COUNT> texture_maps = extractAllTextureMaps(gray_image, WINDOW_SIZE, LEVELS_OF_QUANTATION);
    std::array<cv::Mat, COLOR_FEATURE_COUNT> color_maps = extractAllColorMaps(hsv_image);

    int num_pixels = color_maps[0].rows * color_maps[0].cols;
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