#include "Laws.h"
#include <thread>
#include <exception>

void Laws::getVectorPair(LawsFeatureType feature_type, std::array<float, MASK_SIZE>& first_vector, std::array<float, MASK_SIZE>& second_vector) {
    switch (feature_type) {
        case LawsFeatureType::LEVEL_EDGE: first_vector = LEVEL_VECTOR; second_vector = EDGE_VECTOR; break;
        case LawsFeatureType::LEVEL_SPOT: first_vector = LEVEL_VECTOR; second_vector = SPOT_VECTOR; break;
        case LawsFeatureType::EDGE_SPOT: first_vector = EDGE_VECTOR; second_vector = SPOT_VECTOR; break;
        case LawsFeatureType::LEVEL_RIPPLE: first_vector = LEVEL_VECTOR; second_vector = RIPPLE_VECTOR; break;
        case LawsFeatureType::EDGE_RIPPLE: first_vector = EDGE_VECTOR; second_vector = RIPPLE_VECTOR; break;
        default: break;
    }
}

cv::Mat Laws::buildMask(const std::array<float, MASK_SIZE>& first_vector, const std::array<float, MASK_SIZE>& second_vector) {
    cv::Mat mask(MASK_SIZE, MASK_SIZE, CV_32F);
    for (int i = 0; i < MASK_SIZE; ++i) {
        for (int j = 0; j < MASK_SIZE; ++j) {
            mask.at<float>(i, j) = first_vector[i] * second_vector[j];
        }
    }
    return mask;
}

cv::Mat Laws::calculateResponse(const cv::Mat& image, const cv::Mat& mask) {
    cv::Mat response;
    cv::filter2D(image, response, CV_32F, mask, cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);
    return response;
}

cv::Mat Laws::averageOverWindow(const cv::Mat& map) {
    cv::Mat averaged;
    cv::boxFilter(map, averaged, CV_32F, cv::Size(WINDOW_SIZE, WINDOW_SIZE), cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
    return averaged;
}

cv::Mat Laws::calculateMaskEnergy(const cv::Mat& image, const cv::Mat& mask) {
    cv::Mat response = calculateResponse(image, mask);
    cv::Mat absolute_response = cv::abs(response);
    return averageOverWindow(absolute_response);
}

cv::Mat Laws::extractTextureFeatureMap(const cv::Mat& image, LawsFeatureType feature_type) {
    std::array<float, MASK_SIZE> first_vector{};
    std::array<float, MASK_SIZE> second_vector{};
    getVectorPair(feature_type, first_vector, second_vector);

    cv::Mat float_image;
    image.convertTo(float_image, CV_32F);

    cv::Mat first_mask = buildMask(first_vector, second_vector);
    cv::Mat second_mask = buildMask(second_vector, first_vector);

    cv::Mat first_energy = calculateMaskEnergy(float_image, first_mask);
    cv::Mat second_energy = calculateMaskEnergy(float_image, second_mask);
    return (first_energy + second_energy) / 2.0f;
}

std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)>
Laws::normalizeTextureFeatures(const std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)>& texture_maps) {
    std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)> normalized_texture_maps;
    for (int i = 0; i < static_cast<int>(LawsFeatureType::COUNT); ++i) {
        double min_value = 0.0;
        double max_value = 0.0;
        cv::minMaxLoc(texture_maps[i], &min_value, &max_value);
        double range = max_value - min_value;
        if (range > 0.0) {
            texture_maps[i].convertTo(normalized_texture_maps[i], CV_32F, 1.0 / range, -min_value / range);
        }
        else {
            normalized_texture_maps[i] = cv::Mat::zeros(texture_maps[i].size(), CV_32F);
        }
    }
    return normalized_texture_maps;
}

std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)> Laws::extractAllTextureMaps(const cv::Mat& gray_image) {
    std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)> texture_maps;
    std::vector<std::thread> threads(static_cast<int>(LawsFeatureType::COUNT));
    std::vector<std::exception_ptr> exceptions(static_cast<int>(LawsFeatureType::COUNT));

    for (int i = 0; i < static_cast<int>(LawsFeatureType::COUNT); ++i) {
        LawsFeatureType type = static_cast<LawsFeatureType>(i);
        threads[i] = std::thread(
            [&gray_image, &texture_maps, &exceptions, this, i, type]() {
                try {
                    texture_maps[i] = extractTextureFeatureMap(gray_image, type);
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

std::vector<cv::Mat> Laws::extractTextureFeatures(const cv::Mat& gray_image) {
    std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)> texture_maps = extractAllTextureMaps(gray_image);
    std::array<cv::Mat, static_cast<int>(LawsFeatureType::COUNT)> normalized_maps = normalizeTextureFeatures(texture_maps);
    return std::vector<cv::Mat>(normalized_maps.begin(), normalized_maps.end());
}