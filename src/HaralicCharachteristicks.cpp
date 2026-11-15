#include "HaralicCharachteristicks.h"
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>

namespace Haralick {
    static void getNeighborDirection(int& dx, int& dy, AngleDegrees angle) {
        switch (angle) {
            case AngleDegrees::ZERO_DEGREE_ANGLE:               dx = 1;  dy = 0;  break;
            case AngleDegrees::FORTY_FIVE_DEGREE_ANGLE:         dx = 1;  dy = -1; break;
            case AngleDegrees::NINETY_DEGREE_ANGLE:             dx = 0;  dy = -1; break;
            case AngleDegrees::HUNDRED_FORTY_FIVE_DEGREE_ANGLE: dx = -1; dy = -1; break;
        }
    }

    static bool bothPixelsInImage(const Pixel& a, const Pixel& b, const cv::Mat& image) {
        return a.isInsideImage(image.cols, image.rows) && b.isInsideImage(image.cols, image.rows);
    }

    static int quantizeValue(int value, int levels) {
        return std::min(value * levels / 256, levels - 1);
    }

    static void addPairToGLCM(cv::Mat& glcm, int val1, int val2) {
        glcm.at<float>(val1, val2) += 1.0f;
        glcm.at<float>(val2, val1) += 1.0f;
    }

    static void normalizeGLCM(cv::Mat& glcm, int count) {
        if (count > 0) {
            glcm /= static_cast<float>(count);
        }
    }

    cv::Mat calculateGLCM(const cv::Mat& image, int x, int y, int window_size, int levels, AngleDegrees angle) {
        cv::Mat glcm = cv::Mat::zeros(levels, levels, CV_32F);
        int half = window_size / 2;
        int count = 0;

        int dx = 0, dy = 0;
        getNeighborDirection(dx, dy, angle);

        for (int wy = -half; wy <= half; ++wy) {
            for (int wx = -half; wx <= half; ++wx) {
                Pixel current_pixel(x + wx, y + wy);
                Pixel neighbor_pixel = current_pixel.getNeighbor(dx, dy);
                
                if (bothPixelsInImage(current_pixel, neighbor_pixel, image)) {
                    int val1 = current_pixel.getValue(image);
                    int val2 = neighbor_pixel.getValue(image);
                    
                    int q_val1 = quantizeValue(val1, levels);
                    int q_val2 = quantizeValue(val2, levels);

                    addPairToGLCM(glcm, q_val1, q_val2);
                    count += 2;
                }
            }
        }

        normalizeGLCM(glcm, count);
        return glcm;
    }

    // ∑P(i,j) * (i - j)^2
    static float contrastTerm(float p, int i, int j) {
        return p * std::pow(i - j, 2);
    }

    // ∑P(i,j) / (1 + (i - j)^2)
    static float homogeneityTerm(float p, int i, int j) {
        return p / (1.0f + std::pow(i - j, 2));
    }

    // ∑P(i,j)^2
    static float energyTerm(float p, int i, int j) {
        return std::pow(p, 2);
    }

    // ∑-P(i,j) * log2(P(i,j))
    static float entropyTerm(float p, int i, int j) {
        if (p > 0.0f) {
            return -p * std::log2(p);
        }
        return 0.0f;
    }

    static float calcContrast(const cv::Mat& glcm) {
        float res = 0.0f;
        for (int i = 0; i < glcm.rows; ++i)
            for (int j = 0; j < glcm.cols; ++j)
                res += contrastTerm(glcm.at<float>(i, j), i, j);
        return res;
    }

    static float calcHomogeneity(const cv::Mat& glcm) {
        float res = 0.0f;
        for (int i = 0; i < glcm.rows; ++i)
            for (int j = 0; j < glcm.cols; ++j)
                res += homogeneityTerm(glcm.at<float>(i, j), i, j);
        return res;
    }

    static float calcEnergy(const cv::Mat& glcm) {
        float res = 0.0f;
        for (int i = 0; i < glcm.rows; ++i)
            for (int j = 0; j < glcm.cols; ++j)
                res += energyTerm(glcm.at<float>(i, j), i, j);
        return res;
    }

    static float calcEntropy(const cv::Mat& glcm) {
        float res = 0.0f;
        for (int i = 0; i < glcm.rows; ++i)
            for (int j = 0; j < glcm.cols; ++j)
                res += entropyTerm(glcm.at<float>(i, j), i, j);
        return res;
    }

    float calculateAverageFeature(const cv::Mat& image, int x, int y, int window_size, int levels, int feature_type) {
        const std::array<AngleDegrees, 4> all_angles = {
            AngleDegrees::ZERO_DEGREE_ANGLE,
            AngleDegrees::FORTY_FIVE_DEGREE_ANGLE,
            AngleDegrees::NINETY_DEGREE_ANGLE,
            AngleDegrees::HUNDRED_FORTY_FIVE_DEGREE_ANGLE
        };

        float sum = 0.0f;
        for (const AngleDegrees& angle : all_angles) {
            cv::Mat glcm = calculateGLCM(image, x, y, window_size, levels, angle);
            float val = 0.0f;
            switch (feature_type) {
                case 0: val = calcContrast(glcm); break;
                case 1: val = calcHomogeneity(glcm); break;
                case 2: val = calcEnergy(glcm); break;
                case 3: val = calcEntropy(glcm); break;
            }
            sum += val;
        }
        return sum / 4.0f;
    }

    cv::Mat extractTextureFeatureMap(const cv::Mat& image, int window_size, int levels, int feature_type) {
        cv::Mat feature_map = cv::Mat::zeros(image.size(), CV_32F);
        int half = window_size / 2;

        for (int y = half; y < image.rows - half; ++y) {
            for (int x = half; x < image.cols - half; ++x) {
                feature_map.at<float>(y, x) = calculateAverageFeature(image, x, y, window_size, levels, feature_type);
            }
        }
        return feature_map;
    }
}