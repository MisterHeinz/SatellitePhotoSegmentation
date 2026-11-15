#pragma once
#include <opencv2/opencv.hpp>

namespace Haralick {
    class Pixel {
    private:
        int x_;
        int y_;
    public: 
        Pixel(int x, int y) : x_(x), y_(y) {}

        int x() const {
            return x_;
        }
        int y() const {
            return y_;
        }

        bool isInsideImage(int width, int height) const {
            return x_ >= 0 && x_ < width && y_ >= 0 && y_ < height;
        }

        Pixel getNeighbor(int dx, int dy) const {
            return Pixel(x_ + dx, y_ + dy);
        }

        int getValue(const cv::Mat& image) const {
            return image.at<uchar>(y_, x_);
        }
    };

    enum class AngleDegrees {
        ZERO_DEGREE_ANGLE,              
        FORTY_FIVE_DEGREE_ANGLE,         
        NINETY_DEGREE_ANGLE,             
        HUNDRED_FORTY_FIVE_DEGREE_ANGLE  
    };

    cv::Mat calculateGLCM(const cv::Mat& grayImage, int x, int y, int windowSize, int levels, AngleDegrees angle);
    float calculateAverageFeature(const cv::Mat& grayImage, int x, int y, int windowSize, int levels, int featureType);
    cv::Mat extractTextureFeatureMap(const cv::Mat& grayImage, int windowSize, int levels, int featureType);
}