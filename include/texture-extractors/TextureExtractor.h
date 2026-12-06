#pragma once
#include <vector>
#include <thread>
#include <exception>
#include <opencv2/opencv.hpp>

class TextureFeatureExtractor {
public:
    virtual ~TextureFeatureExtractor() = default;
    virtual std::vector<cv::Mat> extractTextureFeatures(const cv::Mat& gray_image) = 0;

protected:
    const int WINDOW_SIZE = 7;
    void rethrowExceptions(std::vector<std::thread>& threads, std::vector<std::exception_ptr>& exceptions);
};