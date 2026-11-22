#include "Utils.h"
#include <iostream>
#include <exception>

namespace Utils {
    cv::Mat loadImage(const std::string& path) {
        cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
        if (img.empty()) {
            throw std::invalid_argument("couldn't read image");
        }
        return img;
    }

    cv::Mat convertToHSV(const cv::Mat& src) {
        cv::Mat dst;
        cv::cvtColor(src, dst, cv::COLOR_BGR2HSV);
        return dst;
    }

    cv::Mat shrinkImage(const cv::Mat& original){
        cv::Mat small_image;
        cv::resize(original, small_image, cv::Size(), X_AXIS_SHRINKAGE_MULTIPLIER, Y_AXIS_SHRINKAGE_MULTIPLIER);
        return small_image;
    }   

    cv::Mat getGrayImage(const cv::Mat& original){
        cv::Mat gray_image;
        cv::cvtColor(original, gray_image, GRAY_CONVERSION_CODE);
        return gray_image;
    }

    cv::Mat reshapeLabelsToMap(const cv::Mat& flat_labels, const cv::Size& image_size) {
        cv::Mat labels_map(image_size, CV_32S);
    
        for (int y = 0; y < image_size.height; ++y) {
            for (int x = 0; x < image_size.width; ++x) {
                labels_map.at<int>(y, x) = flat_labels.at<int>(y * image_size.width + x, 0);
            }
        }
    
        return labels_map;
    }

    cv::Mat colorizeClusters(const cv::Mat& labels, int) {
        cv::Mat colored(labels.size(), CV_8UC3);

        std::vector<cv::Vec3b> colors = {
            cv::Vec3b(255, 0, 0),
            cv::Vec3b(0, 255, 0),
            cv::Vec3b(0, 0, 255),
            cv::Vec3b(255, 255, 0),
            cv::Vec3b(255, 0, 255),
            cv::Vec3b(0, 255, 255),
            cv::Vec3b(125, 125, 125),
            cv::Vec3b(0, 0, 0),
            cv::Vec3b(255, 255, 255),
        };

        for (int y = 0; y < labels.rows; ++y) {
            for (int x = 0; x < labels.cols; ++x) {
                int cluster = labels.at<int>(y, x);

                colored.at<cv::Vec3b>(y, x) = colors[cluster % colors.size()];
            }
        }

        return colored;
    }

    int getNumberOfClusters(const cv::Mat& labels){
        double min_label, max_label;
        cv::minMaxLoc(labels, &min_label, &max_label);
        return static_cast<int>(max_label) + 1;
    }
}