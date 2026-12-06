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

    cv::Mat blurImage(const cv::Mat& src) {
        cv::Mat dst;
        cv::bilateralFilter(src, dst, 9, 75, 75);
        return dst;
    }

    cv::Mat convertToHSV(const cv::Mat& src) {
        cv::Mat dst;
        cv::cvtColor(src, dst, cv::COLOR_BGR2HSV);
        return dst;
    }

    cv::Mat getGrayImage(const cv::Mat& original){
        cv::Mat gray_image;
        cv::cvtColor(original, gray_image, cv::COLOR_BGR2GRAY);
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

    cv::Mat colorizeClusters(const cv::Mat& labels, int num_clusters) {
        cv::Mat colored(labels.size(), CV_8UC3);

        for (int y = 0; y < labels.rows; ++y) {
            for (int x = 0; x < labels.cols; ++x) {
                int cluster = labels.at<int>(y, x);
            
                uchar r = static_cast<uchar>((cluster * 100) % 256);
                uchar g = static_cast<uchar>((cluster * 69) % 256);
                uchar b = static_cast<uchar>((cluster * 522) % 256);
            
             colored.at<cv::Vec3b>(y, x) = cv::Vec3b(b, g, r);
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