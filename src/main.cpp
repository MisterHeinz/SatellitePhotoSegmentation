#include <iostream>
#include <exception>
#include <string>
#include <filesystem>
#include <algorithm> 
#include <array>
#include <vector>
#include <memory>

#include <opencv2/opencv.hpp>
#include "Utils.h"
#include "HaralicCharachteristicks.h"
#include "Clusterer.h"
#include "KMeans.h"
#include "MeanShift.h"
#include "CharacteristicExtractor.h"

const int K_CLUSTERS = 5;
const float BANDWIDTH = 0.15f;
const std::filesystem::path OUTPUT_DIR = "../results";

std::string getExtension(const std::filesystem::path& file_path) {
    std::string ext = file_path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext;
}

bool isValidImagePath(const std::string& path) {
    if (path.empty()) {
        std::cerr << "Error: empty path" << std::endl;
        return false;
    }

    std::filesystem::path file_path(path);
    if (!std::filesystem::exists(file_path)) {
        std::cerr << "Error: couldn't find file\n";
        return false;
    }
    if (!std::filesystem::is_regular_file(file_path)) {
        std::cerr << "Error: given path is not a file\n";
        return false;
    }

    std::string ext = getExtension(file_path);

    if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp" && ext != ".tif" && ext != ".tiff") {
        std::cerr << "Error: unsuported file extenstion\n";
        std::cerr << "Supported extensions: .jpg, .jpeg, .png, .bmp, .tif, .tiff\n";
        return false;
    }

    return true;
}

std::string getImagePath() {
    std::string path = "";
    std::cout << "Enter image path: ";
    std::getline(std::cin >> std::ws, path);
    return path;
}

void saveResult(const cv::Mat& image, const std::string& filename) {
    if (!std::filesystem::exists(OUTPUT_DIR)) {
        std::filesystem::create_directory(OUTPUT_DIR);
    }
    std::filesystem::path output_path = OUTPUT_DIR / filename;
    cv::imwrite(output_path.string(), image);
}



cv::Mat runClusterer(Clusterer& clusterer, const cv::Mat& features, const cv::Mat& image) 
{
    cv::Mat flat_labels = clusterer.fit(features);
    
    int out_num_clusters = Utils::getNumberOfClusters(flat_labels);
    
    cv::Mat labels_map = Utils::reshapeLabelsToMap(flat_labels, image.size());
    return Utils::colorizeClusters(labels_map, out_num_clusters);
}

void processImage(const std::string& image_path) {
    cv::Mat original_image = Utils::loadImage(image_path);

    std::cout << "Preparing image to calculations..." << std::endl;
    cv::Mat small_image = Utils::shrinkImage(original_image);
    cv::Mat hsv_image = Utils::convertToHSV(small_image); 
    cv::Mat gray_image = Utils::getGrayImage(small_image);
    std::cout << "Image prepared" << std::endl;

    std::cout << "Calculating feature matrix..." << std::endl;
    CharacteristicExtractor extractor;
    cv::Mat features = extractor.buildFeatureMatrix(gray_image, hsv_image);
    std::cout << "Feature matrix calculated" << std::endl;

    std::cout << "Running K-Means..." << std::endl;
    KMeans kmeans(K_CLUSTERS);
    cv::Mat kmeans_result = runClusterer(kmeans, features, small_image);
    saveResult(kmeans_result, "01_segmented_kmeans.jpg");
    std::cout << "K-Means finished" << std::endl;

    std::cout << "Running Mean Shift..." << std::endl;
    MeanShift mean_shift(BANDWIDTH);
    cv::Mat mean_shift_result = runClusterer(mean_shift, features, small_image);
    saveResult(mean_shift_result, "02_segmented_meanshift.jpg");
    std::cout << "Mean Shift finished "<< std::endl;

    std::cout << "All results successfully saved to: " << std::filesystem::absolute(OUTPUT_DIR).string() << std::endl;
}

int main() {
    std::string image_path = getImagePath();
    if (!isValidImagePath(image_path)) {
        return 1;
    }

    try {
        processImage(image_path);
    } 
    catch (const std::invalid_argument& e) {
        std::cerr << "Failed loading image: " << e.what() << std::endl;
        return 2;
    }
    catch (const std::exception& e) {
        std::cerr << "Unexpected error: " << e.what() << std::endl;
        return 3;
    }
    catch (...) {
        std::cerr << "Unknown error happened\n";
        return 4;
    }
    
    return 0;
}