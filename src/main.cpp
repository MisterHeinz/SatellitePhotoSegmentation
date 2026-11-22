#include <iostream>
#include <exception>
#include <string>
#include <filesystem>
#include <algorithm> 
#include <array>
#include <vector>

#include <opencv2/opencv.hpp>
#include "Utils.h"
#include "HaralicCharachteristicks.h"
#include "Clusterer.h"
#include "CharacteristicExtractor.h"

const int K_CLUSTERS = 6;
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

void saveResut(const cv::Mat& image){
    if (!std::filesystem::exists(OUTPUT_DIR)) {
        std::filesystem::create_directory(OUTPUT_DIR);
    }
    std::filesystem::path output_path = OUTPUT_DIR / "01_segmented_kmeans.jpg";
    cv::imwrite(output_path.string(), image);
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

    std::cout << "Running CUSTOM K-Means on..." << std::endl;
    KMeans kmeans(K_CLUSTERS);
    cv::Mat flat_labels = kmeans.fit(features);
    cv::Mat labels_map = Utils::reshapeLabelsToMap(flat_labels, small_image.size());
    std::cout << "K-Means finished" << std::endl;

    std::cout << "Colorizing result..." << std::endl;
    cv::Mat segmented_image = Utils::colorizeClusters(labels_map, K_CLUSTERS);
    std::cout << "Result colorized..." << std::endl;

    std::cout << "Saving results..." << std::endl;
    saveResut(segmented_image);
    std::cout << "Results successfully saved to: " << std::filesystem::absolute(OUTPUT_DIR).string() << std::endl;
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