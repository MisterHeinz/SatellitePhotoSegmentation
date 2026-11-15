#include <iostream>
#include <exception>
#include <string>
#include <filesystem>
#include <algorithm> 

#include <opencv2/opencv.hpp>
#include "Utils.h"
#include "HaralicCharachteristicks.h"

const int WINDOW_SIZE = 5;
const int LEVELS_OF_QUANTATION = 8;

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

void prepareImage(){

}

void processImage(const std::string& image_path) {
    cv::Mat original_image = Utils::loadImage(image_path);

    std::cout << "Preparing image to calculations...";
    cv::Mat small_image = Utils::shrinkImage(original_image);
    cv::Mat hsv_image = Utils::convertToHSV(small_image); 
    cv::Mat gray_image = Utils::getGrayImage(small_image);

    int feature_type = 0;
    cv::Mat contrast_map = Haralick::extractTextureFeatureMap(gray_image, WINDOW_SIZE, LEVELS_OF_QUANTATION, feature_type);
    std::cout << "Texture map calculated successfully!" << std::endl;

    cv::Mat contrast_visual;
    cv::normalize(contrast_map, contrast_visual, 0, 255, cv::NORM_MINMAX, CV_8U);

    std::filesystem::path outputDir = "../results";
    if (!std::filesystem::exists(outputDir)) {
        std::filesystem::create_directory(outputDir);
    }

    std::cout << "Results saved to: " << std::filesystem::absolute(outputDir).string() << std::endl;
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