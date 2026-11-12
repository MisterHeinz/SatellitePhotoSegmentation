#include <iostream>
#include <exception>
#include <string>
#include <filesystem>
#include <algorithm> 

#include "Utils.h"

const int HSV_CONVESRION_CODE = cv::COLOR_BGR2HSV;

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

int main() {
    std::string image_path = getImagePath();
    if (!isValidImagePath(image_path)) {
        return 1;
    }

    cv::Mat original_image;

    try {
        original_image = Utils::loadImage(image_path);
        std::cout << "Image loaded successfully" << std::endl;

        cv::Mat hsv_image = Utils::convertColorSpace(original_image, HSV_CONVESRION_CODE);
        std::cout << "Image converted to HSV" << std::endl;
    } 
    catch (const std::invalid_argument& e) {
        std::cerr << "Failed loading image: " << e.what() << std::endl;
        return 2;
    }
    catch (const std::exception& e) {
        std::cerr << "Unexpected  error: " << e.what() << std::endl;
        return 3;
    }
    catch (...) {
        std::cerr << "Uknown error happend\n";
        return 4;
    }
    
    return 0;
}