#include "MeanShift.h"
#include <iostream>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <exception>

MeanShift::MeanShift(float bandwidth, int max_iterations, float epsilon, int num_samples)
    : bandwidth_(bandwidth), max_iterations_(max_iterations), epsilon_(epsilon), num_samples_(num_samples) {}

// Ускоренная версия: считаем сумму на лету, без лишних аллокаций
cv::Mat MeanShift::getMeanOfNeighbors(const cv::Mat& features, const cv::Mat& point) {
    cv::Mat sum = cv::Mat::zeros(1, features.cols, CV_32F);
    int count = 0;

    for (int i = 0; i < features.rows; ++i) {
        float dist = calculateDistance(point, features.row(i));
        if (dist < bandwidth_) {
            for (int f = 0; f < features.cols; ++f) {
                sum.at<float>(0, f) += features.at<float>(i, f);
            }
            count++;
        }
    }

    if (count == 0) return cv::Mat(); // Нет соседей
    return sum / static_cast<float>(count); // Возвращаем среднее
}

cv::Mat MeanShift::shiftToMode(const cv::Mat& features, cv::Mat point) {
    for (int iter = 0; iter < max_iterations_; ++iter) {
        cv::Mat new_point = getMeanOfNeighbors(features, point);
        if (new_point.empty()) return point;

        float shift = calculateDistance(point, new_point);
        point = new_point;

        if (shift < epsilon_) return point;
    }
    return point;
}

int MeanShift::getStep(const cv::Mat& features, int num_samples) {
    return std::max(1, features.rows / num_samples);
}

bool MeanShift::isNewMode(const cv::Mat& mode, const std::vector<cv::Mat>& modes) {
    for (const auto& existing_mode : modes) {
        if (calculateDistance(existing_mode, mode) < bandwidth_ / 2.0f) {
            return false;
        }
    }
    return true;
}

std::vector<cv::Mat> MeanShift::findModes(const cv::Mat& features, int num_samples) {
    int step = getStep(features, num_samples);
    
    unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency());
    
    std::vector<std::vector<cv::Mat>> thread_modes(num_threads);
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> exceptions(num_threads);

    int total_samples = 0;
    for (int i = 0; i < features.rows; i += step) {
        total_samples++;
    }
    int samples_per_thread = (total_samples + num_threads - 1) / num_threads;

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t, samples_per_thread, step]() {
            try {
                int start_sample = t * samples_per_thread;
                int end_sample = std::min((t + 1) * samples_per_thread, total_samples);

                for (int s = start_sample; s < end_sample; ++s) {
                    int i = s * step;
                    if (i >= features.rows) break;
                    cv::Mat mode = shiftToMode(features, features.row(i).clone());
                    thread_modes[t].push_back(mode);
                }
            } catch (...) {
                exceptions[t] = std::current_exception();
            }
        });
    }

    for (auto& thread : threads) thread.join();
    for (auto& ex : exceptions) if (ex) std::rethrow_exception(ex);

    std::vector<cv::Mat> final_modes;
    for (const auto& modes : thread_modes) {
        for (const auto& mode : modes) {
            if (isNewMode(mode, final_modes)) {
                final_modes.push_back(mode);
            }
        }
    }

    return final_modes;
}

cv::Mat MeanShift::fit(const cv::Mat& features) {
    int actual_samples = std::min(num_samples_, features.rows);
    
    std::cout << "Mean Shift: searching modes (sampling " << actual_samples 
              << " of " << features.rows << ")..." << std::endl;

    std::vector<cv::Mat> modes = findModes(features, actual_samples);
    std::cout << "Mean Shift: found " << modes.size() << " clusters" << std::endl;

    if (modes.empty()) {
        throw std::runtime_error("Mean Shift failed to find any modes");
    }

    cv::Mat modes_mat;
    cv::vconcat(modes, modes_mat);

    cv::Mat labels(features.rows, 1, CV_32S);
    for (int i = 0; i < features.rows; ++i) {
        labels.at<int>(i, 0) = findNearestCenter(features.row(i), modes_mat);
    }
    return labels;
}