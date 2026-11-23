#include "MeanShift.h"
#include <iostream>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <exception>
#include <cstring>

MeanShift::MeanShift(float bandwidth, int max_iterations, float epsilon, int num_samples)
    : bandwidth_(bandwidth), max_iterations_(max_iterations), epsilon_(epsilon), num_samples_(num_samples) {}

bool MeanShift::getMeanOfNeighbors(const cv::Mat& candidates, const std::vector<float>& point, std::vector<float>& mean) {
    std::fill(mean.begin(), mean.end(), 0.0f);

    const int feature_count = candidates.cols;
    const float bandwidth_sq = bandwidth_ * bandwidth_;
    const float* point_ptr = point.data();
    int count = 0;

    for (int i = 0; i < candidates.rows; ++i) {
        const float* feature_ptr = candidates.ptr<float>(i);
        float dist_sq = 0.0f;

        for (int f = 0; f < feature_count; ++f) {
            float diff = point_ptr[f] - feature_ptr[f];
            dist_sq += diff * diff;
        }

        if (dist_sq < bandwidth_sq) {
            for (int f = 0; f < feature_count; ++f) {
                mean[f] += feature_ptr[f];
            }
            ++count;
        }
    }

    if (count == 0) return false;

    const float inverse_count = 1.0f / static_cast<float>(count);
    for (int f = 0; f < feature_count; ++f) {
        mean[f] *= inverse_count;
    }

    return true;
}

cv::Mat MeanShift::shiftToMode(const cv::Mat& candidates, const cv::Mat& point) {
    const int feature_count = candidates.cols;
    const float epsilon_sq = epsilon_ * epsilon_;

    std::vector<float> current(feature_count);
    std::vector<float> next(feature_count);

    std::memcpy(current.data(), point.ptr<float>(0), feature_count * sizeof(float));

    for (int iter = 0; iter < max_iterations_; ++iter) {
        if (!getMeanOfNeighbors(candidates, current, next)) break;

        float shift_sq = 0.0f;
        for (int f = 0; f < feature_count; ++f) {
            float diff = current[f] - next[f];
            shift_sq += diff * diff;
        }

        current.swap(next);

        if (shift_sq < epsilon_sq) break;
    }

    cv::Mat mode(1, feature_count, CV_32F);
    std::memcpy(mode.ptr<float>(0), current.data(), feature_count * sizeof(float));

    return mode;
}

int MeanShift::getStep(const cv::Mat& features, int num_samples) {
    return std::max(1, features.rows / num_samples);
}

bool MeanShift::isNewMode(const cv::Mat& mode, const std::vector<cv::Mat>& modes) {
    const float bandwidth_sq = bandwidth_ * bandwidth_;
    const float* mode_ptr = mode.ptr<float>(0);

    for (const auto& existing_mode : modes) {
        const float* existing_ptr = existing_mode.ptr<float>(0);
        float dist_sq = 0.0f;

        for (int f = 0; f < mode.cols; ++f) {
            float diff = mode_ptr[f] - existing_ptr[f];
            dist_sq += diff * diff;
        }

        if (dist_sq < bandwidth_sq) return false;
    }

    return true;
}

std::vector<cv::Mat> MeanShift::findModes(const cv::Mat& features, int num_samples) {
    const int SEARCH_STEP = 5;
    const int step = getStep(features, num_samples);

    const int candidate_count = (features.rows + SEARCH_STEP - 1) / SEARCH_STEP;
    cv::Mat candidates(candidate_count, features.cols, CV_32F);

    for (int i = 0, j = 0; i < features.rows; i += SEARCH_STEP, ++j) {
        std::memcpy(candidates.ptr<float>(j), features.ptr<float>(i), features.cols * sizeof(float));
    }

    int total_samples = 0;
    for (int i = 0; i < features.rows; i += step) ++total_samples;

    unsigned int hardware_threads = std::thread::hardware_concurrency();
    unsigned int num_threads = std::max(1u, std::min(hardware_threads == 0 ? 1u : hardware_threads, static_cast<unsigned int>(total_samples)));

    std::vector<std::vector<cv::Mat>> thread_modes(num_threads);
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> exceptions(num_threads);

    const int samples_per_thread = (total_samples + static_cast<int>(num_threads) - 1) / static_cast<int>(num_threads);

    for (unsigned int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            try {
                const int start_sample = static_cast<int>(t) * samples_per_thread;
                const int end_sample = std::min((static_cast<int>(t) + 1) * samples_per_thread, total_samples);

                thread_modes[t].reserve(end_sample - start_sample);

                for (int s = start_sample; s < end_sample; ++s) {
                    const int i = s * step;
                    if (i >= features.rows) break;

                    cv::Mat mode = shiftToMode(candidates, features.row(i));
                    thread_modes[t].push_back(std::move(mode));
                }
            }
            catch (...) {
                exceptions[t] = std::current_exception();
            }
        });
    }

    for (auto& thread : threads) thread.join();
    for (const auto& ex : exceptions) if (ex) std::rethrow_exception(ex);

    std::vector<cv::Mat> final_modes;
    final_modes.reserve(total_samples);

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
    if (features.empty() || features.type() != CV_32F) {
        throw std::invalid_argument("Mean Shift expects a non-empty CV_32F feature matrix");
    }

    if (num_samples_ <= 0 || max_iterations_ <= 0 || bandwidth_ <= 0.0f || epsilon_ < 0.0f) {
        throw std::invalid_argument("Invalid Mean Shift parameters");
    }

    const int actual_samples = std::min(num_samples_, features.rows);

    std::vector<cv::Mat> modes = findModes(features, actual_samples);
    std::cout << "Mean Shift: found " << modes.size() << " clusters" << std::endl;

    if (modes.empty()) {
        throw std::runtime_error("Mean Shift failed to find any modes");
    }

    cv::Mat modes_mat;
    cv::vconcat(modes, modes_mat);

    cv::Mat labels(features.rows, 1, CV_32S);

    const int feature_count = features.cols;
    const int mode_count = modes_mat.rows;

    for (int i = 0; i < features.rows; ++i) {
        const float* feature_ptr = features.ptr<float>(i);
        float min_distance = std::numeric_limits<float>::max();
        int nearest_center = -1;

        for (int j = 0; j < mode_count; ++j) {
            const float* mode_ptr = modes_mat.ptr<float>(j);
            float dist_sq = 0.0f;

            for (int f = 0; f < feature_count; ++f) {
                float diff = feature_ptr[f] - mode_ptr[f];
                dist_sq += diff * diff;
            }

            if (dist_sq < min_distance) {
                min_distance = dist_sq;
                nearest_center = j;
            }
        }

        labels.at<int>(i, 0) = nearest_center;
    }

    return labels;
}