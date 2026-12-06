#include "MeanShift.h"
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <exception>
#include <cstring>

bool MeanShift::getMeanOfNeighbors(const std::vector<float>& point, std::vector<float>& mean) {
    std::fill(mean.begin(), mean.end(), 0.0f);

    const float* point_ptr = point.data();
    int count = 0;

    for (int i = 0; i < candidates_.rows; ++i) {
        const float* candidate_ptr = candidates_.ptr<float>(i);

        float dist_sq = squaredDistance(point_ptr, candidate_ptr, num_features_);

        if (dist_sq < BANDWIDTH_SQUARED) {
            for (int f = 0; f < num_features_; ++f) {
                mean[f] += candidate_ptr[f];
            }
            ++count;
        }
    }

    if (count == 0) return false;

    for (int f = 0; f < num_features_; ++f) {
        mean[f] /= count;
    }

    return true;
}

bool MeanShift::stepTowardsMode(std::vector<float>& current, std::vector<float>& next) {
    if (!getMeanOfNeighbors(current, next)) return false;

    float shift_sq = squaredDistance(current.data(), next.data(), static_cast<int>(current.size()));
    current.swap(next);

    return shift_sq >= EPSILON_SQUARED;
}

cv::Mat MeanShift::shiftToMode(const cv::Mat& point) {
    std::vector<float> current(num_features_);
    std::vector<float> next(num_features_);

    std::memcpy(current.data(), point.ptr<float>(0), num_features_ * sizeof(float));

    bool stepped = true;
    for (int i = 0; i < MAX_ITERATIONS && stepped; i++) {
        stepped = stepTowardsMode(current, next);
    }

    cv::Mat mode(1, num_features_, CV_32F);
    std::memcpy(mode.ptr<float>(0), current.data(), num_features_ * sizeof(float));

    return mode;
}

int MeanShift::countSamples() {
    int total_samples = 0;
    for (int i = 0; i < num_points_; i += step_) ++total_samples;
    return total_samples;
}

int MeanShift::computeNumThreads() {
    unsigned int hardware_threads = std::thread::hardware_concurrency();
    int num_threads = std::max(MIN_THREADS, hardware_threads);
    return num_threads;
}

void MeanShift::processSampleRange(int start_sample, int end_sample, std::vector<cv::Mat>& thread_mode) {
    thread_mode.reserve(end_sample - start_sample);

    for (int s = start_sample; s < end_sample; ++s) {
        int i = s * step_;
        cv::Mat mode = shiftToMode(features_.row(i));
        thread_mode.push_back(std::move(mode));
    }
}

std::vector<std::vector<cv::Mat>> MeanShift::runWorkers() {
    int num_threads = computeNumThreads();
    std::vector<std::vector<cv::Mat>> thread_modes(num_threads);
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> exceptions(num_threads);
    int samples_per_thread = (total_samples_ + num_threads - 1) / num_threads;

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            try {
                int start_sample = t * samples_per_thread;
                int end_sample = std::min((t + 1) * samples_per_thread, total_samples_);

                processSampleRange(start_sample, end_sample, thread_modes[t]);
            }
            catch (...) {
                exceptions[t] = std::current_exception();
            }
        });
    }

    for (std::thread& thread : threads) thread.join();
    for (const std::exception_ptr& ex : exceptions) if (ex) std::rethrow_exception(ex);

    return thread_modes;
}

bool MeanShift::isNewMode(const cv::Mat& mode, const std::vector<cv::Mat>& modes) {
    const float* mode_ptr = mode.ptr<float>(0);

    for (const cv::Mat& existing_mode : modes) {
        const float* existing_ptr = existing_mode.ptr<float>(0);
        float dist_sq = squaredDistance(mode_ptr, existing_ptr, num_features_);
        if (dist_sq < BANDWIDTH_SQUARED) return false;
    }

    return true;
}

std::vector<cv::Mat> MeanShift::mergeModes(const std::vector<std::vector<cv::Mat>>& thread_modes) {
    std::vector<cv::Mat> final_modes;
    final_modes.reserve(total_samples_);

    for (const std::vector<cv::Mat>& modes : thread_modes) {
        for (const cv::Mat& mode : modes) {
            if (isNewMode(mode, final_modes)) {
                final_modes.push_back(mode);
            }
        }
    }

    return final_modes;
}

int MeanShift::getStep(int num_samples) {
    return num_points_ / num_samples;
}

cv::Mat MeanShift::buildCandidates() {
    int candidate_count = (num_points_ + SEARCH_STEP - 1) / SEARCH_STEP;
    cv::Mat candidates(candidate_count, num_features_, CV_32F);

    for (int i = 0, j = 0; i < num_points_; i += SEARCH_STEP, ++j) {
        std::memcpy(candidates.ptr<float>(j), features_.ptr<float>(i), num_features_ * sizeof(float));
    }

    return candidates;
}

std::vector<cv::Mat> MeanShift::findModes(int num_samples) {
    step_ = getStep(num_samples);
    candidates_ = buildCandidates();
    total_samples_ = countSamples();

    std::vector<std::vector<cv::Mat>> thread_modes = runWorkers();
    return mergeModes(thread_modes);
}

cv::Mat MeanShift::assignLabels(const cv::Mat& modes_mat) {
    cv::Mat labels(num_points_, 1, CV_32S);

    for (int i = 0; i < num_points_; ++i) {
        labels.at<int>(i, 0) = findNearestCenter(features_.ptr<float>(i), modes_mat);
    }

    return labels;
}

cv::Mat MeanShift::fit() {
    std::vector<cv::Mat> modes = findModes(ACTUAL_SAMPLES);
    std::cout << "Mean Shift: found " << modes.size() << " clusters" << std::endl;

    cv::Mat modes_mat;
    cv::vconcat(modes, modes_mat);

    return assignLabels(modes_mat);
}