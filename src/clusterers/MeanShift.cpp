#include "MeanShift.h"
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <exception>
#include <cstring>

bool MeanShift::getMeanOfNeighbors(const cv::Mat& candidates, const std::vector<float>& point, std::vector<float>& mean) {
    std::fill(mean.begin(), mean.end(), 0.0f);

    const int feature_count = candidates.cols;
    const float* point_ptr = point.data();
    int count = 0;

    for (int i = 0; i < candidates.rows; ++i) {
        const float* feature_ptr = candidates.ptr<float>(i);
        float dist_sq = squaredDistance(point_ptr, feature_ptr, feature_count);

        if (dist_sq < BANDWIDTH_SQUARED) {
            for (int f = 0; f < feature_count; ++f) {
                mean[f] += feature_ptr[f];
            }
            ++count;
        }
    }

    if (count == 0) return false;

    for (int f = 0; f < feature_count; ++f) {
        mean[f] /= count;
    }

    return true;
}

bool MeanShift::stepTowardsMode(const cv::Mat& candidates, std::vector<float>& current, std::vector<float>& next, int feature_count) {
    if (!getMeanOfNeighbors(candidates, current, next)) return false;

    float shift_sq = squaredDistance(current.data(), next.data(), feature_count);
    current.swap(next);

    return shift_sq >= EPSILON_SQUARED;
}

cv::Mat MeanShift::shiftToMode(const cv::Mat& candidates, const cv::Mat& point) {
    const int feature_count = candidates.cols;

    std::vector<float> current(feature_count);
    std::vector<float> next(feature_count);

    std::memcpy(current.data(), point.ptr<float>(0), feature_count * sizeof(float));

    int iter = 0;
    while (iter < MAX_ITERATIONS && stepTowardsMode(candidates, current, next, feature_count)) {
        ++iter;
    }

    cv::Mat mode(1, feature_count, CV_32F);
    std::memcpy(mode.ptr<float>(0), current.data(), feature_count * sizeof(float));

    return mode;
}

int MeanShift::getStep(const cv::Mat& features, int num_samples) {
    return std::max(1, features.rows / num_samples);
}

bool MeanShift::isNewMode(const cv::Mat& mode, const std::vector<cv::Mat>& modes) {
    const float* mode_ptr = mode.ptr<float>(0);

    for (const cv::Mat& existing_mode : modes) {
        const float* existing_ptr = existing_mode.ptr<float>(0);
        float dist_sq = squaredDistance(mode_ptr, existing_ptr, mode.cols);
        if (dist_sq < BANDWIDTH_SQUARED) return false;
    }

    return true;
}

cv::Mat MeanShift::buildCandidates(const cv::Mat& features) {
    int candidate_count = (features.rows + SEARCH_STEP - 1) / SEARCH_STEP;
    cv::Mat candidates(candidate_count, features.cols, CV_32F);

    for (int i = 0, j = 0; i < features.rows; i += SEARCH_STEP, ++j) {
        std::memcpy(candidates.ptr<float>(j), features.ptr<float>(i), features.cols * sizeof(float));
    }

    return candidates;
}

int MeanShift::countSamples(const cv::Mat& features, int step) {
    int total_samples = 0;
    for (int i = 0; i < features.rows; i += step) ++total_samples;
    return total_samples;
}

int MeanShift::computeNumThreads(int total_samples) {
    int hardware_threads = std::thread::hardware_concurrency();
    int num_threads = std::max(MIN_THREADS, std::min(hardware_threads == 0 ? MIN_THREADS : hardware_threads, static_cast<unsigned int>(total_samples)));
    return num_threads;
}

void MeanShift::processSampleRange(const cv::Mat& candidates, const cv::Mat& features, int step, int start_sample, int end_sample, std::vector<cv::Mat>& thread_mode) {
    thread_mode.reserve(end_sample - start_sample);

    for (int s = start_sample; s < end_sample; ++s) {
        int i = s * step;
        if (i >= features.rows) return;

        cv::Mat mode = shiftToMode(candidates, features.row(i));
        thread_mode.push_back(std::move(mode));
    }
}

std::vector<std::vector<cv::Mat>> MeanShift::runWorkers(const cv::Mat& candidates, const cv::Mat& features, int total_samples, int step, int num_threads) {
    std::vector<std::vector<cv::Mat>> thread_modes(num_threads);
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> exceptions(num_threads);

    const int samples_per_thread = (total_samples + num_threads - 1) / num_threads;

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            try {
                int start_sample = t * samples_per_thread;
                int end_sample = std::min((t + 1) * samples_per_thread, total_samples);

                processSampleRange(candidates, features, step, start_sample, end_sample, thread_modes[t]);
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

std::vector<cv::Mat> MeanShift::mergeModes(const std::vector<std::vector<cv::Mat>>& thread_modes, int total_samples) {
    std::vector<cv::Mat> final_modes;
    final_modes.reserve(total_samples);

    for (const std::vector<cv::Mat>& modes : thread_modes) {
        for (const cv::Mat& mode : modes) {
            if (isNewMode(mode, final_modes)) {
                final_modes.push_back(mode);
            }
        }
    }

    return final_modes;
}

std::vector<cv::Mat> MeanShift::findModes(const cv::Mat& features, int num_samples) {
    const int step = getStep(features, num_samples);
    cv::Mat candidates = buildCandidates(features);
    int total_samples = countSamples(features, step);
    int num_threads = computeNumThreads(total_samples);
    std::vector<std::vector<cv::Mat>> thread_modes = runWorkers(candidates, features, total_samples, step, num_threads);
    return mergeModes(thread_modes, total_samples);
}

cv::Mat MeanShift::assignLabels(const cv::Mat& features, const cv::Mat& modes_mat) {
    cv::Mat labels(features.rows, 1, CV_32S);
    for (int i = 0; i < features.rows; ++i) {
        labels.at<int>(i, 0) = findNearestCenter(features.ptr<float>(i), modes_mat);
    }
    return labels;
}

cv::Mat MeanShift::fit(const cv::Mat& features) {
    if (features.empty() || features.type() != CV_32F) {
        throw std::invalid_argument("Mean Shift expects a non-empty CV_32F feature matrix");
    }

    const int actual_samples = std::min(NUM_SAMPLES, features.rows);

    std::vector<cv::Mat> modes = findModes(features, actual_samples);
    std::cout << "Mean Shift: found " << modes.size() << " clusters" << std::endl;

    if (modes.empty()) {
        throw std::runtime_error("Mean Shift failed to find any modes");
    }

    cv::Mat modes_mat;
    cv::vconcat(modes, modes_mat);

    return assignLabels(features, modes_mat);
}