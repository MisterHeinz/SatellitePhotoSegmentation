#include "TextureExtractor.h"

void TextureFeatureExtractor::rethrowExceptions(std::vector<std::thread>& threads, std::vector<std::exception_ptr>& exceptions) {
    for (auto& thread : threads) {
        thread.join();
    }
    for (const auto& exception : exceptions) {
        if (exception) {
            std::rethrow_exception(exception);
        }
    }
}