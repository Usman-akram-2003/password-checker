#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace search_demo {
constexpr std::uint64_t kMaxCandidates = 250'000'000;

struct Config {
    std::string target;
    std::string charset;
    int threads = 1;
    std::string schedule = "static";
    std::uint64_t max_candidates = kMaxCandidates;
    std::string stop_file;
};

struct Result {
    bool found = false;
    bool cancelled = false;
    std::string candidate;
    std::uint64_t candidates = 0;
    std::uint64_t search_space = 0;
    double seconds = 0;
    int configured_threads = 1;
    int actual_threads = 1;
    std::vector<std::uint64_t> work_by_thread;
};

std::uint64_t search_space_size(const Config& config);
void validate(const Config& config);
Result sequential_search(const Config& config);
Result parallel_search(const Config& config);
std::string to_json(const Result& sequential, const Result& parallel, const Config& config);
}
