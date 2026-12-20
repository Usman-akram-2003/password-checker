#include "search.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <omp.h>
#include <sstream>
#include <stdexcept>

namespace search_demo {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t kPollMask = 0x3fff;

bool stop_requested(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream file(path);
    return file.good();
}

std::string candidate_at(std::uint64_t index, std::size_t length, const std::string& alphabet) {
    std::string candidate(length, alphabet.front());
    for (std::size_t pos = length; pos > 0; --pos) {
        candidate[pos - 1] = alphabet[index % alphabet.size()];
        index /= alphabet.size();
    }
    return candidate;
}

std::string json_escape(const std::string& value) {
    std::ostringstream out;
    for (const unsigned char c : value) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: if (c < 0x20) out << "?"; else out << static_cast<char>(c);
        }
    }
    return out.str();
}

void append_result(std::ostringstream& out, const Result& r) {
    const double speed = r.seconds > 0 ? static_cast<double>(r.candidates) / r.seconds : 0;
    out << "{\"found\":" << (r.found ? "true" : "false")
        << ",\"cancelled\":" << (r.cancelled ? "true" : "false")
        << ",\"candidate\":\"" << json_escape(r.candidate) << "\""
        << ",\"candidates\":" << r.candidates
        << ",\"search_space\":" << r.search_space
        << ",\"seconds\":" << r.seconds
        << ",\"throughput\":" << speed
        << ",\"configured_threads\":" << r.configured_threads
        << ",\"actual_threads\":" << r.actual_threads
        << ",\"work_by_thread\":[";
    for (std::size_t i = 0; i < r.work_by_thread.size(); ++i) {
        if (i) out << ',';
        out << r.work_by_thread[i];
    }
    out << "]}";
}
}

std::uint64_t search_space_size(const Config& config) {
    if (config.charset.empty() || config.target.empty()) return 0;
    std::uint64_t size = 1;
    for (std::size_t i = 0; i < config.target.size(); ++i) {
        if (size > config.max_candidates / config.charset.size())
            throw std::invalid_argument("Search space exceeds the configured candidate limit");
        size *= config.charset.size();
    }
    return size;
}

void validate(const Config& config) {
    if (config.target.empty()) throw std::invalid_argument("Test password cannot be empty");
    if (config.charset.empty()) throw std::invalid_argument("Character set cannot be empty");
    if (config.charset.size() > 256) throw std::invalid_argument("Character set is too large (maximum 256 bytes)");
    if (config.target.size() > 12) throw std::invalid_argument("Password length exceeds the demo limit of 12 bytes");
    if (config.threads < 1 || config.threads > omp_get_num_procs() * 2)
        throw std::invalid_argument("Thread count must be between 1 and twice the available logical processors");
    if (config.schedule != "static" && config.schedule != "dynamic")
        throw std::invalid_argument("Schedule must be static or dynamic");
    std::string unique;
    for (char c : config.charset) {
        if (unique.find(c) != std::string::npos)
            throw std::invalid_argument("Character set must not contain duplicate characters");
        unique.push_back(c);
    }
    for (char c : config.target) if (config.charset.find(c) == std::string::npos)
        throw std::invalid_argument("Every test-password character must exist in the selected character set");
    (void)search_space_size(config);
}

Result sequential_search(const Config& config) {
    Result result;
    result.search_space = search_space_size(config);
    result.configured_threads = 1;
    result.actual_threads = 1;
    result.work_by_thread = {0};
    const auto start = Clock::now();
    for (std::uint64_t i = 0; i < result.search_space; ++i) {
        if ((i & kPollMask) == 0 && stop_requested(config.stop_file)) { result.cancelled = true; break; }
        ++result.candidates;
        ++result.work_by_thread[0];
        const auto candidate = candidate_at(i, config.target.size(), config.charset);
        if (candidate == config.target) { result.found = true; result.candidate = candidate; break; }
    }
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

Result parallel_search(const Config& config) {
    Result result;
    result.search_space = search_space_size(config);
    result.configured_threads = config.threads;
    result.work_by_thread.assign(static_cast<std::size_t>(config.threads), 0);
    std::atomic<std::uint64_t> best(result.search_space);
    std::atomic<bool> cancelled(false);
    int actual = 0;
    omp_sched_t sched = config.schedule == "static" ? omp_sched_static : omp_sched_dynamic;
    omp_set_schedule(sched, config.schedule == "dynamic" ? 64 : 0);
    omp_set_num_threads(config.threads);
    const auto start = Clock::now();

    // The loop index partitions the real candidate space. Each worker owns its local count;
    // the atomic best index safely publishes discoveries and prunes later candidates.
    // OpenMP's runtime scheduling clause makes static and dynamic experiments meaningful.
#pragma omp parallel shared(actual, result, best, cancelled)
    {
        const int tid = omp_get_thread_num();
#pragma omp single
        actual = omp_get_num_threads();
        std::uint64_t local_count = 0;
#pragma omp for schedule(runtime)
        for (std::int64_t raw = 0; raw < static_cast<std::int64_t>(result.search_space); ++raw) {
            const auto i = static_cast<std::uint64_t>(raw);
            if ((i & kPollMask) == 0 && stop_requested(config.stop_file)) cancelled.store(true, std::memory_order_relaxed);
            if (cancelled.load(std::memory_order_relaxed)) continue;
            if (i >= best.load(std::memory_order_relaxed)) continue;
            ++local_count;
            const auto candidate = candidate_at(i, config.target.size(), config.charset);
            if (candidate == config.target) {
                auto prior = best.load(std::memory_order_relaxed);
                while (i < prior && !best.compare_exchange_weak(prior, i, std::memory_order_relaxed)) {}
            }
        }
        result.work_by_thread[static_cast<std::size_t>(tid)] = local_count;
    }
    result.actual_threads = actual;
    result.cancelled = cancelled.load(std::memory_order_relaxed);
    const auto found_index = best.load(std::memory_order_relaxed);
    result.found = found_index < result.search_space;
    if (result.found) result.candidate = config.target;
    for (auto count : result.work_by_thread) result.candidates += count;
    result.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

std::string to_json(const Result& sequential, const Result& parallel, const Config& config) {
    const double speedup = parallel.seconds > 0 ? sequential.seconds / parallel.seconds : 0;
    const double efficiency = parallel.actual_threads > 0 ? speedup / parallel.actual_threads : 0;
    std::ostringstream out;
    out.precision(10);
    out << "{\"target_length\":" << config.target.size()
        << ",\"charset_size\":" << config.charset.size()
        << ",\"schedule\":\"" << config.schedule << "\""
        << ",\"max_threads\":" << omp_get_num_procs()
        << ",\"sequential\":";
    append_result(out, sequential);
    out << ",\"parallel\":";
    append_result(out, parallel);
    out << ",\"speedup\":" << speedup << ",\"efficiency\":" << efficiency << "}";
    return out.str();
}
}
