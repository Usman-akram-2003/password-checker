#include "search.h"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    using namespace search_demo;
    Config config{"ba", "ab", 2, "static", kMaxCandidates, ""};
    validate(config);
    const auto seq = sequential_search(config);
    const auto par = parallel_search(config);
    assert(seq.found && par.found);
    assert(seq.candidate == config.target && par.candidate == config.target);
    assert(seq.candidates == 3);
    assert(par.candidates >= 1 && par.candidates <= 4);
    assert(par.actual_threads >= 1 && par.actual_threads <= 2);
    std::uint64_t work = 0;
    for (auto n : par.work_by_thread) work += n;
    assert(work == par.candidates);
    config.target = "c";
    bool rejected = false;
    try { validate(config); } catch (...) { rejected = true; }
    assert(rejected);
    std::cout << "engine checks passed\n";
}
