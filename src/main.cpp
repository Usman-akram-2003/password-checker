#include "search.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    search_demo::Config config;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + arg);
            const std::string value = argv[++i];
            if (arg == "--target") config.target = value;
            else if (arg == "--charset") config.charset = value;
            else if (arg == "--threads") config.threads = std::stoi(value);
            else if (arg == "--schedule") config.schedule = value;
            else if (arg == "--limit") config.max_candidates = std::stoull(value);
            else if (arg == "--stop-file") config.stop_file = value;
            else throw std::invalid_argument("Unknown option: " + arg);
        }
        search_demo::validate(config);
        const auto seq = search_demo::sequential_search(config);
        const auto par = search_demo::parallel_search(config);
        std::cout << search_demo::to_json(seq, par, config) << '\n';
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 2;
    }
}
