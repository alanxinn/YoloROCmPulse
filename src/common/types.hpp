#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using V = std::vector<float>;
using Str = std::string;

inline void require(bool ok, const Str &message) {
    if (!ok)
        throw std::runtime_error(message);
}

// Recoverable non-finite loss/gradient signal, caught by the trainer's NaN recovery
// (upstream trainer.py:1144 _handle_nan_recovery). Derives from runtime_error so any
// existing catch(runtime_error) sites keep working.
struct NonfiniteLoss : std::runtime_error {
    using std::runtime_error::runtime_error;
};

using std::cerr;
using std::size_t;
using std::cout;
using std::endl;
using std::exception;
using std::function;
using std::inner_product;
using std::make_shared;
using std::make_unique;
using std::map;
using std::max;
using std::min;
using std::mt19937;
using std::multimap;
using std::multiplies;
using std::normal_distribution;
using std::pair;
using std::runtime_error;
using std::set;
using std::shared_ptr;
using std::string;
using std::swap;
using std::to_string;
using std::uniform_real_distribution;
using std::unique_ptr;
using std::vector;
