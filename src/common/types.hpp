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
