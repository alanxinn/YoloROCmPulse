#pragma once
#include "common/paths.hpp"

#include <fstream>
#include <yaml-cpp/yaml.h>

namespace io {
inline YAML::Node loadYaml(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw YAML::BadFile(paths::utf8(path));
    return YAML::Load(input);
}
} // namespace io
