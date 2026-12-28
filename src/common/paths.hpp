#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace paths {
// Preserve native paths for filesystem operations. Only CLI, YAML and external text APIs use UTF-8.
inline std::filesystem::path fromUtf8(std::string_view text) {
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

inline std::string utf8(const std::filesystem::path &path) {
    auto text = path.u8string();
    return {reinterpret_cast<const char *>(text.data()), text.size()};
}
} // namespace paths
