#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace platform {
std::filesystem::path executablePath();
std::uint32_t processId();
std::vector<std::string> arguments(int argc, char **argv);

// Executables in bin/ and the preset build directories live one level below the project root.
inline std::filesystem::path projectRoot() {
    return executablePath().parent_path().parent_path();
}
} // namespace platform
