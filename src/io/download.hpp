#pragma once

#include <filesystem>
#include <string>

namespace io {
void downloadHttps(const std::string &url, const std::filesystem::path &destination);
} // namespace io
