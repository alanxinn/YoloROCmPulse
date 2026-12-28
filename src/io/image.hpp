#pragma once

#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>
#include <opencv2/imgcodecs.hpp>

namespace io {
// Use native filesystem paths even when the image codec only accepts narrow filenames.
inline cv::Mat readImage(const std::filesystem::path &path, int flags = cv::IMREAD_COLOR) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    if (size <= 0 || size > std::numeric_limits<int>::max())
        return {};
    std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
    if (!file.seekg(0).read(reinterpret_cast<char *>(bytes.data()), size))
        return {};
    return cv::imdecode(bytes, flags);
}
} // namespace io
