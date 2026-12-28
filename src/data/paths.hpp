#pragma once
#include "common/paths.hpp"

namespace dataset {
inline std::filesystem::path labelPath(const std::filesystem::path &image, std::string_view directory,
                                       std::string_view extension) {
    auto file = std::filesystem::absolute(image);
    // Match only the innermost "images" directory, never a substring of a file or directory name.
    for (auto dir = file.parent_path(); dir != dir.root_path(); dir = dir.parent_path()) {
        if (dir.filename() == "images") {
            file = dir.parent_path() / paths::fromUtf8(directory) / file.lexically_relative(dir);
            break;
        }
    }
    return file.replace_extension(paths::fromUtf8(extension));
}
} // namespace dataset
