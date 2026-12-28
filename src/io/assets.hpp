#pragma once
#include "io/download.hpp"
#include "io/pt.hpp"
#include "model/registry.hpp"
#include "platform/Platform.hpp"

namespace checkpoint {
// Only standard model names, already validated by Architecture, can trigger a download.
inline fs::path official(const fs::path &root, const Architecture &arch) {
    const auto name = arch.id + ".pt";
    fs::create_directories(root / "weights");
    auto file = root / "weights" / name;
    if (fs::exists(file))
        return file;
    auto tmp = file;
    tmp += ".part." + to_string(platform::processId());
    const Str url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/" + name;
    cout << "Downloading " << name << " from Ultralytics assets" << endl;
    try {
        io::downloadHttps(url, tmp);
        // Release libzip's handle before renaming the temporary file on Windows.
        {
            Archive check(tmp);
        }
        fs::rename(tmp, file);
    } catch (...) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        throw;
    }
    return file;
}
} // namespace checkpoint
