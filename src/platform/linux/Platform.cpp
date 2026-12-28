#include "platform/Platform.hpp"

#include <unistd.h>

namespace platform {
std::filesystem::path executablePath() {
    return std::filesystem::canonical("/proc/self/exe");
}

std::uint32_t processId() {
    return static_cast<std::uint32_t>(::getpid());
}

std::vector<std::string> arguments(int argc, char **argv) {
    return std::vector<std::string>(argv, argv + argc);
}
} // namespace platform
