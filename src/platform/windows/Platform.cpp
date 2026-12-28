#include "platform/Platform.hpp"

#include <windows.h>
#include <shellapi.h>
#include <memory>
#include <system_error>

namespace {
[[noreturn]] void fail(const char *operation) {
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
}

std::string utf8(const wchar_t *arg) {
    const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, nullptr, 0, nullptr, nullptr);
    if (!size)
        fail("WideCharToMultiByte");
    std::string text(size, '\0');
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, text.data(), size, nullptr, nullptr))
        fail("WideCharToMultiByte");
    text.pop_back();
    return text;
}
} // namespace

namespace platform {
std::filesystem::path executablePath() {
    std::wstring buffer(512, L'\0');
    for (;;) {
        const DWORD count = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (!count)
            fail("GetModuleFileNameW");
        if (count < buffer.size()) {
            buffer.resize(count);
            return std::filesystem::path(buffer);
        }
        buffer.resize(buffer.size() * 2);
    }
}

std::uint32_t processId() {
    return GetCurrentProcessId();
}

std::vector<std::string> arguments(int, char **) {
    int count = 0;
    std::unique_ptr<wchar_t *, decltype(&LocalFree)> args(
        CommandLineToArgvW(GetCommandLineW(), &count), LocalFree);
    if (!args)
        fail("CommandLineToArgvW");
    std::vector<std::string> result;
    result.reserve(count);
    for (int i = 0; i < count; ++i)
        result.push_back(utf8(args.get()[i]));
    return result;
}
} // namespace platform
