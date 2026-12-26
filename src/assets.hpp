#pragma once
#include <sys/wait.h>
#include <unistd.h>
#include <spawn.h>
#include "pt.hpp"
namespace checkpoint {
// Only standard model names, already validated by Architecture, can trigger a download.
fs::path official(const fs::path &root, const Architecture &arch) {
    const auto name = arch.id + ".pt";
    fs::create_directories(root / "weights");
    auto file = root / "weights" / name;
    if (fs::exists(file))
        return file;
    Str tmp = file.string() + ".part." + to_string(getpid());
    Str url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/" + name;
    cout << "Downloading " << name << " from Ultralytics assets" << endl;
    vector<Str> options = {
        "curl",   "--fail",        "--silent", "--show-error", "--location", "--proto",
        "=https", "--proto-redir", "=https",   "--retry",      "2",          "--connect-timeout",
        "12",     "--max-time",    "300",      "--output",     tmp,          url};
    vector<char *> args;
    for (auto &s : options)
        args.push_back(s.data());
    args.push_back(nullptr);
    pid_t child;
    require(posix_spawnp(&child, "curl", nullptr, nullptr, args.data(), environ) == 0, "cannot start curl");
    int status = 0;
    pid_t pid;
    do {
        pid = waitpid(child, &status, 0);
    } while (pid == -1 && errno == EINTR);
    try {
        require(pid == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, "failed to download " + name);
        Archive check(tmp);
        fs::rename(tmp, file);
    } catch (...) {
        fs::remove(tmp);
        throw;
    }
    return file;
}
} // namespace checkpoint
