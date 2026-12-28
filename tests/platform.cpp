#include "data/paths.hpp"
#include "platform/Platform.hpp"

#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

int main(int argc, char **argv) {
    try {
        const auto args = platform::arguments(argc, argv);
        check(args.size() == 2 && args[1] == "argument with spaces", "command line splitting");
        check(platform::processId() != 0, "process ID");
        const auto exe = platform::executablePath();
        check(exe.is_absolute() && fs::is_regular_file(exe), "executable path");
        check(platform::projectRoot() == exe.parent_path().parent_path(), "project layout");

        const auto root = fs::current_path().root_path() / u8"\u6570\u636e \u96c6";
        const fs::path name = u8"\u6837\u672c 1.jpg";
        const auto image = root / "images" / "train" / name;
        check(paths::fromUtf8(paths::utf8(image)) == image, "UTF-8 path round trip");
        check(dataset::labelPath(image, "labels", ".txt") == root / "labels" / "train" / u8"\u6837\u672c 1.txt",
              "label directory or extension");
        check(dataset::labelPath(root / "images" / "x" / "images" / "a.jpg", "masks", ".png") ==
                  root / "images" / "x" / "masks" / "a.png",
              "innermost images directory");
        check(dataset::labelPath(root / "my_images/a.jpg", "labels", ".txt") == root / "my_images/a.txt",
              "partial directory name must be preserved");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
