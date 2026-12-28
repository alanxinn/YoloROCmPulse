#include "io/download.hpp"
#include "common/paths.hpp"

#include <chrono>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <curl/curl.h>

namespace {
void check(CURLcode result) {
    if (result != CURLE_OK)
        throw std::runtime_error(std::string("libcurl: ") + curl_easy_strerror(result));
}

struct CurlRuntime {
    CurlRuntime() { check(curl_global_init(CURL_GLOBAL_DEFAULT)); }
    ~CurlRuntime() { curl_global_cleanup(); }
};

size_t writeChunk(char *data, size_t size, size_t count, void *context) noexcept {
    try {
        auto &stream = *static_cast<std::ofstream *>(context);
        const auto bytes = size * count;
        stream.write(data, static_cast<std::streamsize>(bytes));
        return stream ? bytes : 0;
    } catch (...) {
        return 0;
    }
}

bool transient(CURLcode result, long status) {
    return result == CURLE_OPERATION_TIMEDOUT || result == CURLE_PARTIAL_FILE ||
           result == CURLE_RECV_ERROR || status == 408 || status == 429 || status == 500 ||
           status == 502 || status == 503 || status == 504;
}
} // namespace

void io::downloadHttps(const std::string &url, const std::filesystem::path &destination) {
    static const CurlRuntime runtime;
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl_easy_init(), curl_easy_cleanup);
    auto *curl = handle.get();
    if (!curl)
        throw std::runtime_error("cannot initialize libcurl");

    check(curl_easy_setopt(curl, CURLOPT_URL, url.c_str()));
    check(curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L));
    check(curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L));
#if LIBCURL_VERSION_NUM >= 0x075500
    check(curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "https"));
    check(curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "https"));
#else
    check(curl_easy_setopt(curl, CURLOPT_PROTOCOLS, static_cast<long>(CURLPROTO_HTTPS)));
    check(curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS, static_cast<long>(CURLPROTO_HTTPS)));
#endif
    check(curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L));
    check(curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 12L));
    check(curl_easy_setopt(curl, CURLOPT_TIMEOUT, 300L));
    check(curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, writeChunk));

    for (int attempt = 0; ; ++attempt) {
        std::ofstream out(destination, std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("cannot create " + paths::utf8(destination));
        check(curl_easy_setopt(curl, CURLOPT_WRITEDATA, &out));
        const auto result = curl_easy_perform(curl);
        out.close();
        if (!out)
            throw std::runtime_error("cannot write " + paths::utf8(destination));
        if (result == CURLE_OK)
            return;

        long status = 0;
        check(curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status));
        if (attempt >= 2 || !transient(result, status))
            throw std::runtime_error("download failed (HTTP " + std::to_string(status) + "): " +
                                     curl_easy_strerror(result));
        std::this_thread::sleep_for(std::chrono::seconds(1 << attempt));
    }
}
