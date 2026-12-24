#pragma once

#include "util.hpp"
#include <string>
#include <unordered_map>

namespace bh {

class WallustPalette {
public:
    WallustPalette();
    ~WallustPalette();

    int inotifyFd() const { return inotifyFd_; }
    bool hasWatch() const { return watchWd_ >= 0; }
    bool ensureWatch();
    bool handleInotifyEvent();
    bool reload();

    ColorRGBA color(const std::string& name, const std::string& fallback, float alpha = 1.0f) const;
    static ColorRGBA parseHex(std::string_view hex, float alpha = 1.0f);

private:
    std::string dirPath_;
    std::string fileName_;
    std::string fullPath_;
    int inotifyFd_ = -1;
    int watchWd_ = -1;
    std::unordered_map<std::string, std::string> map_;
};

} // namespace bh
