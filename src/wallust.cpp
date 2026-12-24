#include "wallust.hpp"

#include <cctype>
#include <fstream>
#include <sstream>
#include <sys/inotify.h>
#include <unistd.h>

namespace bh {

WallustPalette::WallustPalette() {
    dirPath_ = configDir() + "/waybar/wallust";
    fileName_ = "colors-waybar.css";
    fullPath_ = dirPath_ + "/" + fileName_;

    map_ = {
        {"background", "#0B0B0C"},
        {"foreground", "#DBDCDE"},
        {"primary",    "#959798"},
        {"secondary",  "#8C8D8F"},
        {"color0",     "#0B0B0C"},
        {"color4",     "#929495"},
        {"color6",     "#9B9D9E"},
        {"color8",     "#3C3D3E"},
        {"color10",    "#464849"},
        {"color14",    "#A4A6A8"},
    };

    reload();

    inotifyFd_ = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    ensureWatch();
}

bool WallustPalette::ensureWatch() {
    if (inotifyFd_ < 0) return false;
    if (watchWd_ >= 0) return true;
    watchWd_ = inotify_add_watch(
        inotifyFd_,
        dirPath_.c_str(),
        IN_CLOSE_WRITE | IN_MOVED_TO | IN_MODIFY | IN_CREATE
    );
    return watchWd_ >= 0;
}

WallustPalette::~WallustPalette() {
    if (inotifyFd_ >= 0) {
        if (watchWd_ >= 0) inotify_rm_watch(inotifyFd_, watchWd_);
        close(inotifyFd_);
    }
}

bool WallustPalette::handleInotifyEvent() {
    if (inotifyFd_ < 0) return false;
    alignas(struct inotify_event) char buf[4096];
    bool changed = false;
    while (true) {
        ssize_t n = read(inotifyFd_, buf, sizeof(buf));
        if (n <= 0) break;
        for (ssize_t i = 0; i < n;) {
            auto* ev = reinterpret_cast<struct inotify_event*>(buf + i);
            if (ev->len > 0 && fileName_ == ev->name) {
                changed = true;
            }
            i += sizeof(struct inotify_event) + ev->len;
        }
    }
    if (changed) {
        return reload();
    }
    return false;
}

bool WallustPalette::reload() {
    std::ifstream f(fullPath_);
    if (!f.is_open()) return false;
    std::string line;
    bool updated = false;
    while (std::getline(f, line)) {
        size_t pos = line.find("@define-color");
        if (pos == std::string::npos) continue;
        std::istringstream iss(line.substr(pos + 13));
        std::string name, val;
        if (!(iss >> name >> val)) continue;
        if (!val.empty() && val.back() == ';') val.pop_back();
        val = trim(val);
        if (val.size() >= 4 && val[0] == '#') {
            auto it = map_.find(name);
            if (it == map_.end() || it->second != val) {
                map_[name] = val;
                updated = true;
            }
        }
    }
    return updated;
}

ColorRGBA WallustPalette::parseHex(std::string_view hex, float alpha) {
    std::string h = trim(hex);
    if (!h.empty() && h[0] == '#') h.erase(0, 1);
    if (h.size() == 3) {
        std::string ex;
        ex.push_back(h[0]); ex.push_back(h[0]);
        ex.push_back(h[1]); ex.push_back(h[1]);
        ex.push_back(h[2]); ex.push_back(h[2]);
        h = std::move(ex);
    }
    if (h.size() != 6) return {0.8588f, 0.8627f, 0.8706f, alpha};
    auto hexByte = [](std::string_view b) -> float {
        int v = 0;
        for (char c : b) {
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= (10 + c - 'A');
        }
        return static_cast<float>(v) / 255.0f;
    };
    return {
        hexByte(std::string_view(h).substr(0, 2)),
        hexByte(std::string_view(h).substr(2, 2)),
        hexByte(std::string_view(h).substr(4, 2)),
        alpha
    };
}

ColorRGBA WallustPalette::color(const std::string& name, const std::string& fallback, float alpha) const {
    auto it = map_.find(name);
    if (it != map_.end() && !it->second.empty()) {
        return parseHex(it->second, alpha);
    }
    return parseHex(fallback, alpha);
}

} // namespace bh
