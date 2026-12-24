#include "hypr_ipc.hpp"
#include "util.hpp"

#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace bh {

namespace {
constexpr const char* BH_SOCK_PATH = "/tmp/infinite_desktop_bh.sock";
}

HyprIpc::~HyprIpc() {
    if (bridgeFd_ >= 0) {
        close(bridgeFd_);
        bridgeFd_ = -1;
    }
}

std::string HyprIpc::findSocketPath() {
    const char* sig = std::getenv("HYPRLAND_INSTANCE_SIGNATURE");
    if (!sig || !sig[0]) return "";
    const char* xdg = std::getenv("XDG_RUNTIME_DIR");
    if (xdg && xdg[0]) {
        std::string p = std::string(xdg) + "/hypr/" + sig + "/.socket.sock";
        if (access(p.c_str(), F_OK) == 0) return p;
    }
    std::string p2 = std::string("/tmp/hypr/") + sig + "/.socket.sock";
    if (access(p2.c_str(), F_OK) == 0) return p2;
    return "";
}

std::string HyprIpc::querySocket(const std::string& sockPath, const std::string& cmd) {
    if (sockPath.empty()) return "";
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return "";
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    if (sockPath.size() >= sizeof(addr.sun_path)) { close(fd); return ""; }
    std::copy(sockPath.begin(), sockPath.end(), addr.sun_path);
    if (connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return "";
    }
    size_t sent = 0;
    while (sent < cmd.size()) {
        ssize_t wr = write(fd, cmd.data() + sent, cmd.size() - sent);
        if (wr > 0) sent += static_cast<size_t>(wr);
        else if (wr < 0 && errno == EINTR) continue;
        else break;
    }
    std::string out;
    char buf[8192];
    while (true) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n > 0) out.append(buf, static_cast<size_t>(n));
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    close(fd);
    return out;
}

bool HyprIpc::queryDesktop(HyprMonitor& monOut, std::vector<HyprWindow>& winsOut) {
    std::string sp = findSocketPath();
    if (sp.empty()) return false;

    std::string monJson = querySocket(sp, "j/monitors");
    auto mons = mini_json::splitTopObjects(monJson);
    bool gotMon = false;
    for (const auto& m : mons) {
        bool focused = false;
        mini_json::getBool(m, "focused", focused);
        if (!gotMon || focused) {
            mini_json::getInt(m, "id", monOut.id);
            mini_json::getString(m, "name", monOut.name);
            mini_json::getInt(m, "x", monOut.x);
            mini_json::getInt(m, "y", monOut.y);
            mini_json::getInt(m, "width", monOut.width);
            mini_json::getInt(m, "height", monOut.height);
            mini_json::getDouble(m, "scale", monOut.scale);
            std::string aws;
            if (mini_json::getObject(m, "activeWorkspace", aws)) {
                mini_json::getInt(aws, "id", monOut.activeWsId);
            }
            std::string sws;
            monOut.specialWsId = 0;
            if (mini_json::getObject(m, "specialWorkspace", sws)) {
                mini_json::getInt(sws, "id", monOut.specialWsId);
            }
            gotMon = true;
            if (focused) break;
        }
    }

    winsOut.clear();
    std::string clientsJson = querySocket(sp, "j/clients");
    auto clients = mini_json::splitTopObjects(clientsJson);
    for (const auto& c : clients) {
        HyprWindow w;
        mini_json::getString(c, "address", w.addr);
        w.bareAddr = normalizeHexAddr(w.addr);
        mini_json::getString(c, "class", w.cls);
        mini_json::getString(c, "title", w.title);
        std::string wsObj;
        if (mini_json::getObject(c, "workspace", wsObj)) {
            mini_json::getInt(wsObj, "id", w.wsId);
        }
        mini_json::getIntPair(c, "at", w.x, w.y);
        mini_json::getIntPair(c, "size", w.w, w.h);
        mini_json::getBool(c, "floating", w.floating);
        mini_json::getBool(c, "hidden", w.hidden);
        mini_json::getInt(c, "fullscreen", w.fullscreen);
        mini_json::getInt(c, "focusHistoryID", w.focusHistoryId);
        winsOut.push_back(std::move(w));
    }

    return gotMon;
}

bool HyprIpc::connectBridge() {
    if (bridgeFd_ >= 0) return true;
    std::string p(BH_SOCK_PATH);
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    if (p.size() >= sizeof(addr.sun_path)) return false;
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;
    std::copy(p.begin(), p.end(), addr.sun_path);
    int rc = connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
    if (rc != 0 && errno != EINPROGRESS) {
        close(fd);
        return false;
    }
    bridgeFd_ = fd;
    bridgeBuf_.clear();
    if (rc == 0) {
        sendRequestState();
    }
    return true;
}

void HyprIpc::sendJson(const std::string& line) {
    if (bridgeFd_ < 0 || line.empty()) return;
    size_t sent = 0;
    while (sent < line.size()) {
        ssize_t n = send(bridgeFd_, line.data() + sent, line.size() - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            break;
        } else {
            close(bridgeFd_);
            bridgeFd_ = -1;
            break;
        }
    }
}

void HyprIpc::sendPan(int dx, int dy) {
    sendJson("{\"cmd\":\"pan\",\"dx\":" + std::to_string(dx) + ",\"dy\":" + std::to_string(dy) + "}\n");
}

void HyprIpc::sendNav(const char* dir) {
    sendJson(std::string("{\"cmd\":\"nav\",\"dir\":\"") + dir + "\"}\n");
}

void HyprIpc::sendRequestState() {
    sendJson("{\"cmd\":\"request_state\"}\n");
}

bool HyprIpc::readBridge() {
    if (bridgeFd_ < 0) return false;
    bool changed = false;
    char buf[8192];
    while (true) {
        ssize_t n = recv(bridgeFd_, buf, sizeof(buf), 0);
        if (n > 0) {
            bridgeBuf_.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            close(bridgeFd_);
            bridgeFd_ = -1;
            break;
        } else {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            close(bridgeFd_);
            bridgeFd_ = -1;
            break;
        }
    }

    size_t start = 0;
    size_t nl;
    while ((nl = bridgeBuf_.find('\n', start)) != std::string::npos) {
        std::string line = trim(std::string_view(bridgeBuf_).substr(start, nl - start));
        start = nl + 1;
        if (!line.empty()) {
            processBridgeLine(line);
            changed = true;
        }
    }
    if (start > 0) {
        bridgeBuf_.erase(0, start);
    }
    return changed;
}

void HyprIpc::processBridgeLine(const std::string& line) {
    std::string type;
    if (!mini_json::getString(line, "type", type)) return;

    if (type == "state") {
        bool panning = false;
        int dx = 0, dy = 0;
        mini_json::getBool(line, "panning", panning);
        mini_json::getInt(line, "dx", dx);
        mini_json::getInt(line, "dy", dy);
        std::string winsObj;
        if (mini_json::getObject(line, "windows", winsObj)) {
            std::unordered_map<std::string, LiveWinRect> next;
            mini_json::forEachObjectMember(winsObj, [&](const std::string& key, const std::string& val) {
                LiveWinRect r;
                mini_json::getInt(val, "x", r.x);
                mini_json::getInt(val, "y", r.y);
                mini_json::getInt(val, "w", r.w);
                mini_json::getInt(val, "h", r.h);
                next[normalizeHexAddr(key)] = r;
            });
            liveWinPos = std::move(next);
        }
        if (onStateUpdate) onStateUpdate(dx, dy, panning);
    } else if (type == "surf_ping") {
        int dx = 0, dy = 0;
        mini_json::getInt(line, "dx", dx);
        mini_json::getInt(line, "dy", dy);
        if (onSurfPing) onSurfPing(dx, dy);
    } else if (type == "cam") {
        double dtilt = 0.0, dzoom = 0.0;
        mini_json::getDouble(line, "dtilt", dtilt);
        mini_json::getDouble(line, "dzoom", dzoom);
        if (onCamUpdate) onCamUpdate(dtilt, dzoom);
    } else if (type == "surf_end") {
        if (onSurfEnd) onSurfEnd();
    } else if (type == "wifi_pan") {
        int dx = 0, dy = 0;
        mini_json::getInt(line, "dx", dx);
        mini_json::getInt(line, "dy", dy);
        if (onWifiPan) onWifiPan(dx, dy);
    } else if (type == "wifi_cam") {
        double dtilt = 0.0, dzoom = 0.0;
        mini_json::getDouble(line, "dtilt", dtilt);
        mini_json::getDouble(line, "dzoom", dzoom);
        if (onWifiCam) onWifiCam(dtilt, dzoom);
    }
}

} // namespace bh
