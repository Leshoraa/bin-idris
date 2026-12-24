#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace bh {

struct HyprMonitor {
    int id = 0;
    std::string name;
    int x = 0;
    int y = 0;
    int width = 1920;
    int height = 1200;
    double scale = 1.2;
    int activeWsId = 1;
    int specialWsId = 0;
};

struct HyprWindow {
    std::string addr;
    std::string bareAddr;
    std::string cls;
    std::string title;
    int wsId = -1;
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    bool floating = false;
    bool hidden = false;
    int fullscreen = 0;
    int focusHistoryId = 99;
};

struct LiveWinRect {
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
};

class HyprIpc {
public:
    HyprIpc() = default;
    ~HyprIpc();

    bool queryDesktop(HyprMonitor& monOut, std::vector<HyprWindow>& winsOut);

    // Non-blocking bridge to /tmp/infinite_desktop_bh.sock
    bool connectBridge();
    int bridgeFd() const { return bridgeFd_; }
    bool isBridgeConnected() const { return bridgeFd_ >= 0; }
    void sendPan(int dx, int dy);
    void sendNav(const char* dir);
    void sendRequestState();

    // Returns true if state changed
    bool readBridge();

    std::unordered_map<std::string, LiveWinRect> liveWinPos;
    std::function<void(int dx, int dy, bool panning)> onStateUpdate;
    std::function<void(int dx, int dy)> onSurfPing;
    std::function<void()> onSurfEnd;
    std::function<void(double dtilt, double dzoom)> onCamUpdate;
    std::function<void(int dx, int dy)> onWifiPan;
    std::function<void(double dtilt, double dzoom)> onWifiCam;

private:
    int bridgeFd_ = -1;
    std::string bridgeBuf_;

    static std::string findSocketPath();
    static std::string querySocket(const std::string& sockPath, const std::string& cmd);
    void sendJson(const std::string& line);
    void processBridgeLine(const std::string& line);
};

} // namespace bh
