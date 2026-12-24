#pragma once

#include <string>
#include <sys/types.h>
#include <vector>

namespace bh {

struct WifiNet {
    std::string ssid;
    int signal = 0;
    std::string security = "Open";
    bool secured = false;
    bool inUse = false;
    bool saved = false;
    std::string band;
    std::string subtitle;
};

class WifiManager {
public:
    WifiManager() = default;
    ~WifiManager();

    bool radioOn = true;
    bool scanning = false;
    bool busy = false;
    std::string statusMsg;
    bool statusError = false;
    std::vector<WifiNet> networks;

    bool startScan(bool rescan);
    bool connect(const WifiNet& net, const std::string& password);
    bool disconnect(const std::string& ssid);
    bool forget(const std::string& ssid);
    bool toggleRadio();

    void fillPollFds(std::vector<int>& fds) const;
    // Returns true if UI/state changed
    bool tick(double now);

    // Clear error state when user closes prompt
    void clearError() { statusError = false; lastFailedConnectSsid_.clear(); }
    void clearStatus() { statusMsg.clear(); statusError = false; lastFailedConnectSsid_.clear(); }

    bool isConnecting() const { return busy && actKind_ == ActionKind::Connect; }
    bool isDisconnecting() const { return busy && (actKind_ == ActionKind::Disconnect || actKind_ == ActionKind::Forget); }
    const std::string& activeTarget() const { return actTarget_; }
    bool consumeConnectFailure(std::string& ssidOut);

private:
    enum class ActionKind { None, Connect, Disconnect, Forget, Radio };

    pid_t scanPid_ = -1;
    int scanFd_ = -1;
    std::string scanBuf_;

    pid_t actPid_ = -1;
    int actFd_ = -1;
    std::string actErrBuf_;
    ActionKind actKind_ = ActionKind::None;
    std::string actTarget_;
    std::string lastFailedConnectSsid_;
    std::vector<pid_t> zombiePids_;

    double pendingRefreshAt_ = 0.0;
    double statusClearAt_ = 0.0;
    double nextAutoScanAt_ = 0.0;
    double actionSettleUntil_ = 0.0;
    bool hasExpectedInUse_ = false;
    std::string expectedInUseSsid_;

    void parseScanOutput(const std::string& raw);
    void drainFd(int& fd, std::string& out);
    void reapZombies(bool block);
    void cleanupScan();
    void cleanupAction();
};

} // namespace bh
