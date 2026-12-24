#include "wifi_nmcli.hpp"
#include "util.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <set>
#include <signal.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>

namespace bh {

namespace {

std::vector<std::string> splitTerse(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool escaped = false;
    for (char ch : line) {
        if (escaped) {
            cur.push_back(ch);
            escaped = false;
        } else if (ch == '\\') {
            escaped = true;
        } else if (ch == ':') {
            fields.push_back(std::move(cur));
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

std::string parseBand(const std::string& freqStr) {
    std::istringstream iss(freqStr);
    double mhz = 0.0;
    if (!(iss >> mhz)) return "";
    if (mhz >= 5925.0) return "6 GHz";
    if (mhz >= 4900.0) return "5 GHz";
    if (mhz >= 2400.0) return "2.4 GHz";
    return "";
}

std::string formatSubtitle(const WifiNet& n) {
    if (n.inUse) {
        if (!n.band.empty()) return "Connected · " + n.band;
        return "Connected · " + std::to_string(n.signal) + "%";
    }
    if (!n.band.empty()) return std::to_string(n.signal) + "% · " + n.band;
    return std::to_string(n.signal) + "%";
}

void setNonBlock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    fcntl(fd, F_SETFD, FD_CLOEXEC);
}

} // namespace

WifiManager::~WifiManager() {
    cleanupScan();
    cleanupAction();
    reapZombies(true);
}

void WifiManager::reapZombies(bool block) {
    for (auto it = zombiePids_.begin(); it != zombiePids_.end();) {
        pid_t r = waitpid(*it, nullptr, block ? 0 : WNOHANG);
        if (r == *it || (r < 0 && errno == ECHILD)) {
            it = zombiePids_.erase(it);
        } else {
            ++it;
        }
    }
}

void WifiManager::cleanupScan() {
    if (scanFd_ >= 0) { close(scanFd_); scanFd_ = -1; }
    if (scanPid_ > 0) {
        kill(scanPid_, SIGTERM);
        if (waitpid(scanPid_, nullptr, WNOHANG) == 0) {
            zombiePids_.push_back(scanPid_);
        }
        scanPid_ = -1;
    }
    scanning = false;
    scanBuf_.clear();
}

void WifiManager::cleanupAction() {
    if (actFd_ >= 0) { close(actFd_); actFd_ = -1; }
    if (actPid_ > 0) {
        kill(actPid_, SIGTERM);
        if (waitpid(actPid_, nullptr, WNOHANG) == 0) {
            zombiePids_.push_back(actPid_);
        }
        actPid_ = -1;
    }
    busy = false;
    actErrBuf_.clear();
    actKind_ = ActionKind::None;
    actTarget_.clear();
}

void WifiManager::drainFd(int& fd, std::string& out) {
    if (fd < 0) return;
    char buf[4096];
    while (true) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            // Close immediately at EOF so poll() never spins on POLLHUP before waitpid reaps
            close(fd);
            fd = -1;
            break;
        } else {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            close(fd);
            fd = -1;
            break;
        }
    }
}

bool WifiManager::consumeConnectFailure(std::string& ssidOut) {
    if (lastFailedConnectSsid_.empty()) return false;
    ssidOut = std::move(lastFailedConnectSsid_);
    lastFailedConnectSsid_.clear();
    return true;
}

void WifiManager::fillPollFds(std::vector<int>& fds) const {
    if (scanFd_ >= 0) fds.push_back(scanFd_);
    if (actFd_ >= 0) fds.push_back(actFd_);
}

bool WifiManager::startScan(bool rescan) {
    if (scanning) return false;
    scanning = true;
    scanBuf_.clear();
    if (rescan) {
        statusMsg = "Memindai sinyal sekitar...";
        statusError = false;
    }

    int pfd[2];
    if (pipe(pfd) != 0) {
        scanning = false;
        return false;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        scanning = false;
        return false;
    }
    if (pid == 0) {
        dup2(pfd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        close(pfd[0]);
        close(pfd[1]);
        const char* cmd = rescan
            ? "echo __RADIO__; nmcli radio wifi 2>/dev/null; "
              "echo __SAVED__; nmcli -t -f NAME,TYPE connection show 2>/dev/null; "
              "echo __LIST__; nmcli -t -f IN-USE,SSID,SIGNAL,SECURITY,FREQ dev wifi list --rescan yes 2>/dev/null "
              "|| nmcli -t -f IN-USE,SSID,SIGNAL,SECURITY,FREQ dev wifi list 2>/dev/null"
            : "echo __RADIO__; nmcli radio wifi 2>/dev/null; "
              "echo __SAVED__; nmcli -t -f NAME,TYPE connection show 2>/dev/null; "
              "echo __LIST__; nmcli -t -f IN-USE,SSID,SIGNAL,SECURITY,FREQ dev wifi list 2>/dev/null";
        execl("/bin/sh", "sh", "-c", cmd, static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pfd[1]);
    setNonBlock(pfd[0]);
    scanPid_ = pid;
    scanFd_ = pfd[0];
    nextAutoScanAt_ = nowSec() + 9.0;
    return true;
}

bool WifiManager::connect(const WifiNet& net, const std::string& password) {
    if (busy || net.ssid.empty()) return false;
    cleanupScan();
    hasExpectedInUse_ = false;
    nextAutoScanAt_ = nowSec() + 9.0;
    busy = true;
    statusError = false;
    lastFailedConnectSsid_.clear();
    statusMsg = "Menghubungkan ke " + net.ssid + "...";
    actKind_ = ActionKind::Connect;
    actTarget_ = net.ssid;
    actErrBuf_.clear();

    std::vector<std::string> args;
    if (net.saved && password.empty()) {
        args = {"nmcli", "connection", "up", net.ssid};
    } else if (net.secured) {
        args = {"nmcli", "dev", "wifi", "connect", net.ssid, "password", password};
    } else {
        args = {"nmcli", "dev", "wifi", "connect", net.ssid};
    }

    int pfd[2];
    if (pipe(pfd) != 0) { busy = false; return false; }
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); busy = false; return false; }
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDOUT_FILENO); close(devnull); }
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        execvp("nmcli", argv.data());
        _exit(127);
    }
    close(pfd[1]);
    setNonBlock(pfd[0]);
    actPid_ = pid;
    actFd_ = pfd[0];
    return true;
}

bool WifiManager::disconnect(const std::string& ssid) {
    if (busy || ssid.empty()) return false;
    cleanupScan();
    hasExpectedInUse_ = false;
    nextAutoScanAt_ = nowSec() + 9.0;
    busy = true;
    statusError = false;
    lastFailedConnectSsid_.clear();
    statusMsg = "Memutuskan " + ssid + "...";
    actKind_ = ActionKind::Disconnect;
    actTarget_ = ssid;
    actErrBuf_.clear();

    int pfd[2];
    if (pipe(pfd) != 0) { busy = false; return false; }
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); busy = false; return false; }
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDOUT_FILENO); close(devnull); }
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        execlp("nmcli", "nmcli", "connection", "down", ssid.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pfd[1]);
    setNonBlock(pfd[0]);
    actPid_ = pid;
    actFd_ = pfd[0];
    return true;
}

bool WifiManager::forget(const std::string& ssid) {
    if (busy || ssid.empty()) return false;
    cleanupScan();
    hasExpectedInUse_ = false;
    nextAutoScanAt_ = nowSec() + 9.0;
    busy = true;
    statusError = false;
    lastFailedConnectSsid_.clear();
    statusMsg = "Melupakan profil " + ssid + "...";
    actKind_ = ActionKind::Forget;
    actTarget_ = ssid;
    actErrBuf_.clear();

    int pfd[2];
    if (pipe(pfd) != 0) { busy = false; return false; }
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); busy = false; return false; }
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDOUT_FILENO); close(devnull); }
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        execlp("nmcli", "nmcli", "connection", "delete", "id", ssid.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pfd[1]);
    setNonBlock(pfd[0]);
    actPid_ = pid;
    actFd_ = pfd[0];
    return true;
}

bool WifiManager::toggleRadio() {
    if (busy) return false;
    cleanupScan();
    hasExpectedInUse_ = false;
    nextAutoScanAt_ = nowSec() + 9.0;
    const char* target = radioOn ? "off" : "on";
    busy = true;
    statusError = false;
    statusMsg = radioOn ? "Mematikan WiFi..." : "Menyalakan WiFi...";
    actKind_ = ActionKind::Radio;
    actTarget_ = target;
    actErrBuf_.clear();

    int pfd[2];
    if (pipe(pfd) != 0) { busy = false; return false; }
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); busy = false; return false; }
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDOUT_FILENO); close(devnull); }
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        execlp("nmcli", "nmcli", "radio", "wifi", target, static_cast<char*>(nullptr));
        _exit(127);
    }
    close(pfd[1]);
    setNonBlock(pfd[0]);
    actPid_ = pid;
    actFd_ = pfd[0];
    return true;
}

void WifiManager::parseScanOutput(const std::string& raw) {
    std::istringstream iss(raw);
    std::string line;
    int section = 0;
    bool newRadio = false;
    std::set<std::string> saved;
    std::unordered_map<std::string, WifiNet> bySsid;

    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "__RADIO__") { section = 1; continue; }
        if (line == "__SAVED__") { section = 2; continue; }
        if (line == "__LIST__")  { section = 3; continue; }

        if (section == 1) {
            if (toLower(trim(line)) == "enabled") newRadio = true;
        } else if (section == 2) {
            if (line.empty()) continue;
            auto parts = splitTerse(line);
            if (parts.size() >= 2 && trim(parts[1]) == "802-11-wireless") {
                std::string name = trim(parts[0]);
                if (!name.empty()) saved.insert(name);
            }
        } else if (section == 3) {
            if (line.empty()) continue;
            auto parts = splitTerse(line);
            if (parts.size() < 4) continue;
            bool inUse = trim(parts[0]) == "*";
            std::string ssid = trim(parts[1]);
            if (ssid.empty()) continue;
            int sig = 0;
            try { sig = std::stoi(trim(parts[2])); } catch (...) { sig = 0; }
            sig = clampVal(sig, 0, 100);
            std::string sec = trim(parts[3]);
            bool secured = !sec.empty() && sec != "--";
            std::string band = (parts.size() >= 5) ? parseBand(parts[4]) : "";

            auto it = bySsid.find(ssid);
            if (it == bySsid.end()) {
                WifiNet n;
                n.ssid = ssid;
                n.signal = sig;
                n.security = secured ? sec : "Open";
                n.secured = secured;
                n.inUse = inUse;
                n.saved = saved.count(ssid) > 0;
                n.band = band;
                bySsid.emplace(ssid, std::move(n));
            } else {
                WifiNet& prev = it->second;
                if (inUse && !prev.inUse) {
                    prev.inUse = true;
                    if (!band.empty()) prev.band = band;
                }
                if (sig > prev.signal) {
                    prev.signal = sig;
                    if (!band.empty() && !prev.inUse) prev.band = band;
                }
                if (secured && !prev.secured) {
                    prev.secured = true;
                    prev.security = sec;
                }
                if (prev.band.empty() && !band.empty()) prev.band = band;
            }
        }
    }

    radioOn = newRadio;
    networks.clear();
    if (radioOn) {
        if (hasExpectedInUse_) {
            double now = nowSec();
            std::string scannedActive;
            for (const auto& kv : bySsid) {
                if (kv.second.inUse) {
                    scannedActive = kv.second.ssid;
                    break;
                }
            }
            if (scannedActive == expectedInUseSsid_ || now >= actionSettleUntil_) {
                hasExpectedInUse_ = false;
            } else {
                for (auto& kv : bySsid) {
                    kv.second.inUse = (!expectedInUseSsid_.empty() && kv.second.ssid == expectedInUseSsid_);
                    if (kv.second.inUse) kv.second.saved = true;
                }
            }
        }
        networks.reserve(bySsid.size());
        for (auto& kv : bySsid) {
            kv.second.subtitle = formatSubtitle(kv.second);
            networks.push_back(std::move(kv.second));
        }
        std::sort(networks.begin(), networks.end(), [](const WifiNet& a, const WifiNet& b) {
            if (a.inUse != b.inUse) return a.inUse > b.inUse;
            if (a.saved != b.saved) return a.saved > b.saved;
            return a.signal > b.signal;
        });
        if (networks.size() > 10) networks.resize(10);
    }

    if (statusMsg == "Memindai sinyal sekitar...") {
        statusMsg.clear();
    }
}

bool WifiManager::tick(double now) {
    bool changed = false;
    if (!zombiePids_.empty()) reapZombies(false);

    if (scanFd_ >= 0) {
        drainFd(scanFd_, scanBuf_);
    }
    if (scanPid_ > 0) {
        int st = 0;
        pid_t r = waitpid(scanPid_, &st, WNOHANG);
        if (r == scanPid_) {
            drainFd(scanFd_, scanBuf_);
            if (scanFd_ >= 0) { close(scanFd_); scanFd_ = -1; }
            scanPid_ = -1;
            scanning = false;
            if (WIFEXITED(st) && WEXITSTATUS(st) == 0 && !scanBuf_.empty()) {
                parseScanOutput(scanBuf_);
                changed = true;
            }
            scanBuf_.clear();
        }
    }

    if (actFd_ >= 0) {
        drainFd(actFd_, actErrBuf_);
    }
    if (actPid_ > 0) {
        int st = 0;
        pid_t r = waitpid(actPid_, &st, WNOHANG);
        if (r == actPid_) {
            drainFd(actFd_, actErrBuf_);
            if (actFd_ >= 0) { close(actFd_); actFd_ = -1; }
            actPid_ = -1;
            busy = false;
            bool ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
            std::string errLine = trim(actErrBuf_);
            auto nl = errLine.find('\n');
            if (nl != std::string::npos) errLine = trim(errLine.substr(0, nl));

            if (ok) {
                statusError = false;
                lastFailedConnectSsid_.clear();
                if (actKind_ == ActionKind::Connect) {
                    statusMsg = "Terhubung ke " + actTarget_;
                    hasExpectedInUse_ = true;
                    expectedInUseSsid_ = actTarget_;
                    actionSettleUntil_ = now + 2.5;
                    for (auto& n : networks) {
                        n.inUse = (n.ssid == actTarget_);
                        if (n.inUse) n.saved = true;
                        n.subtitle = formatSubtitle(n);
                    }
                } else if (actKind_ == ActionKind::Disconnect) {
                    statusMsg = "Terputus dari " + actTarget_;
                    hasExpectedInUse_ = true;
                    expectedInUseSsid_.clear();
                    actionSettleUntil_ = now + 2.5;
                    for (auto& n : networks) {
                        if (n.inUse || n.ssid == actTarget_) {
                            n.inUse = false;
                            n.subtitle = formatSubtitle(n);
                        }
                    }
                } else if (actKind_ == ActionKind::Forget) {
                    statusMsg = "Profil " + actTarget_ + " dihapus";
                    hasExpectedInUse_ = true;
                    expectedInUseSsid_.clear();
                    actionSettleUntil_ = now + 2.5;
                    for (auto& n : networks) {
                        if (n.ssid == actTarget_) {
                            n.saved = false;
                            n.inUse = false;
                            n.subtitle = formatSubtitle(n);
                        }
                    }
                } else if (actKind_ == ActionKind::Radio) {
                    statusMsg = (actTarget_ == "on") ? "WiFi aktif" : "WiFi dimatikan";
                    if (actTarget_ == "off") {
                        radioOn = false;
                        networks.clear();
                    }
                }
                std::sort(networks.begin(), networks.end(), [](const WifiNet& a, const WifiNet& b) {
                    if (a.inUse != b.inUse) return a.inUse > b.inUse;
                    if (a.saved != b.saved) return a.saved > b.saved;
                    return a.signal > b.signal;
                });
                pendingRefreshAt_ = now + 1.4;
                nextAutoScanAt_ = now + 9.0;
                statusClearAt_ = now + 2.8;
            } else {
                statusError = true;
                if (actKind_ == ActionKind::Connect) {
                    lastFailedConnectSsid_ = actTarget_;
                    statusMsg = !errLine.empty() ? errLine : "Gagal terhubung (cek password)";
                } else {
                    statusMsg = !errLine.empty() ? errLine : "Aksi gagal";
                }
            }
            actKind_ = ActionKind::None;
            actTarget_.clear();
            actErrBuf_.clear();
            changed = true;
        }
    }

    if (pendingRefreshAt_ > 0.0 && now >= pendingRefreshAt_) {
        pendingRefreshAt_ = 0.0;
        startScan(false);
    }

    if (statusClearAt_ > 0.0 && now >= statusClearAt_) {
        statusClearAt_ = 0.0;
        if (!statusError && !statusMsg.empty()) {
            statusMsg.clear();
            changed = true;
        }
    }

    if (nextAutoScanAt_ > 0.0 && now >= nextAutoScanAt_ && !scanning && !busy) {
        startScan(false);
    }

    return changed;
}

} // namespace bh
