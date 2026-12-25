#pragma once

#include "hypr_ipc.hpp"
#include "renderer.hpp"
#include "screencopy.hpp"
#include "ui_cairo.hpp"
#include "util.hpp"
#include "wallust.hpp"
#include "wifi_nmcli.hpp"

#include <string>
#include <vector>
#include <wayland-client.h>
#include <xkbcommon/xkbcommon.h>

struct zwlr_layer_shell_v1;
struct zwlr_layer_surface_v1;
struct wp_viewporter;
struct wp_viewport;
struct wp_fractional_scale_manager_v1;
struct wp_fractional_scale_v1;

namespace bh {

class App {
public:
    explicit App(Mode mode, float renderScale = 0.60f);
    ~App();

    bool init();
    int run();
    void requestSmoothClose();
    void requestImmediateQuit();

    // Wayland callbacks
    void onGlobal(wl_registry* reg, uint32_t name, const char* interface, uint32_t version);
    void onLayerConfigure(uint32_t serial, uint32_t w, uint32_t h);
    void onLayerClosed();
    void onPreferredScale(uint32_t scale120);
    void onFrameDone();
    void onSeatCapabilities(uint32_t caps);
    void onPointerEnter(double x, double y);
    void onPointerLeave();
    void onPointerMotion(double x, double y);
    void onPointerButton(uint32_t button, uint32_t state);
    void onPointerAxis(uint32_t axis, double value);
    void onKeymap(uint32_t format, int fd, uint32_t size);
    void onKey(uint32_t key, uint32_t state);
    void onModifiers(uint32_t modsDepressed, uint32_t modsLatched, uint32_t modsLocked, uint32_t group);

private:
    Mode mode_;
    bool running_ = true;
    bool shown_ = false;
    bool closing_ = false;
    bool animActive_ = false;
    bool configured_ = false;
    bool framePending_ = false;
    bool wifiActiveWritten_ = false;

    double startTime_ = 0.0;
    double animStartTime_ = 0.0;
    float animFromWarp_ = 0.0f;
    float animToWarp_ = 0.0f;
    double animDuration_ = 0.42;
    float warpProgress_ = 0.0f;
    double bhTimeD_ = 0.0;
    float bhTime_ = 0.0f;
    float orbitTime_ = 0.0f;
    double lastTickTime_ = 0.0;

    bool snapReady_ = false;
    bool outputCaptureStarted_ = false;
    bool hasPanned_ = false;
    float surfOffsetX_ = 0.0f;
    float surfOffsetY_ = 0.0f;
    float targetBhX_ = 0.0f;
    float targetBhY_ = 0.0f;
    float bhTilt_ = 0.115f;
    float targetBhTilt_ = 0.115f;
    float bhZoom_ = 1.0f;
    float targetBhZoom_ = 1.0f;
    double bhLogZoom_ = 0.0;
    double targetBhLogZoom_ = 0.0;
    enum class ConnAnim { None, Emerging, Connected, Draining };
    float connX_ = 0.0f;
    float connY_ = 0.0f;
    float connAlpha_ = 0.0f;
    float connStart_ = 0.0f;
    float connEnd_ = 1.05f;
    bool firstWifiScanDone_ = false;
    ConnAnim connAnim_ = ConnAnim::None;
    std::string connSsid_;
    std::string pendingConnSsid_;
    float surfSpeed_ = 0.0f;
    double autoSurfCloseAt_ = 0.0;
    double nextWindowSyncAt_ = 0.0;
    double nextBridgeRetryAt_ = 0.0;
    double nextOrbitUiAt_ = 0.0;
    double lastBlinkToggle_ = 0.0;

    int logicalW_ = 1600;
    int logicalH_ = 1000;
    double scale_ = 1.2;
    float renderScale_ = 0.60f;
    int physW_ = 1920;
    int physH_ = 1200;

    // Wayland core objects
    wl_display* display_ = nullptr;
    wl_registry* registry_ = nullptr;
    wl_compositor* compositor_ = nullptr;
    wl_shm* shm_ = nullptr;
    wl_seat* seat_ = nullptr;
    wl_pointer* pointer_ = nullptr;
    wl_keyboard* keyboard_ = nullptr;
    wl_output* output_ = nullptr;
    wl_surface* surface_ = nullptr;
    wl_callback* frameCb_ = nullptr;
    zwlr_layer_shell_v1* layerShell_ = nullptr;
    zwlr_layer_surface_v1* layerSurface_ = nullptr;
    wp_viewporter* viewporter_ = nullptr;
    wp_viewport* viewport_ = nullptr;
    wp_fractional_scale_manager_v1* fracScaleMgr_ = nullptr;
    wp_fractional_scale_v1* fracScale_ = nullptr;

    xkb_context* xkbCtx_ = nullptr;
    xkb_keymap* xkbKeymap_ = nullptr;
    xkb_state* xkbState_ = nullptr;

    // Pointer drag state
    double ptrX_ = 0, ptrY_ = 0;
    bool ptrDown_ = false;
    bool ptrRightDown_ = false;
    bool didDrag_ = false;
    double pressX_ = 0, pressY_ = 0;
    double lastX_ = 0, lastY_ = 0;
    bool modSuper_ = false;
    bool modAlt_ = false;
    bool modCtrl_ = false;
    bool modShift_ = false;
    double scrollAccumX_ = 0.0;
    double scrollAccumY_ = 0.0;

    // Subsystems
    WallustPalette palette_;
    WifiManager wifi_;
    HyprIpc hypr_;
    ScreencopyManager screencopy_;
    Renderer renderer_;
    UiCairo ui_;

    HyprMonitor mon_;
    std::vector<HyprWindow> hyprWins_;
    std::vector<DrawWinInfo> drawWins_;
    bool hasFullscreenWin_ = false;

    UiState uiState_;
    bool uiDirty_ = true;

    bool isWifiMode() const { return mode_ == Mode::Wifi; }
    bool isAutoSurf() const { return mode_ == Mode::Surf; }

    void updateDimensions();
    void updateInputMask();
    void beginWarpAnim(float target, double duration);
    void nudgeSurf(double dx, double dy);
    void adjustZoomLog(double deltaLog, bool immediate);
    void syncDesktopAndWindows();
    void handleNodeClick(const WifiNet& net);
    void closePrompt();
    void renderAndCommit();
    void scheduleFrame();
    void deleteLastUtf8Char(std::string& s);
};

} // namespace bh
