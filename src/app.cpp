#include "app.hpp"

#include "fractional-scale-v1-client-protocol.h"
#include "viewporter-client-protocol.h"
#define namespace ns_
#include "wlr-layer-shell-unstable-v1-client-protocol.h"
#undef namespace

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <linux/input-event-codes.h>
#include <poll.h>
#include <sys/mman.h>
#include <unistd.h>

namespace bh {

namespace {

constexpr const char* kWifiActiveFile = "/tmp/wifi_blackhole_active";

void regGlobal(void* data, wl_registry* reg, uint32_t name, const char* iface, uint32_t ver) {
    static_cast<App*>(data)->onGlobal(reg, name, iface, ver);
}
void regGlobalRemove(void*, wl_registry*, uint32_t) {}
const wl_registry_listener kRegListener = { regGlobal, regGlobalRemove };

void lsConfigure(void* data, zwlr_layer_surface_v1*, uint32_t serial, uint32_t w, uint32_t h) {
    static_cast<App*>(data)->onLayerConfigure(serial, w, h);
}
void lsClosed(void* data, zwlr_layer_surface_v1*) {
    static_cast<App*>(data)->onLayerClosed();
}
const zwlr_layer_surface_v1_listener kLayerListener = { lsConfigure, lsClosed };

void fsPreferred(void* data, wp_fractional_scale_v1*, uint32_t scale120) {
    static_cast<App*>(data)->onPreferredScale(scale120);
}
const wp_fractional_scale_v1_listener kFracListener = { fsPreferred };

void cbDone(void* data, wl_callback*, uint32_t) {
    static_cast<App*>(data)->onFrameDone();
}
const wl_callback_listener kFrameListener = { cbDone };

void seatCaps(void* data, wl_seat*, uint32_t caps) {
    static_cast<App*>(data)->onSeatCapabilities(caps);
}
void seatName(void*, wl_seat*, const char*) {}
const wl_seat_listener kSeatListener = { seatCaps, seatName };

void ptrEnter(void* data, wl_pointer*, uint32_t, wl_surface*, wl_fixed_t x, wl_fixed_t y) {
    static_cast<App*>(data)->onPointerEnter(wl_fixed_to_double(x), wl_fixed_to_double(y));
}
void ptrLeave(void* data, wl_pointer*, uint32_t, wl_surface*) {
    static_cast<App*>(data)->onPointerLeave();
}
void ptrMotion(void* data, wl_pointer*, uint32_t, wl_fixed_t x, wl_fixed_t y) {
    static_cast<App*>(data)->onPointerMotion(wl_fixed_to_double(x), wl_fixed_to_double(y));
}
void ptrButton(void* data, wl_pointer*, uint32_t, uint32_t, uint32_t button, uint32_t state) {
    static_cast<App*>(data)->onPointerButton(button, state);
}
void ptrAxis(void* data, wl_pointer*, uint32_t, uint32_t axis, wl_fixed_t val) {
    static_cast<App*>(data)->onPointerAxis(axis, wl_fixed_to_double(val));
}
void ptrFrame(void*, wl_pointer*) {}
void ptrAxisSource(void*, wl_pointer*, uint32_t) {}
void ptrAxisStop(void*, wl_pointer*, uint32_t, uint32_t) {}
void ptrAxisDiscrete(void*, wl_pointer*, uint32_t, int32_t) {}
void ptrAxisValue120(void*, wl_pointer*, uint32_t, int32_t) {}
void ptrAxisRelDir(void*, wl_pointer*, uint32_t, uint32_t) {}
const wl_pointer_listener kPtrListener = {
    ptrEnter, ptrLeave, ptrMotion, ptrButton, ptrAxis,
    ptrFrame, ptrAxisSource, ptrAxisStop, ptrAxisDiscrete, ptrAxisValue120, ptrAxisRelDir,
    nullptr
};

void kbKeymap(void* data, wl_keyboard*, uint32_t fmt, int fd, uint32_t size) {
    static_cast<App*>(data)->onKeymap(fmt, fd, size);
}
void kbEnter(void*, wl_keyboard*, uint32_t, wl_surface*, wl_array*) {}
void kbLeave(void*, wl_keyboard*, uint32_t, wl_surface*) {}
void kbKey(void* data, wl_keyboard*, uint32_t, uint32_t, uint32_t key, uint32_t state) {
    static_cast<App*>(data)->onKey(key, state);
}
void kbMods(void* data, wl_keyboard*, uint32_t, uint32_t dep, uint32_t lat, uint32_t lock, uint32_t grp) {
    static_cast<App*>(data)->onModifiers(dep, lat, lock, grp);
}
void kbRepeat(void*, wl_keyboard*, int32_t, int32_t) {}
const wl_keyboard_listener kKbListener = { kbKeymap, kbEnter, kbLeave, kbKey, kbMods, kbRepeat };

float easeOutCubic(float t) {
    float u = 1.0f - clampVal(t, 0.0f, 1.0f);
    return 1.0f - u * u * u;
}

} // namespace

App::App(Mode mode, float renderScale) : mode_(mode), renderScale_(clampVal(renderScale, 0.35f, 1.0f)) {
    xkbCtx_ = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
}

App::~App() {
    // Destroy GL/EGL and screencopy Wayland objects BEFORE wl_display_disconnect!
    renderer_.destroy();
    screencopy_.destroy();
    if (frameCb_) wl_callback_destroy(frameCb_);
    if (pointer_) wl_pointer_destroy(pointer_);
    if (keyboard_) wl_keyboard_destroy(keyboard_);
    if (fracScale_) wp_fractional_scale_v1_destroy(fracScale_);
    if (viewport_) wp_viewport_destroy(viewport_);
    if (layerSurface_) zwlr_layer_surface_v1_destroy(layerSurface_);
    if (surface_) wl_surface_destroy(surface_);
    if (fracScaleMgr_) wp_fractional_scale_manager_v1_destroy(fracScaleMgr_);
    if (viewporter_) wp_viewporter_destroy(viewporter_);
    if (layerShell_) zwlr_layer_shell_v1_destroy(layerShell_);
    if (output_) wl_output_destroy(output_);
    if (seat_) wl_seat_destroy(seat_);
    if (shm_) wl_shm_destroy(shm_);
    if (compositor_) wl_compositor_destroy(compositor_);
    if (registry_) wl_registry_destroy(registry_);
    if (xkbState_) xkb_state_unref(xkbState_);
    if (xkbKeymap_) xkb_keymap_unref(xkbKeymap_);
    if (xkbCtx_) xkb_context_unref(xkbCtx_);
    if (display_) wl_display_disconnect(display_);
    if (wifiActiveWritten_) {
        unlink(kWifiActiveFile);
        wifiActiveWritten_ = false;
    }
}

void App::onGlobal(wl_registry* reg, uint32_t name, const char* iface, uint32_t ver) {
    if (std::strcmp(iface, wl_compositor_interface.name) == 0) {
        compositor_ = static_cast<wl_compositor*>(wl_registry_bind(reg, name, &wl_compositor_interface, std::min(ver, 6u)));
    } else if (std::strcmp(iface, wl_shm_interface.name) == 0) {
        shm_ = static_cast<wl_shm*>(wl_registry_bind(reg, name, &wl_shm_interface, 1));
        screencopy_.setWlShm(shm_);
    } else if (std::strcmp(iface, wl_seat_interface.name) == 0) {
        seat_ = static_cast<wl_seat*>(wl_registry_bind(reg, name, &wl_seat_interface, std::min(ver, 7u)));
        wl_seat_add_listener(seat_, &kSeatListener, this);
    } else if (std::strcmp(iface, wl_output_interface.name) == 0 && !output_) {
        output_ = static_cast<wl_output*>(wl_registry_bind(reg, name, &wl_output_interface, std::min(ver, 4u)));
    } else if (std::strcmp(iface, zwlr_layer_shell_v1_interface.name) == 0) {
        layerShell_ = static_cast<zwlr_layer_shell_v1*>(wl_registry_bind(reg, name, &zwlr_layer_shell_v1_interface, std::min(ver, 4u)));
    } else if (std::strcmp(iface, wp_viewporter_interface.name) == 0) {
        viewporter_ = static_cast<wp_viewporter*>(wl_registry_bind(reg, name, &wp_viewporter_interface, 1));
    } else if (std::strcmp(iface, wp_fractional_scale_manager_v1_interface.name) == 0) {
        fracScaleMgr_ = static_cast<wp_fractional_scale_manager_v1*>(wl_registry_bind(reg, name, &wp_fractional_scale_manager_v1_interface, 1));
    } else {
        screencopy_.bindGlobal(reg, name, iface, ver);
    }
}

void App::onSeatCapabilities(uint32_t caps) {
    if ((caps & WL_SEAT_CAPABILITY_POINTER) && !pointer_ && isWifiMode()) {
        pointer_ = wl_seat_get_pointer(seat_);
        wl_pointer_add_listener(pointer_, &kPtrListener, this);
    }
    if ((caps & WL_SEAT_CAPABILITY_KEYBOARD) && !keyboard_ && isWifiMode()) {
        keyboard_ = wl_seat_get_keyboard(seat_);
        wl_keyboard_add_listener(keyboard_, &kKbListener, this);
    }
}

void App::onLayerConfigure(uint32_t serial, uint32_t w, uint32_t h) {
    zwlr_layer_surface_v1_ack_configure(layerSurface_, serial);
    if (w > 0) logicalW_ = static_cast<int>(w);
    if (h > 0) logicalH_ = static_cast<int>(h);
    configured_ = true;
    updateDimensions();
    updateInputMask();
}

void App::onLayerClosed() {
    running_ = false;
}

void App::onPreferredScale(uint32_t scale120) {
    if (scale120 > 0) {
        scale_ = static_cast<double>(scale120) / 120.0;
        updateDimensions();
    }
}

void App::updateDimensions() {
    physW_ = std::max(1, static_cast<int>(std::llround(logicalW_ * scale_)));
    physH_ = std::max(1, static_cast<int>(std::llround(logicalH_ * scale_)));
    if (viewport_) {
        wp_viewport_set_destination(viewport_, logicalW_, logicalH_);
    }
    if (renderer_.isReady()) {
        renderer_.resize(physW_, physH_);
    }
    if (isWifiMode()) {
        ui_.syncNodes(wifi_.networks, logicalW_, logicalH_);
        uiDirty_ = true;
    }
}

void App::updateInputMask() {
    if (!compositor_ || !surface_) return;
    wl_region* reg = wl_compositor_create_region(compositor_);
    if (isWifiMode()) {
        wl_region_add(reg, 0, 0, logicalW_, logicalH_);
    }
    wl_surface_set_input_region(surface_, reg);
    wl_region_destroy(reg);
}

void App::beginWarpAnim(float target, double duration) {
    animFromWarp_ = warpProgress_;
    animToWarp_ = target;
    animStartTime_ = nowSec();
    animDuration_ = std::max(0.01, duration);
    animActive_ = true;
}

void App::nudgeSurf(double dx, double dy) {
    if (isWifiMode()) {
        // Infinite canvas without clamping, matching workspace Infinite Desktop
        surfOffsetX_ += static_cast<float>(dx);
        surfOffsetY_ += static_cast<float>(dy);
        targetBhX_ = surfOffsetX_;
        targetBhY_ = surfOffsetY_;
    } else {
        float maxX = static_cast<float>(logicalW_) * 0.45f;
        float maxY = static_cast<float>(logicalH_) * 0.45f;
        targetBhX_ = clampVal(targetBhX_ + static_cast<float>(dx), -maxX, maxX);
        targetBhY_ = clampVal(targetBhY_ + static_cast<float>(dy), -maxY, maxY);
    }
    float mag = static_cast<float>(std::hypot(dx, dy));
    if (mag > 0.1f) {
        surfSpeed_ = std::min(30.0f, surfSpeed_ + mag * 0.45f);
    }
    uiDirty_ = true;
}

void App::adjustZoomLog(double deltaLog, bool immediate) {
    // Cap zoom cleanly at log(1e8) ~= 18.42068 to match renderer effZoom limit (zero dead-scroll past end)
    targetBhLogZoom_ = clampVal(targetBhLogZoom_ + deltaLog, -4.2, 18.42068);
    targetBhZoom_ = static_cast<float>(std::exp(targetBhLogZoom_));
    if (immediate) {
        bhLogZoom_ = targetBhLogZoom_;
        bhZoom_ = targetBhZoom_;
    }
    uiDirty_ = true;
}

void App::requestSmoothClose() {
    if (closing_) return;
    closing_ = true;
    shown_ = false;
    beginWarpAnim(0.0f, 0.22);
}

void App::requestImmediateQuit() {
    running_ = false;
}

void App::closePrompt() {
    uiState_.promptMode.clear();
    uiState_.selectedSsid.clear();
    uiState_.passwordText.clear();
    uiState_.hoverAction = false;
    uiState_.hoverForget = false;
    wifi_.clearError();
    uiDirty_ = true;
}

void App::handleNodeClick(const WifiNet& net) {
    if (wifi_.busy) return;
    if (net.inUse) {
        uiState_.selectedSsid = net.ssid;
        uiState_.selectedNet = net;
        uiState_.promptMode = "connected";
        wifi_.clearStatus();
        uiDirty_ = true;
    } else if (net.saved || !net.secured) {
        closePrompt();
        wifi_.connect(net, "");
        uiDirty_ = true;
    } else {
        uiState_.selectedSsid = net.ssid;
        uiState_.selectedNet = net;
        uiState_.passwordText.clear();
        uiState_.showPassword = false;
        uiState_.promptMode = "password";
        uiState_.caretVisible = true;
        lastBlinkToggle_ = nowSec();
        wifi_.clearStatus();
        uiDirty_ = true;
    }
}

void App::onPointerEnter(double x, double y) {
    ptrX_ = x;
    ptrY_ = y;
}

void App::onPointerLeave() {
    if (uiState_.hoveredNode != -1 || uiState_.hoverAction || uiState_.hoverForget) {
        uiState_.hoveredNode = -1;
        uiState_.hoverAction = false;
        uiState_.hoverForget = false;
        uiDirty_ = true;
    }
}

void App::onPointerMotion(double x, double y) {
    ptrX_ = x;
    ptrY_ = y;
    if (ptrRightDown_ || (ptrDown_ && modShift_)) {
        double stepX = x - lastX_;
        double stepY = y - lastY_;
        lastX_ = x;
        lastY_ = y;
        didDrag_ = true;
        targetBhTilt_ = clampVal(targetBhTilt_ + static_cast<float>(stepX) * 0.0045f, -1.45f, 1.45f);
        adjustZoomLog(stepY * -0.0032, false);
        return;
    }
    if (isWifiMode() && ptrDown_ && modSuper_ && modAlt_ && modCtrl_) {
        double stepX = x - lastX_;
        double stepY = y - lastY_;
        lastX_ = x;
        lastY_ = y;
        didDrag_ = true;
        // When bridge is connected, infinite_desktop_core.py forwards raw evdev wifi_cam
        // with identical sensitivity and uncapped log zoom.
        if (!hypr_.isBridgeConnected()) {
            bhTilt_ = clampVal(bhTilt_ + static_cast<float>(stepX) * 0.004f, -1.45f, 1.45f);
            targetBhTilt_ = bhTilt_;
            adjustZoomLog(stepY * -0.0028, true);
        }
        return;
    }
    if (ptrDown_) {
        double stepX = x - lastX_;
        double stepY = y - lastY_;
        lastX_ = x;
        lastY_ = y;
        if (isWifiMode()) {
            // In WiFi Black Hole mode, pan ONLY on SUPER+ALT+drag and keep it isolated
            // from workspace windows. When bridge is connected, infinite_desktop_core.py
            // forwards raw evdev wifi_pan deltas with exact workspace feel & sensitivity.
            if (modSuper_ && modAlt_ && !modCtrl_) {
                if (std::hypot(stepX, stepY) > 0.01) {
                    didDrag_ = true;
                }
                if (!hypr_.isBridgeConnected() && (std::fabs(stepX) > 0.01 || std::fabs(stepY) > 0.01)) {
                    nudgeSurf(stepX, stepY);
                }
                return;
            }
            // Don't start panning on plain left-drag; preserve crisp clicks on WiFi nodes.
            return;
        }
        if (!didDrag_ && std::hypot(x - pressX_, y - pressY_) >= 6.0) {
            didDrag_ = true;
        }
        if (didDrag_) {
            int rdx = static_cast<int>(std::llround(stepX));
            int rdy = static_cast<int>(std::llround(stepY));
            if (rdx != 0 || rdy != 0) {
                hasPanned_ = true;
                nudgeSurf(rdx, rdy);
                hypr_.sendPan(rdx, rdy);
            }
        }
        return;
    }

    auto hit = ui_.hitTest(x, y, uiState_);
    int nextHov = (hit.kind == HitKind::Node) ? hit.nodeIndex : -1;
    bool nextAct = (hit.kind == HitKind::PromptAction);
    bool nextForget = (hit.kind == HitKind::PromptForget);
    if (nextHov != uiState_.hoveredNode || nextAct != uiState_.hoverAction || nextForget != uiState_.hoverForget) {
        uiState_.hoveredNode = nextHov;
        uiState_.hoverAction = nextAct;
        uiState_.hoverForget = nextForget;
        uiDirty_ = true;
    }
}

void App::onPointerButton(uint32_t button, uint32_t state) {
    if (button == BTN_RIGHT) {
        if (state == WL_POINTER_BUTTON_STATE_PRESSED) {
            ptrRightDown_ = true;
            lastX_ = ptrX_;
            lastY_ = ptrY_;
        } else {
            ptrRightDown_ = false;
        }
        return;
    }
    if (button != BTN_LEFT) return;
    if (state == WL_POINTER_BUTTON_STATE_PRESSED) {
        ptrDown_ = true;
        didDrag_ = false;
        pressX_ = lastX_ = ptrX_;
        pressY_ = lastY_ = ptrY_;
    } else {
        bool wasDrag = didDrag_;
        ptrDown_ = false;
        didDrag_ = false;
        if (wasDrag || modSuper_ || modAlt_) return;

        auto hit = ui_.hitTest(ptrX_, ptrY_, uiState_);
        switch (hit.kind) {
            case HitKind::PromptClose:
                closePrompt();
                break;
            case HitKind::PromptForget:
                if (uiState_.selectedNet.saved && !uiState_.selectedNet.ssid.empty()) {
                    wifi_.forget(uiState_.selectedNet.ssid);
                    uiDirty_ = true;
                }
                break;
            case HitKind::PromptEye:
                uiState_.showPassword = !uiState_.showPassword;
                uiDirty_ = true;
                break;
            case HitKind::PromptAction:
                if (uiState_.promptMode == "password") {
                    wifi_.connect(uiState_.selectedNet, uiState_.passwordText);
                } else if (uiState_.promptMode == "connected") {
                    wifi_.disconnect(uiState_.selectedNet.ssid);
                }
                uiDirty_ = true;
                break;
            case HitKind::PromptInput:
            case HitKind::PromptBg:
                break;
            case HitKind::Node:
                if (hit.nodeIndex >= 0 && hit.nodeIndex < static_cast<int>(ui_.nodes().size())) {
                    handleNodeClick(ui_.nodes()[hit.nodeIndex].net);
                }
                break;
            case HitKind::CoreRescan:
                if (!wifi_.radioOn) wifi_.toggleRadio();
                else wifi_.startScan(true);
                uiDirty_ = true;
                break;
            case HitKind::None:
                if (!uiState_.promptMode.empty()) closePrompt();
                else requestSmoothClose();
                break;
        }
    }
}

void App::onPointerAxis(uint32_t axis, double value) {
    if (isWifiMode() && modSuper_ && modAlt_ && axis == WL_POINTER_AXIS_VERTICAL_SCROLL) {
        if (!hypr_.isBridgeConnected()) {
            adjustZoomLog((-value / 15.0) * 0.14, true);
        }
        return;
    }
    if (modCtrl_ && axis == WL_POINTER_AXIS_VERTICAL_SCROLL) {
        adjustZoomLog(-value * 0.014, false);
        return;
    }
    if (axis == WL_POINTER_AXIS_HORIZONTAL_SCROLL) scrollAccumX_ += -value * 0.45;
    else if (axis == WL_POINTER_AXIS_VERTICAL_SCROLL) scrollAccumY_ += -value * 0.45;

    int dx = static_cast<int>(std::llround(scrollAccumX_));
    int dy = static_cast<int>(std::llround(scrollAccumY_));
    if (dx != 0 || dy != 0) {
        scrollAccumX_ -= dx;
        scrollAccumY_ -= dy;
        nudgeSurf(dx, dy);
        if (!isWifiMode()) {
            hasPanned_ = true;
            hypr_.sendPan(dx, dy);
        }
    }
}

void App::onKeymap(uint32_t format, int fd, uint32_t size) {
    if (format != WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1) {
        close(fd);
        return;
    }
    char* map = static_cast<char*>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
    if (map != MAP_FAILED) {
        xkb_keymap* km = xkb_keymap_new_from_string(xkbCtx_, map, XKB_KEYMAP_FORMAT_TEXT_V1, XKB_KEYMAP_COMPILE_NO_FLAGS);
        munmap(map, size);
        if (km) {
            if (xkbKeymap_) xkb_keymap_unref(xkbKeymap_);
            if (xkbState_) xkb_state_unref(xkbState_);
            xkbKeymap_ = km;
            xkbState_ = xkb_state_new(km);
        }
    }
    close(fd);
}

void App::onModifiers(uint32_t dep, uint32_t lat, uint32_t lock, uint32_t grp) {
    if (!xkbState_) return;
    xkb_state_update_mask(xkbState_, dep, lat, lock, 0, 0, grp);
    modSuper_ = xkb_state_mod_name_is_active(xkbState_, XKB_MOD_NAME_LOGO, XKB_STATE_MODS_EFFECTIVE) > 0;
    modAlt_ = xkb_state_mod_name_is_active(xkbState_, XKB_MOD_NAME_ALT, XKB_STATE_MODS_EFFECTIVE) > 0;
    modCtrl_ = xkb_state_mod_name_is_active(xkbState_, XKB_MOD_NAME_CTRL, XKB_STATE_MODS_EFFECTIVE) > 0;
    modShift_ = xkb_state_mod_name_is_active(xkbState_, XKB_MOD_NAME_SHIFT, XKB_STATE_MODS_EFFECTIVE) > 0;
}

void App::deleteLastUtf8Char(std::string& s) {
    while (!s.empty()) {
        unsigned char c = static_cast<unsigned char>(s.back());
        s.pop_back();
        if ((c & 0xC0) != 0x80) break;
    }
}

void App::onKey(uint32_t key, uint32_t state) {
    if (state != WL_KEYBOARD_KEY_STATE_PRESSED || !xkbState_) return;
    uint32_t xkbKey = key + 8;
    xkb_keysym_t sym = xkb_state_key_get_one_sym(xkbState_, xkbKey);

    if (sym == XKB_KEY_Escape) {
        if (!uiState_.promptMode.empty()) closePrompt();
        else requestSmoothClose();
        return;
    }

    if (uiState_.promptMode == "password") {
        if (sym == XKB_KEY_Return || sym == XKB_KEY_KP_Enter) {
            wifi_.connect(uiState_.selectedNet, uiState_.passwordText);
            uiDirty_ = true;
            return;
        }
        if (sym == XKB_KEY_BackSpace) {
            deleteLastUtf8Char(uiState_.passwordText);
            uiDirty_ = true;
            return;
        }
        char buf[32];
        int len = xkb_state_key_get_utf8(xkbState_, xkbKey, buf, sizeof(buf));
        if (len > 0 && static_cast<unsigned char>(buf[0]) >= 0x20 && buf[0] != 0x7f &&
            uiState_.passwordText.size() + static_cast<size_t>(len) <= 256) {
            uiState_.passwordText.append(buf, static_cast<size_t>(len));
            uiDirty_ = true;
        }
        return;
    }

    if (uiState_.promptMode.empty()) {
        if (!isWifiMode()) {
            if (sym == XKB_KEY_Left) hypr_.sendNav("left");
            else if (sym == XKB_KEY_Right) hypr_.sendNav("right");
            else if (sym == XKB_KEY_Up) hypr_.sendNav("up");
            else if (sym == XKB_KEY_Down) hypr_.sendNav("down");
        }
        if (sym == XKB_KEY_r || sym == XKB_KEY_R) {
            targetBhX_ = 0.0f;
            targetBhY_ = 0.0f;
            targetBhTilt_ = 0.115f;
            targetBhLogZoom_ = 0.0;
            targetBhZoom_ = 1.0f;
            uiDirty_ = true;
        }
    }
}

void App::syncDesktopAndWindows() {
    hypr_.queryDesktop(mon_, hyprWins_);
    if (mon_.width > 0 && mon_.height > 0 && scale_ <= 0.1 && mon_.scale > 0.1) {
        scale_ = mon_.scale;
        updateDimensions();
    }

    std::vector<HyprWindow> active;
    hasFullscreenWin_ = false;
    for (const auto& w : hyprWins_) {
        bool onSpecial = (mon_.specialWsId != 0 && w.wsId == mon_.specialWsId);
        bool onActive = (w.wsId == mon_.activeWsId);
        if (!w.hidden && w.w > 4 && w.h > 4 && (onActive || onSpecial)) {
            active.push_back(w);
            if (onActive && w.fullscreen > 0) hasFullscreenWin_ = true;
        }
    }
    screencopy_.syncLiveWindows(active);

    drawWins_.clear();
    drawWins_.reserve(active.size());
    for (const auto& w : active) {
        DrawWinInfo di;
        di.bareAddr = w.bareAddr;
        auto lit = hypr_.liveWinPos.find(w.bareAddr);
        if (lit != hypr_.liveWinPos.end()) {
            di.x = lit->second.x;
            di.y = lit->second.y;
            di.w = lit->second.w;
            di.h = lit->second.h;
        } else {
            di.x = w.x;
            di.y = w.y;
            di.w = w.w;
            di.h = w.h;
        }
        bool onSpecial = (mon_.specialWsId != 0 && w.wsId == mon_.specialWsId);
        int baseZ = onSpecial ? 600 : (w.fullscreen > 0 ? 500 : (w.floating ? 200 : 10));
        di.z = baseZ + std::max(0, 50 - w.focusHistoryId);
        drawWins_.push_back(std::move(di));
    }
    std::sort(drawWins_.begin(), drawWins_.end(), [](const DrawWinInfo& a, const DrawWinInfo& b) {
        return a.z < b.z;
    });
}

void App::scheduleFrame() {
    if (framePending_ || !surface_) return;
    frameCb_ = wl_surface_frame(surface_);
    wl_callback_add_listener(frameCb_, &kFrameListener, this);
    framePending_ = true;
}

void App::onFrameDone() {
    if (frameCb_) {
        wl_callback_destroy(frameCb_);
        frameCb_ = nullptr;
    }
    framePending_ = false;
}

void App::renderAndCommit() {
    if (!renderer_.isReady() || !configured_) return;

    // Update live window positions from bridge before rendering
    for (auto& di : drawWins_) {
        auto lit = hypr_.liveWinPos.find(di.bareAddr);
        if (lit != hypr_.liveWinPos.end()) {
            di.x = lit->second.x;
            di.y = lit->second.y;
            di.w = lit->second.w;
            di.h = lit->second.h;
        }
    }

    if (isWifiMode() && uiDirty_ && warpProgress_ > 0.001f) {
        uiState_.logicalW = logicalW_;
        uiState_.logicalH = logicalH_;
        uiState_.physW = physW_;
        uiState_.physH = physH_;
        uiState_.scale = scale_;
        uiState_.surfOffsetX = surfOffsetX_;
        uiState_.surfOffsetY = surfOffsetY_;
        uiState_.bhZoom = bhZoom_;
        uiState_.bhTilt = bhTilt_;
        uiState_.bhTime = orbitTime_;
        uiState_.busy = wifi_.busy;
        uiState_.statusMsg = wifi_.statusMsg;
        uiState_.statusError = wifi_.statusError;
        ui_.render(uiState_, palette_);
        int dx = 0, dy = 0, dw = 0, dh = 0;
        if (ui_.hasDirtyRect()) {
            ui_.getDirtyRect(dx, dy, dw, dh);
            renderer_.uploadUiSurface(ui_.data(), ui_.width(), ui_.height(), dx, dy, dw, dh);
        } else {
            renderer_.uploadUiSurface(ui_.data(), ui_.width(), ui_.height());
        }
        uiDirty_ = false;
    }

    RenderParams rp;
    rp.logicalW = logicalW_;
    rp.logicalH = logicalH_;
    rp.physW = physW_;
    rp.physH = physH_;
    rp.scale = scale_;
    rp.renderScale = renderScale_;
    rp.bhTime = bhTime_;
    rp.warpProgress = warpProgress_;
    rp.surfOffsetX = surfOffsetX_;
    rp.surfOffsetY = surfOffsetY_;
    rp.bhTilt = bhTilt_;
    rp.bhZoom = bhZoom_;
    rp.connX = connX_;
    rp.connY = connY_;
    rp.connActive = (connAnim_ != ConnAnim::None && connAlpha_ > 0.005f);
    rp.connStrength = connAlpha_;
    rp.connStart = connStart_;
    rp.connEnd = connEnd_;
    rp.hasPanned = hasPanned_;
    rp.snapReady = snapReady_;
    rp.drawUi = isWifiMode();
    rp.hasFullscreenWin = hasFullscreenWin_;
    rp.bgCol = palette_.color("background", "#0B0B0C", 1.0f);
    rp.fgCol = palette_.color("foreground", "#DBDCDE", 1.0f);
    rp.monX = mon_.x;
    rp.monY = mon_.y;

    scheduleFrame();
    renderer_.renderFrame(rp, drawWins_, screencopy_);
}

bool App::init() {
    startTime_ = nowSec();
    lastTickTime_ = startTime_;

    display_ = wl_display_connect(nullptr);
    if (!display_) {
        std::fprintf(stderr, "[bin-idris] Failed to connect to Wayland display\n");
        return false;
    }
    registry_ = wl_display_get_registry(display_);
    wl_registry_add_listener(registry_, &kRegListener, this);
    wl_display_roundtrip(display_);
    wl_display_roundtrip(display_); // receive toplevel events

    if (!compositor_ || !layerShell_ || !shm_) {
        std::fprintf(stderr, "[bin-idris] Missing required Wayland globals (compositor/layer-shell/shm)\n");
        return false;
    }

    if (isWifiMode()) {
        if (FILE* f = std::fopen(kWifiActiveFile, "w")) {
            std::fprintf(f, "%d\n", static_cast<int>(getpid()));
            std::fclose(f);
            wifiActiveWritten_ = true;
        }
    }

    hypr_.onStateUpdate = [this](int dx, int dy, bool panning) {
        if (isWifiMode()) return;
        if (dx != 0 || dy != 0 || panning) {
            hasPanned_ = true;
            nudgeSurf(dx, dy);
        }
        if (isAutoSurf() && panning) {
            autoSurfCloseAt_ = 0.0;
        }
    };
    hypr_.onSurfPing = [this](int dx, int dy) {
        if (isWifiMode()) return;
        if (isAutoSurf()) autoSurfCloseAt_ = 0.0;
        hasPanned_ = true;
        nudgeSurf(dx, dy);
    };
    hypr_.onSurfEnd = [this]() {
        if (isWifiMode()) return;
        if (isAutoSurf() && !closing_) {
            autoSurfCloseAt_ = nowSec() + 0.26;
        }
    };
    hypr_.onCamUpdate = [this](double dtilt, double dzoom) {
        if (isWifiMode()) return;
        targetBhTilt_ = clampVal(targetBhTilt_ + static_cast<float>(dtilt), -1.45f, 1.45f);
        adjustZoomLog(dzoom, false);
    };
    hypr_.onWifiPan = [this](int dx, int dy) {
        if (!isWifiMode() || (dx == 0 && dy == 0)) return;
        if (ptrDown_) didDrag_ = true;
        nudgeSurf(dx, dy);
    };
    hypr_.onWifiCam = [this](double dtilt, double dzoom) {
        if (!isWifiMode()) return;
        bhTilt_ = clampVal(bhTilt_ + static_cast<float>(dtilt), -1.45f, 1.45f);
        targetBhTilt_ = bhTilt_;
        adjustZoomLog(dzoom, true);
    };
    hypr_.connectBridge();

    // Query Hyprland geometry before surface creation
    hypr_.queryDesktop(mon_, hyprWins_);
    if (mon_.scale > 0.1) scale_ = mon_.scale;
    if (mon_.width > 0 && mon_.height > 0) {
        logicalW_ = static_cast<int>(std::llround(mon_.width / scale_));
        logicalH_ = static_cast<int>(std::llround(mon_.height / scale_));
    }

    surface_ = wl_compositor_create_surface(compositor_);
    if (viewporter_) {
        viewport_ = wp_viewporter_get_viewport(viewporter_, surface_);
    }
    if (fracScaleMgr_) {
        fracScale_ = wp_fractional_scale_manager_v1_get_fractional_scale(fracScaleMgr_, surface_);
        wp_fractional_scale_v1_add_listener(fracScale_, &kFracListener, this);
    }

    layerSurface_ = zwlr_layer_shell_v1_get_layer_surface(
        layerShell_, surface_, output_,
        ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY,
        "bin_idris"
    );
    zwlr_layer_surface_v1_add_listener(layerSurface_, &kLayerListener, this);
    zwlr_layer_surface_v1_set_anchor(layerSurface_,
        ZWLR_LAYER_SURFACE_V1_ANCHOR_TOP |
        ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM |
        ZWLR_LAYER_SURFACE_V1_ANCHOR_LEFT |
        ZWLR_LAYER_SURFACE_V1_ANCHOR_RIGHT);
    zwlr_layer_surface_v1_set_exclusive_zone(layerSurface_, -1);
    zwlr_layer_surface_v1_set_size(layerSurface_, 0, 0);
    zwlr_layer_surface_v1_set_keyboard_interactivity(
        layerSurface_,
        isWifiMode() ? 1u : 0u // 1 = exclusive, 0 = none
    );
    wl_surface_commit(surface_);
    wl_display_roundtrip(display_);

    updateDimensions();
    updateInputMask();

    if (!renderer_.init(display_, surface_, physW_, physH_)) {
        return false;
    }

    std::string wpPath = configDir() + "/hypr/wallpaper_effects/.wallpaper_current";

    // Start clean 1-frame output snapshot before showing overlay
    if (screencopy_.hasOutputCapture() && output_) {
        outputCaptureStarted_ = screencopy_.startOutputCapture(output_);
    }

    // In WiFi mode with output screencopy, skip loading heavy wallpaper texture and live per-window SHM captures
    if (!isWifiMode() || !outputCaptureStarted_) {
        renderer_.loadWallpaper(wpPath);
        syncDesktopAndWindows();
    } else {
        for (const auto& w : hyprWins_) {
            if (!w.hidden && w.w > 4 && w.h > 4 && w.wsId == mon_.activeWsId && w.fullscreen > 0) {
                hasFullscreenWin_ = true;
                break;
            }
        }
    }
    nextWindowSyncAt_ = nowSec() + 0.5;

    if (isWifiMode()) {
        wifi_.startScan(false);
    }

    std::fprintf(stderr,
        "[bin-idris] Ready mode=%s size=%dx%d@%.2f outputCap=%d toplevelCap=%d toplevels=%zu bridge=%d\n",
        mode_ == Mode::Wifi ? "wifi" : (mode_ == Mode::Surf ? "surf" : "surf-pin"),
        physW_, physH_, scale_,
        outputCaptureStarted_ ? 1 : 0,
        screencopy_.hasToplevelCapture() ? 1 : 0,
        screencopy_.toplevelCount(),
        hypr_.isBridgeConnected() ? 1 : 0
    );

    renderAndCommit();
    wl_display_flush(display_);
    return true;
}

int App::run() {
    std::vector<pollfd> pfds;
    std::vector<int> wifiFds;
    pfds.reserve(8);
    wifiFds.reserve(4);

    while (running_) {
        double now = nowSec();
        double dt = clampVal(now - lastTickTime_, 0.0, 0.05);
        lastTickTime_ = now;

        if (!snapReady_ && screencopy_.outputReady()) {
            snapReady_ = true;
        }
        if (!shown_ && !closing_) {
            if (snapReady_) {
                shown_ = true;
                beginWarpAnim(1.0f, 0.42);
                uiDirty_ = true;
            } else if (!outputCaptureStarted_ || (now - startTime_) >= 0.25) {
                if (isWifiMode()) {
                    renderer_.loadWallpaper(configDir() + "/hypr/wallpaper_effects/.wallpaper_current");
                }
                shown_ = true;
                beginWarpAnim(1.0f, 0.42);
                uiDirty_ = true;
            }
        }

        if (animActive_) {
            float t = static_cast<float>((now - animStartTime_) / animDuration_);
            float e = easeOutCubic(t);
            warpProgress_ = animFromWarp_ + (animToWarp_ - animFromWarp_) * e;
            if (t >= 1.0f) {
                warpProgress_ = animToWarp_;
                animActive_ = false;
                if (closing_) {
                    running_ = false;
                    break;
                }
            }
        }

        float mk = 1.0f - static_cast<float>(std::exp(-16.0 * dt));
        float prevX = surfOffsetX_, prevY = surfOffsetY_, prevTilt = bhTilt_;
        double prevLogZoom = bhLogZoom_;
        surfOffsetX_ += (targetBhX_ - surfOffsetX_) * mk;
        surfOffsetY_ += (targetBhY_ - surfOffsetY_) * mk;
        bhTilt_ += (targetBhTilt_ - bhTilt_) * mk;
        bhLogZoom_ += (targetBhLogZoom_ - bhLogZoom_) * static_cast<double>(mk);
        bhZoom_ = static_cast<float>(std::exp(bhLogZoom_));
        if (isWifiMode() && (std::fabs(surfOffsetX_ - prevX) > 0.05f || std::fabs(surfOffsetY_ - prevY) > 0.05f ||
                             std::fabs(bhTilt_ - prevTilt) > 0.0005f || std::fabs(bhLogZoom_ - prevLogZoom) > 0.0005)) {
            uiDirty_ = true;
        }
        surfSpeed_ *= static_cast<float>(std::exp(-8.0 * dt));
        if (surfSpeed_ < 0.05f) surfSpeed_ = 0.0f;
        // 100% pure wall-clock delta time so drag/redraw rate never accelerates black hole rotation
        bhTimeD_ += dt;
        bhTime_ = static_cast<float>(std::fmod(bhTimeD_, 3600.0));
        bool cardOpen = isWifiMode() && !uiState_.promptMode.empty() && !uiState_.selectedSsid.empty();
        if (!cardOpen) {
            orbitTime_ += static_cast<float>(dt);
        }

        // Directional tidal plasma transitions: emerge from star on connect, drain into BH on disconnect
        if (isWifiMode()) {
            std::string usedSsid;
            for (const auto& n : wifi_.networks) {
                if (n.inUse) {
                    usedSsid = n.ssid;
                    break;
                }
            }
            std::string desiredSsid;
            if (wifi_.isDisconnecting()) {
                desiredSsid.clear();
            } else if (wifi_.isConnecting()) {
                desiredSsid = wifi_.activeTarget();
            } else {
                desiredSsid = usedSsid;
            }

            if (!firstWifiScanDone_ && !wifi_.networks.empty()) {
                firstWifiScanDone_ = true;
                if (!desiredSsid.empty()) {
                    connAnim_ = ConnAnim::Connected;
                    connSsid_ = desiredSsid;
                    connStart_ = 0.0f;
                    connEnd_ = 1.05f;
                    connAlpha_ = 1.0f;
                }
            } else {
                if (desiredSsid.empty()) {
                    pendingConnSsid_.clear();
                    if (connAnim_ == ConnAnim::Connected || connAnim_ == ConnAnim::Emerging) {
                        connAnim_ = ConnAnim::Draining;
                        connStart_ = -0.10f;
                        connEnd_ = std::max(connEnd_, 0.04f);
                    }
                } else if (connAnim_ == ConnAnim::None) {
                    connAnim_ = ConnAnim::Emerging;
                    connSsid_ = desiredSsid;
                    connStart_ = 0.0f;
                    connEnd_ = -0.04f;
                    connAlpha_ = 1.0f;
                } else if ((connAnim_ == ConnAnim::Connected || connAnim_ == ConnAnim::Emerging) && desiredSsid != connSsid_) {
                    pendingConnSsid_ = desiredSsid;
                    connAnim_ = ConnAnim::Draining;
                    connStart_ = -0.10f;
                    connEnd_ = std::max(connEnd_, 0.04f);
                } else if (connAnim_ == ConnAnim::Draining) {
                    if (desiredSsid != connSsid_) {
                        pendingConnSsid_ = desiredSsid;
                    } else {
                        pendingConnSsid_.clear();
                        if (connStart_ <= 0.02f) {
                            connAnim_ = ConnAnim::Emerging;
                            connStart_ = 0.0f;
                            connEnd_ = std::max(connEnd_, 0.08f);
                        } else {
                            pendingConnSsid_ = connSsid_;
                        }
                    }
                }
            }

            if (connAnim_ == ConnAnim::Emerging) {
                connStart_ = 0.0f;
                connEnd_ += static_cast<float>(dt) * (0.44f + 0.68f * std::max(0.0f, connEnd_));
                connAlpha_ = 1.0f;
                if (connEnd_ >= 1.05f) {
                    connEnd_ = 1.05f;
                    if (!wifi_.isConnecting()) {
                        if (usedSsid == connSsid_) {
                            connAnim_ = ConnAnim::Connected;
                        } else {
                            connAnim_ = ConnAnim::Draining;
                            connStart_ = -0.10f;
                        }
                    } else {
                        connAnim_ = ConnAnim::Connected;
                    }
                }
            } else if (connAnim_ == ConnAnim::Connected) {
                connStart_ = 0.0f;
                connEnd_ = 1.05f;
                connAlpha_ = 1.0f;
            } else if (connAnim_ == ConnAnim::Draining) {
                connEnd_ = std::min(1.05f, connEnd_ + static_cast<float>(dt) * 0.95f);
                connStart_ += static_cast<float>(dt) * (0.44f + 1.02f * std::max(0.0f, connStart_));
                if (connStart_ >= 1.05f) {
                    if (!pendingConnSsid_.empty()) {
                        connSsid_ = std::move(pendingConnSsid_);
                        pendingConnSsid_.clear();
                        connAnim_ = ConnAnim::Emerging;
                        connStart_ = 0.0f;
                        connEnd_ = -0.04f;
                        connAlpha_ = 1.0f;
                    } else {
                        connAnim_ = ConnAnim::None;
                        connSsid_.clear();
                        connStart_ = 0.0f;
                        connEnd_ = 1.05f;
                        connAlpha_ = 0.0f;
                    }
                }
            }

            // Stagger star pull & warmth behind plasma bridge emergence and pinch-off
            double targetPullGoal = 0.0;
            bool targetGlowOn = false;
            if (connAnim_ == ConnAnim::Emerging) {
                targetGlowOn = true;
                double tPull = clampVal((static_cast<double>(connEnd_) - 0.16) / 0.72, 0.0, 1.0);
                targetPullGoal = tPull * tPull * (3.0 - 2.0 * tPull);
            } else if (connAnim_ == ConnAnim::Connected) {
                targetGlowOn = true;
                targetPullGoal = 1.0;
            } else if (connAnim_ == ConnAnim::Draining) {
                targetGlowOn = (connStart_ < 0.12f);
                double tRel = clampVal((static_cast<double>(connStart_) - 0.02) / 0.34, 0.0, 1.0);
                targetPullGoal = 1.0 - tRel * tRel * (3.0 - 2.0 * tRel);
            }
            if (ui_.advancePull(dt, connSsid_, targetPullGoal, targetGlowOn)) {
                uiDirty_ = true;
            }

            if (connAnim_ != ConnAnim::None && !connSsid_.empty()) {
                double syncTime = (uiDirty_ && warpProgress_ > 0.001f) ? static_cast<double>(orbitTime_) : uiState_.bhTime;
                double targetConnX = 0.0, targetConnY = 0.0;
                if (ui_.getStarScreenPos(connSsid_, logicalW_, logicalH_, surfOffsetX_, surfOffsetY_, bhZoom_, bhTilt_, syncTime, targetConnX, targetConnY)) {
                    connX_ = static_cast<float>(targetConnX);
                    connY_ = static_cast<float>(targetConnY);
                }
            }
        }

        // Smooth 15Hz orbital UI refresh in WiFi mode keeps Keplerian star drift cohesive with 60fps shader tether
        // Paused while detail card is open so the selected star and card remain completely stationary
        if (isWifiMode() && shown_ && !wifi_.networks.empty() && !cardOpen && now >= nextOrbitUiAt_) {
            nextOrbitUiAt_ = now + 0.065;
            uiDirty_ = true;
        }

        if (isAutoSurf() && autoSurfCloseAt_ > 0.0 && now >= autoSurfCloseAt_ && !closing_) {
            autoSurfCloseAt_ = 0.0;
            requestSmoothClose();
        }

        if (isWifiMode() && uiState_.promptMode == "password" && (now - lastBlinkToggle_) >= 0.52) {
            lastBlinkToggle_ = now;
            uiState_.caretVisible = !uiState_.caretVisible;
            uiDirty_ = true;
        }

        if (now >= nextBridgeRetryAt_) {
            nextBridgeRetryAt_ = now + 1.0;
            if (!hypr_.isBridgeConnected()) {
                hypr_.connectBridge();
            }
            if (!palette_.hasWatch()) {
                palette_.ensureWatch();
            }
        }

        if (!isWifiMode() && now >= nextWindowSyncAt_) {
            nextWindowSyncAt_ = now + 0.5;
            syncDesktopAndWindows();
        }

        screencopy_.tick(now);

        if (isWifiMode()) {
            bool prevBusy = wifi_.busy;
            std::string prevMsg = wifi_.statusMsg;
            if (wifi_.tick(now)) {
                ui_.syncNodes(wifi_.networks, logicalW_, logicalH_);
                if (prevBusy && !wifi_.busy) {
                    if (!wifi_.statusError && !uiState_.promptMode.empty()) {
                        closePrompt();
                    } else if (wifi_.statusError) {
                        std::string failedSsid;
                        if (wifi_.consumeConnectFailure(failedSsid) && uiState_.promptMode != "password") {
                            for (const auto& n : wifi_.networks) {
                                if (n.ssid == failedSsid && n.secured) {
                                    uiState_.selectedSsid = n.ssid;
                                    uiState_.selectedNet = n;
                                    uiState_.passwordText.clear();
                                    uiState_.showPassword = false;
                                    uiState_.promptMode = "password";
                                    uiState_.caretVisible = true;
                                    lastBlinkToggle_ = now;
                                    break;
                                }
                            }
                        }
                    }
                }
                uiDirty_ = true;
            } else if (prevMsg != wifi_.statusMsg) {
                uiDirty_ = true;
            }
        }

        if (!framePending_) {
            renderAndCommit();
        }

        pfds.clear();
        int wlFd = wl_display_get_fd(display_);
        pfds.push_back({wlFd, POLLIN, 0});

        int inotifyFd = palette_.inotifyFd();
        if (inotifyFd >= 0) pfds.push_back({inotifyFd, POLLIN, 0});

        int bridgeFd = hypr_.bridgeFd();
        if (bridgeFd >= 0) pfds.push_back({bridgeFd, POLLIN, 0});

        wifiFds.clear();
        if (isWifiMode()) {
            wifi_.fillPollFds(wifiFds);
            for (int f : wifiFds) pfds.push_back({f, POLLIN, 0});
        }

        while (wl_display_prepare_read(display_) != 0) {
            wl_display_dispatch_pending(display_);
        }
        wl_display_flush(display_);

        int pollMs = framePending_ ? 40 : 12;
        int pr = poll(pfds.data(), pfds.size(), pollMs);
        if (pr > 0) {
            if (pfds[0].revents & (POLLIN | POLLERR | POLLHUP)) {
                wl_display_read_events(display_);
                wl_display_dispatch_pending(display_);
            } else {
                wl_display_cancel_read(display_);
            }
            for (size_t i = 1; i < pfds.size(); i++) {
                if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
                int fd = pfds[i].fd;
                if (fd == inotifyFd) {
                    if (palette_.handleInotifyEvent()) uiDirty_ = true;
                } else if (fd == bridgeFd) {
                    hypr_.readBridge();
                }
            }
        } else {
            wl_display_cancel_read(display_);
            if (pr < 0 && errno != EINTR) break;
        }
    }
    return 0;
}

} // namespace bh
