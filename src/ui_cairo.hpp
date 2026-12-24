#pragma once

#include "util.hpp"
#include "wallust.hpp"
#include "wifi_nmcli.hpp"

#include <cairo/cairo.h>
#include <cstdint>
#include <pango/pangocairo.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace bh {

struct UiNode {
    WifiNet net;
    double orbitRadiusX = 0.0; // relative to bhW/2 in normalized logical px at zoom=1
    double orbitAngle0 = 0.0;  // base angle around black hole (radians)
    double orbitSpeed = 0.0;   // Keplerian angular speed (rad/s)
    double orbitYBias = 0.0;   // slight vertical elevation offset (px)
    double relX = 0.0;
    double relY = 0.0;
    double pullBlend = 0.0;
    double glowBlend = 0.0;
    // Last computed screen position (logical px)
    double screenX = 0.0;
    double screenY = 0.0;
    // Hit box in logical coords
    double hitX = 0.0, hitY = 0.0, hitW = 0.0, hitH = 0.0;
};

enum class HitKind {
    None,
    CoreRescan,
    Node,
    PromptBg,
    PromptClose,
    PromptForget,
    PromptInput,
    PromptEye,
    PromptAction,
};

struct HitResult {
    HitKind kind = HitKind::None;
    int nodeIndex = -1;
};

struct Rect {
    double x = 0, y = 0, w = 0, h = 0;
    bool contains(double px, double py) const {
        return px >= x && px <= x + w && py >= y && py <= y + h;
    }
};

struct UiState {
    double logicalW = 1600.0;
    double logicalH = 1000.0;
    int physW = 1920;
    int physH = 1200;
    double scale = 1.2;
    double surfOffsetX = 0.0;
    double surfOffsetY = 0.0;
    double bhZoom = 1.0;
    double bhTilt = 0.115;
    double bhTime = 0.0;

    int hoveredNode = -1;
    bool hoverAction = false;
    bool hoverForget = false;
    std::string promptMode; // "", "password", "connected"
    std::string selectedSsid;
    WifiNet selectedNet;
    std::string passwordText;
    bool showPassword = false;
    bool caretVisible = true;
    bool busy = false;
    std::string statusMsg;
    bool statusError = false;
};

class UiCairo {
public:
    UiCairo() = default;
    ~UiCairo();

    void syncNodes(const std::vector<WifiNet>& nets, double logicalW, double logicalH);
    bool advancePull(double dt, const std::string& targetSsid, double targetPullGoal, bool targetGlowOn);
    void computeNodePos(const UiNode& u, double logicalW, double logicalH, double surfOffsetX, double surfOffsetY, double bhZoom, double bhTilt, double bhTime, double& outX, double& outY) const;
    bool getConnectedScreenPos(double logicalW, double logicalH, double surfOffsetX, double surfOffsetY, double bhZoom, double bhTilt, double bhTime, double& outX, double& outY) const;
    bool getStarScreenPos(const std::string& ssid, double logicalW, double logicalH, double surfOffsetX, double surfOffsetY, double bhZoom, double bhTilt, double bhTime, double& outX, double& outY) const;
    void render(const UiState& st, const WallustPalette& pal);
    HitResult hitTest(double lx, double ly, const UiState& st) const;

    const uint8_t* data() const { return surface_ ? cairo_image_surface_get_data(surface_) : nullptr; }
    int width() const { return physW_; }
    int height() const { return physH_; }
    bool hasDirtyRect() const { return hasDirtyRect_; }
    void getDirtyRect(int& x, int& y, int& w, int& h) const {
        x = dirtyX_; y = dirtyY_; w = dirtyW_; h = dirtyH_;
    }
    const std::vector<UiNode>& nodes() const { return nodes_; }

private:
    cairo_surface_t* surface_ = nullptr;
    int physW_ = 0;
    int physH_ = 0;
    bool surfaceCleared_ = false;
    bool hasPrevDirty_ = false;
    int prevDirtyX_ = 0, prevDirtyY_ = 0, prevDirtyW_ = 0, prevDirtyH_ = 0;
    bool hasDirtyRect_ = false;
    int dirtyX_ = 0, dirtyY_ = 0, dirtyW_ = 0, dirtyH_ = 0;

    struct OrbitAssign {
        size_t slotIdx = 0;
        double orbitRadiusX = 0.0;
        double orbitAngle0 = 0.0;
        double orbitSpeed = 0.0;
        double orbitYBias = 0.0;
        double pullFactor = -1.0;
        double pullVel = 0.0;
        double glowFactor = -1.0;
    };
    std::unordered_map<std::string, OrbitAssign> assignedOrbits_;
    std::vector<UiNode> nodes_;

    Rect promptRect_;
    Rect closeRect_;
    Rect forgetRect_;
    Rect inputRect_;
    Rect eyeRect_;
    Rect actionRect_;
    Rect coreRect_;

    std::unordered_map<uint64_t, PangoFontDescription*> fontCache_;

    const PangoFontDescription* getFontDesc(double size, bool bold);
    void ensureSurface(int w, int h);
    void drawRoundedRect(cairo_t* cr, double x, double y, double w, double h, double r);
    void prepareLayout(PangoLayout* layout, const std::string& text, double size, bool bold, double& outW, double& outH);
    void drawPreparedLayout(cairo_t* cr, PangoLayout* layout, double x, double y, double textW, const ColorRGBA& col, bool outline, int align);
    void drawText(cairo_t* cr, PangoLayout* layout, const std::string& text, double x, double y, double size,
                  const ColorRGBA& col, bool bold, bool outline, int align); // align: 0=left,1=center,2=right
};

} // namespace bh
