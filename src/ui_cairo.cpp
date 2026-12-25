#include "ui_cairo.hpp"

#include <algorithm>
#include <cmath>
#include <pango/pangocairo.h>

namespace bh {

namespace {

// Balanced astronomical orbital slots (angle in radians around tilted disk plane, radius scale)
// Every slot sits cleanly outside the black hole + accretion disk exclusion ellipse.
struct OrbitSlot {
    double angle;
    double radiusScale; // multiplier relative to exclusion semi-major axis
    double yBias;       // subtle height offset (scaled)
};

constexpr OrbitSlot kOuterSlots[10] = {
    { 3.68, 1.06, -18.0 }, // upper-left
    { 2.48, 1.08,  18.0 }, // lower-left
    { 0.42, 1.12,  14.0 }, // lower-right
    { 5.72, 1.10, -14.0 }, // upper-right
    { 4.38, 1.14, -26.0 }, // top-left
    { 5.06, 1.14, -24.0 }, // top-right
    { 1.08, 1.16,  24.0 }, // bottom-right
    { 1.88, 1.16,  26.0 }, // bottom-left-center
    { 3.04, 1.18,   0.0 }, // far left
    { 6.14, 1.18,  -4.0 }, // far right
};

uint32_t fnv1aHash(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

std::string makeMasked(size_t len) {
    std::string s;
    s.reserve(len * 3);
    for (size_t i = 0; i < len; i++) s += "•";
    return s;
}

size_t utf8CharCount(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) n++;
    }
    return n;
}

std::string truncateUtf8(const std::string& s, size_t maxChars) {
    size_t chars = 0;
    size_t i = 0;
    while (i < s.size()) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
            if (chars == maxChars) break;
            chars++;
        }
        i++;
    }
    if (i >= s.size()) return s;
    // Backtrack 3 codepoints for "..." if space allows
    size_t keep = (maxChars > 3) ? (maxChars - 3) : maxChars;
    size_t j = 0, c = 0;
    while (j < s.size()) {
        if ((static_cast<unsigned char>(s[j]) & 0xC0) != 0x80) {
            if (c == keep) break;
            c++;
        }
        j++;
    }
    return s.substr(0, j) + "...";
}

} // namespace

UiCairo::~UiCairo() {
    for (auto& kv : fontCache_) {
        if (kv.second) pango_font_description_free(kv.second);
    }
    fontCache_.clear();
    if (surface_) {
        cairo_surface_destroy(surface_);
        surface_ = nullptr;
    }
}

const PangoFontDescription* UiCairo::getFontDesc(double size, bool bold) {
    uint64_t szKey = static_cast<uint64_t>(std::llround(size * 100.0));
    uint64_t key = (szKey << 1) | (bold ? 1ull : 0ull);
    auto it = fontCache_.find(key);
    if (it != fontCache_.end()) return it->second;
    PangoFontDescription* fd = pango_font_description_new();
    pango_font_description_set_family(fd, "JetBrainsMono Nerd Font");
    pango_font_description_set_weight(fd, bold ? PANGO_WEIGHT_SEMIBOLD : PANGO_WEIGHT_NORMAL);
    pango_font_description_set_absolute_size(fd, size * PANGO_SCALE);
    fontCache_.emplace(key, fd);
    return fd;
}

void UiCairo::ensureSurface(int w, int h) {
    if (surface_ && physW_ == w && physH_ == h) return;
    if (surface_) cairo_surface_destroy(surface_);
    physW_ = std::max(1, w);
    physH_ = std::max(1, h);
    surface_ = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, physW_, physH_);
    surfaceCleared_ = false;
    hasPrevDirty_ = false;
    prevDirtyX_ = prevDirtyY_ = prevDirtyW_ = prevDirtyH_ = 0;
}

void UiCairo::syncNodes(const std::vector<WifiNet>& nets, double logicalW, double logicalH) {
    nodes_.clear();
    if (nets.empty()) return;
    double sy = logicalH / 1000.0;
    double minDim = std::min(logicalW, logicalH);
    // Exclusion ellipse framing the black hole + full diagonal accretion disk wings
    double baseRx = std::max(logicalW * 0.34, minDim * 0.60);

    // Sort deterministically by SSID only for initial slot assignment
    std::vector<WifiNet> sorted = nets;
    std::sort(sorted.begin(), sorted.end(), [](const WifiNet& a, const WifiNet& b) {
        if (a.ssid != b.ssid) return a.ssid < b.ssid;
        return a.band < b.band;
    });

    // Track already-used slots from previously assigned SSIDs so existing stars NEVER jump
    std::vector<bool> slotUsed(10, false);
    for (const auto& n : sorted) {
        auto it = assignedOrbits_.find(n.ssid);
        if (it != assignedOrbits_.end()) {
            slotUsed[it->second.slotIdx % 10] = true;
        }
    }

    size_t nextFreeSlot = 0;
    for (size_t i = 0; i < sorted.size(); i++) {
        UiNode u;
        u.net = sorted[i];
        auto it = assignedOrbits_.find(u.net.ssid);
        if (it == assignedOrbits_.end()) {
            uint32_t h = fnv1aHash(u.net.ssid);
            size_t preferred = static_cast<size_t>(h % 10u);
            size_t chosen = preferred;
            if (slotUsed[chosen]) {
                bool found = false;
                for (size_t k = 0; k < 10; k++) {
                    size_t cand = (preferred + k) % 10;
                    if (!slotUsed[cand]) {
                        chosen = cand;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    chosen = nextFreeSlot % 10;
                }
            }
            slotUsed[chosen] = true;
            nextFreeSlot = chosen + 1;

            const auto& sl = kOuterSlots[chosen];
            double angJitter = (static_cast<double>((h >> 4) & 0xFFu) / 255.0 - 0.5) * 0.14;
            double radJitter = 1.0 + (static_cast<double>((h >> 12) & 0xFFu) / 255.0) * 0.08;
            double ringLayer = 1.0 + static_cast<double>(i / 10) * 0.12;

            OrbitAssign oa;
            oa.slotIdx = chosen;
            oa.orbitRadiusX = baseRx * sl.radiusScale * radJitter * ringLayer;
            oa.orbitAngle0 = sl.angle + angJitter;
            double rRatio = std::max(0.85, oa.orbitRadiusX / std::max(1.0, baseRx));
            oa.orbitSpeed = 0.022 / std::pow(rRatio, 1.5);
            oa.orbitYBias = sl.yBias * sy;
            oa.pullFactor = u.net.inUse ? 1.0 : 0.0;
            oa.pullVel = 0.0;
            oa.glowFactor = u.net.inUse ? 1.0 : 0.0;
            it = assignedOrbits_.emplace(u.net.ssid, oa).first;
        } else {
            if (it->second.pullFactor < 0.0) {
                it->second.pullFactor = u.net.inUse ? 1.0 : 0.0;
                it->second.pullVel = 0.0;
            }
            if (it->second.glowFactor < 0.0) {
                it->second.glowFactor = u.net.inUse ? 1.0 : 0.0;
            }
        }

        u.orbitRadiusX = it->second.orbitRadiusX;
        u.orbitAngle0 = it->second.orbitAngle0;
        u.orbitSpeed = it->second.orbitSpeed;
        u.orbitYBias = it->second.orbitYBias;
        u.pullBlend = it->second.pullFactor;
        u.glowBlend = it->second.glowFactor;
        double dx = std::cos(u.orbitAngle0) * u.orbitRadiusX;
        double dy = std::sin(u.orbitAngle0) * u.orbitRadiusX * 0.56 + u.orbitYBias;
        u.relX = dx;
        u.relY = dy;
        nodes_.push_back(std::move(u));
    }
}

bool UiCairo::advancePull(double dt, const std::string& targetSsid, double targetPullGoal, bool targetGlowOn) {
    bool changed = false;
    double clDt = clampVal(dt, 0.0, 0.05);
    double subDt = clDt * 0.5;
    // Critically damped 2nd-order spring (zeta = 1.0, wn = 3.6 rad/s): zero initial jerk/snap
    constexpr double wn = 3.6;
    constexpr double w2 = wn * wn;
    constexpr double twoWn = 2.0 * wn;
    double glowAlpha = 1.0 - std::exp(-3.8 * clDt);

    for (auto& u : nodes_) {
        bool isTarget = (!targetSsid.empty() && u.net.ssid == targetSsid);
        double goalPull = isTarget ? clampVal(targetPullGoal, 0.0, 1.0) : 0.0;
        double goalGlow = (isTarget && targetGlowOn) ? 1.0 : 0.0;

        auto it = assignedOrbits_.find(u.net.ssid);
        double curPull = (it != assignedOrbits_.end() && it->second.pullFactor >= 0.0) ? it->second.pullFactor : u.pullBlend;
        double velPull = (it != assignedOrbits_.end()) ? it->second.pullVel : 0.0;
        double curGlow = (it != assignedOrbits_.end() && it->second.glowFactor >= 0.0) ? it->second.glowFactor : u.glowBlend;

        double nextPull = curPull;
        if (subDt > 0.0) {
            for (int s = 0; s < 2; s++) {
                double acc = w2 * (goalPull - nextPull) - twoWn * velPull;
                velPull += acc * subDt;
                nextPull += velPull * subDt;
            }
        }
        nextPull = clampVal(nextPull, 0.0, 1.0);
        if ((nextPull <= 0.0 && velPull < 0.0) || (nextPull >= 1.0 && velPull > 0.0)) {
            velPull = 0.0;
        }
        if (std::fabs(goalPull - nextPull) < 0.0012 && std::fabs(velPull) < 0.004) {
            nextPull = goalPull;
            velPull = 0.0;
        }

        double nextGlow = curGlow + (goalGlow - curGlow) * glowAlpha;
        if (std::fabs(goalGlow - nextGlow) < 0.002) nextGlow = goalGlow;

        if (std::fabs(nextPull - curPull) > 1e-4 || std::fabs(nextGlow - curGlow) > 1e-4 || std::fabs(velPull) > 1e-3) {
            changed = true;
        }
        u.pullBlend = nextPull;
        u.glowBlend = nextGlow;
        if (it != assignedOrbits_.end()) {
            it->second.pullFactor = nextPull;
            it->second.pullVel = velPull;
            it->second.glowFactor = nextGlow;
        }
    }
    return changed;
}

void UiCairo::computeNodePos(
    const UiNode& u,
    double logicalW, double logicalH,
    double surfOffsetX, double surfOffsetY,
    double bhZoom, double bhTilt, double bhTime,
    double& outX, double& outY
) const {
    double cx = logicalW * 0.5 + surfOffsetX;
    double cy = logicalH * 0.5 - 12.0 + surfOffsetY;
    double zoom = std::max(0.015, bhZoom);
    double minDim = std::min(logicalW, logicalH);

    // Smooth Keplerian orbit with prograde tidal spiral sweep as star is captured
    double p = clampVal(u.pullBlend, 0.0, 1.0);
    double ang = u.orbitAngle0 + bhTime * u.orbitSpeed + 0.16 * p * p;

    double lx = std::cos(ang) * u.orbitRadiusX * zoom;
    double ly = std::sin(ang) * u.orbitRadiusX * 0.56 * zoom + u.orbitYBias * zoom;

    double exclRx = std::max(logicalW * 0.34, minDim * 0.60) * zoom;
    double exclRy = (minDim * 0.28) * zoom;
    double minFactor = 1.06 - 0.44 * p;
    double orbScale = 1.0 - 0.40 * p;
    lx *= orbScale;
    ly *= orbScale;
    double eNorm = std::hypot(lx / std::max(1.0, exclRx), ly / std::max(1.0, exclRy));
    if (eNorm < minFactor) {
        double push = minFactor / std::max(0.05, eNorm);
        lx *= push;
        ly *= push;
    } else if (p > 0.001 && eNorm > 0.68) {
        double softCap = eNorm + (0.68 - eNorm) * p;
        double pull = softCap / eNorm;
        lx *= pull;
        ly *= pull;
    }

    // Rotate cleanly with the shader's effective diagonal disk tilt (bhTilt + 0.175 rad)
    double effectiveTilt = bhTilt + 0.175;
    double ca = std::cos(-effectiveTilt);
    double sa = std::sin(-effectiveTilt);
    double rx = lx * ca - ly * sa;
    double ry = lx * sa + ly * ca;

    // Strictly preserve true Keplerian orbit relative to the black hole; never clamp or squeeze against screen edges
    outX = cx + rx;
    outY = cy + ry;
}

bool UiCairo::getConnectedScreenPos(
    double logicalW, double logicalH,
    double surfOffsetX, double surfOffsetY,
    double bhZoom, double bhTilt, double bhTime,
    double& outX, double& outY
) const {
    for (const auto& u : nodes_) {
        if (u.net.inUse) {
            computeNodePos(u, logicalW, logicalH, surfOffsetX, surfOffsetY, bhZoom, bhTilt, bhTime, outX, outY);
            return true;
        }
    }
    return false;
}

bool UiCairo::getStarScreenPos(
    const std::string& ssid,
    double logicalW, double logicalH,
    double surfOffsetX, double surfOffsetY,
    double bhZoom, double bhTilt, double bhTime,
    double& outX, double& outY
) const {
    for (const auto& u : nodes_) {
        if (u.net.ssid == ssid) {
            computeNodePos(u, logicalW, logicalH, surfOffsetX, surfOffsetY, bhZoom, bhTilt, bhTime, outX, outY);
            return true;
        }
    }
    return false;
}

void UiCairo::drawRoundedRect(cairo_t* cr, double x, double y, double w, double h, double r) {
    r = std::min(r, std::min(w, h) * 0.5);
    cairo_new_sub_path(cr);
    cairo_arc(cr, x + w - r, y + r, r, -M_PI * 0.5, 0.0);
    cairo_arc(cr, x + w - r, y + h - r, r, 0.0, M_PI * 0.5);
    cairo_arc(cr, x + r, y + h - r, r, M_PI * 0.5, M_PI);
    cairo_arc(cr, x + r, y + r, r, M_PI, M_PI * 1.5);
    cairo_close_path(cr);
}

void UiCairo::prepareLayout(PangoLayout* layout, const std::string& text, double size, bool bold, double& outW, double& outH) {
    pango_layout_set_font_description(layout, getFontDesc(size, bold));
    pango_layout_set_text(layout, text.c_str(), static_cast<int>(text.size()));
    PangoRectangle ink {}, log {};
    pango_layout_get_pixel_extents(layout, &ink, &log);
    outW = static_cast<double>(log.width);
    outH = static_cast<double>(log.height);
}

void UiCairo::drawPreparedLayout(cairo_t* cr, PangoLayout* layout, double x, double y, double textW,
                                 const ColorRGBA& col, bool outline, int align) {
    double tx = x;
    if (align == 1) tx = x - textW * 0.5;
    else if (align == 2) tx = x - textW;

    cairo_save(cr);
    if (outline) {
        // Soft 5-tap dark shadow halo for razor-sharp borderless legibility
        static constexpr double kOffs[5][3] = {
            {-1.3, -1.3, 0.34}, {1.3, -1.3, 0.34},
            {-1.3,  1.3, 0.38}, {1.3,  1.3, 0.38},
            { 0.0,  1.1, 0.52}
        };
        for (const auto& d : kOffs) {
            cairo_set_source_rgba(cr, 0.0, 0.0, 0.0, d[2] * col.a);
            cairo_move_to(cr, tx + d[0], y + d[1]);
            pango_cairo_show_layout(cr, layout);
        }
    }
    cairo_set_source_rgba(cr, col.r, col.g, col.b, col.a);
    cairo_move_to(cr, tx, y);
    pango_cairo_show_layout(cr, layout);
    cairo_restore(cr);
}

void UiCairo::drawText(cairo_t* cr, PangoLayout* layout, const std::string& text, double x, double y, double size,
                       const ColorRGBA& col, bool bold, bool outline, int align) {
    if (text.empty()) return;
    double tw = 0.0, th = 0.0;
    prepareLayout(layout, text, size, bold, tw, th);
    drawPreparedLayout(cr, layout, x, y, tw, col, outline, align);
}

void UiCairo::render(const UiState& st, const WallustPalette& pal) {
    ensureSurface(st.physW, st.physH);
    cairo_t* cr = cairo_create(surface_);
    PangoLayout* layout = pango_cairo_create_layout(cr);
    PangoLayout* subLayout = pango_cairo_create_layout(cr);

    cairo_save(cr);
    cairo_set_operator(cr, CAIRO_OPERATOR_CLEAR);
    if (hasPrevDirty_) {
        cairo_rectangle(cr, prevDirtyX_, prevDirtyY_, prevDirtyW_, prevDirtyH_);
        cairo_fill(cr);
    } else if (surfaceCleared_) {
        // Nothing drawn previously, surface is already transparent
    } else {
        cairo_paint(cr);
        surfaceCleared_ = true;
    }
    cairo_restore(cr);
    cairo_set_operator(cr, CAIRO_OPERATOR_OVER);

    double sx = static_cast<double>(physW_) / std::max(1.0, st.logicalW);
    double sy = static_cast<double>(physH_) / std::max(1.0, st.logicalH);
    cairo_scale(cr, sx, sy);

    bool curHasDirty = false;
    double curMinX = 0.0, curMinY = 0.0, curMaxX = 0.0, curMaxY = 0.0;
    auto markLogicalDirty = [&](double x0, double y0, double x1, double y1) {
        if (x1 <= x0 || y1 <= y0) return;
        if (!curHasDirty) {
            curMinX = x0; curMinY = y0; curMaxX = x1; curMaxY = y1;
            curHasDirty = true;
        } else {
            curMinX = std::min(curMinX, x0);
            curMinY = std::min(curMinY, y0);
            curMaxX = std::max(curMaxX, x1);
            curMaxY = std::max(curMaxY, y1);
        }
    };

    const ColorRGBA fg = pal.color("foreground", "#F2EFE8", 1.0f);
    const ColorRGBA bg = pal.color("background", "#06050E", 1.0f);
    const ColorRGBA pri = pal.color("primary", "#D6B782", 1.0f);
    const ColorRGBA col8 = pal.color("color8", "#2B2942", 1.0f);

    double cx = st.logicalW * 0.5;
    double cy = st.logicalH * 0.5 - 12.0;
    double bhCx = cx + st.surfOffsetX;
    double bhCy = cy + st.surfOffsetY;
    double bhW = std::min(st.logicalW * 0.65, 1040.0) * std::max(0.05, st.bhZoom);

    // Event horizon click region for rescan
    double coreSz = std::round(bhW * 0.21);
    coreRect_ = {
        bhCx - coreSz * 0.5,
        bhCy - coreSz * 0.5,
        coreSz,
        coreSz
    };

    // Astronomical pinpoint stars — ZERO X-flares, ZERO vector connector lines!
    // (The Roche-lobe tidal dust/gas wisp is rendered directly in the GPU GLSL shader
    // so it matches the volumetric accretion disk turbulence seamlessly at 60 FPS.)
    for (size_t i = 0; i < nodes_.size(); i++) {
        auto& u = nodes_[i];
        double nx = 0.0, ny = 0.0;
        computeNodePos(u, st.logicalW, st.logicalH, st.surfOffsetX, st.surfOffsetY, st.bhZoom, st.bhTilt, st.bhTime, nx, ny);
        u.screenX = nx;
        u.screenY = ny;

        if (nx < -260.0 || nx > st.logicalW + 260.0 || ny < -180.0 || ny > st.logicalH + 180.0) {
            u.hitX = 0.0;
            u.hitY = 0.0;
            u.hitW = 0.0;
            u.hitH = 0.0;
            continue;
        }

        bool isHovered = (static_cast<int>(i) == st.hoveredNode);
        bool isSelected = (!st.promptMode.empty() && st.selectedSsid == u.net.ssid);
        bool showRing = isHovered || isSelected;
        bool showPill = isHovered && !isSelected;

        double sigNorm = clampVal(static_cast<double>(u.net.signal) / 100.0, 0.20, 1.0);
        double g = clampVal(u.glowBlend, 0.0, 1.0);
        double stretchMix = std::max(g, clampVal(u.pullBlend, 0.0, 1.0));
        // Steady starlight without distracting rhythmic pulse, smoothly warming during tidal capture
        double baseLum = 0.50 + sigNorm * 0.46;
        double lum = baseLum + (1.0 - baseLum) * g;
        if (showRing) lum = std::min(1.0, lum * 1.18);

        double zoomScale = clampVal(st.bhZoom, 0.35, 1.85);
        double baseHaloR = 13.0 + sigNorm * 10.5;
        double haloR = (baseHaloR + (30.0 - baseHaloR) * g) * (showRing ? 1.20 : 1.0) * zoomScale;

        // Harvard spectral star color smoothly blending into heated tidal gold during capture
        double hR = 0.78, hG = 0.87, hB = 0.99;
        if (sigNorm < 0.45) {
            hR = 0.98; hG = 0.78; hB = 0.58; // cooler K/M giant
        } else if (sigNorm < 0.72) {
            hR = 0.98; hG = 0.93; hB = 0.79; // solar G/F champagne
        }
        hR += (0.99 - hR) * g;
        hG += (0.85 - hG) * g;
        hB += (0.56 - hB) * g;

        cairo_save(cr);
        cairo_translate(cr, nx, ny);

        cairo_save(cr);
        if (stretchMix > 0.005) {
            double toBh = std::atan2(bhCy - ny, bhCx - nx);
            cairo_rotate(cr, toBh);
            cairo_scale(cr, 1.0 + 0.26 * stretchMix, 1.0 - 0.14 * stretchMix);
        }
        cairo_pattern_t* outer = cairo_pattern_create_radial(0, 0, 0.0, 0, 0, haloR);
        cairo_pattern_add_color_stop_rgba(outer, 0.0, 1.0, 0.99, 0.95, 0.90 * lum);
        cairo_pattern_add_color_stop_rgba(outer, 0.14, hR, hG, hB, 0.54 * lum);
        cairo_pattern_add_color_stop_rgba(outer, 0.38, hR, hG * 0.92, hB, 0.15 * lum);
        cairo_pattern_add_color_stop_rgba(outer, 0.70, 0.28 + 0.24 * g, 0.36 + 0.08 * g, 0.68 - 0.36 * g, 0.035 * lum);
        cairo_pattern_add_color_stop_rgba(outer, 1.0, pri.r, pri.g, pri.b, 0.0);
        cairo_new_path(cr);
        cairo_arc(cr, 0, 0, haloR, 0, M_PI * 2.0);
        cairo_set_source(cr, outer);
        cairo_fill(cr);
        cairo_pattern_destroy(outer);
        cairo_restore(cr);

        double baseSpike = 7.0 + sigNorm * 5.0;
        double spikeSpan = (baseSpike + (15.0 - baseSpike) * g) * zoomScale;
        double baseSpikeA = 0.14 + sigNorm * 0.12;
        double spikeA = (baseSpikeA + (0.34 - baseSpikeA) * g) * lum;
        for (int s = 0; s < 2; s++) {
            double ang = (s == 0) ? 0.38 : (0.38 + M_PI * 0.5);
            double dx = std::cos(ang) * spikeSpan;
            double dy = std::sin(ang) * spikeSpan;
            cairo_pattern_t* sp = cairo_pattern_create_linear(-dx, -dy, dx, dy);
            cairo_pattern_add_color_stop_rgba(sp, 0.0, hR, hG, hB, 0.0);
            cairo_pattern_add_color_stop_rgba(sp, 0.5, 1.0, 0.98, 0.94, spikeA);
            cairo_pattern_add_color_stop_rgba(sp, 1.0, hR, hG, hB, 0.0);
            cairo_new_path(cr);
            cairo_move_to(cr, -dx, -dy);
            cairo_line_to(cr, dx, dy);
            cairo_set_line_width(cr, 0.55 + 0.20 * g);
            cairo_set_source(cr, sp);
            cairo_stroke(cr);
            cairo_pattern_destroy(sp);
        }

        if (showRing) {
            double airyR = (8.0 + 1.5 * g) * zoomScale;
            cairo_new_path(cr);
            cairo_arc(cr, 0, 0, airyR, 0, M_PI * 2.0);
            cairo_set_line_width(cr, 0.7);
            cairo_set_source_rgba(cr, hR, hG, hB, 0.24);
            cairo_stroke(cr);
        }

        double baseCore = 1.5 + sigNorm * 1.4;
        double coreR = (baseCore + (4.2 - baseCore) * g) * (showRing ? 1.15 : 1.0);
        cairo_pattern_t* core = cairo_pattern_create_radial(0, 0, 0.0, 0, 0, coreR * 1.45);
        cairo_pattern_add_color_stop_rgba(core, 0.0, 1.0, 1.0, 0.99, 1.0);
        cairo_pattern_add_color_stop_rgba(core, 0.55, hR, hG, hB, 0.92 * lum);
        cairo_pattern_add_color_stop_rgba(core, 1.0, fg.r, fg.g, fg.b, 0.0);
        cairo_new_path(cr);
        cairo_arc(cr, 0, 0, coreR * 1.45, 0, M_PI * 2.0);
        cairo_set_source(cr, core);
        cairo_fill(cr);
        cairo_pattern_destroy(core);

        double pillW = 0.0;
        double pillH = 0.0;
        double labelY = (13.0 + 4.0 * g) * zoomScale;
        if (!isSelected) {
            std::string titleLine = u.net.ssid;
            bool boldTitle = showPill || (g > 0.5);
            double titleSize = (g > 0.5) ? 12.2 : 11.4;
            double subSize = 9.8;
            double tw = 0, th = 0, sw = 0, sh = 0;
            prepareLayout(subLayout, u.net.subtitle, subSize, false, sw, sh);
            prepareLayout(layout, titleLine, titleSize, boldTitle, tw, th);
            pillW = std::max(tw, sw) + (showPill ? 18.0 : 8.0);
            pillH = th + sh + 2.0 + (showPill ? 10.0 : 2.0);

            if (showPill) {
                drawRoundedRect(cr, -pillW * 0.5, labelY, pillW, pillH, 6.0);
                cairo_set_source_rgba(cr, bg.r, bg.g, bg.b, 0.78);
                cairo_fill_preserve(cr);
                cairo_set_source_rgba(cr, fg.r, fg.g, fg.b, 0.24 + 0.10 * g);
                cairo_set_line_width(cr, 0.8);
                cairo_stroke(cr);
            }

            double ty = labelY + (pillH - (th + sh + 2.0)) * 0.5;
            ColorRGBA titleCol = fg;
            float baseTitleA = showPill ? 0.95f : static_cast<float>(0.68 + sigNorm * 0.24);
            titleCol.a = baseTitleA + (0.96f - baseTitleA) * static_cast<float>(g);
            drawPreparedLayout(cr, layout, 0.0, ty, tw, titleCol, true, 1);

            ColorRGBA subCol = fg;
            float baseSubA = showPill ? 0.72f : static_cast<float>(0.46 + sigNorm * 0.20);
            subCol.a = baseSubA + (0.72f - baseSubA) * static_cast<float>(g);
            drawPreparedLayout(cr, subLayout, 0.0, ty + th + 2.0, sw, subCol, true, 1);
        }
        cairo_restore(cr);

        double maxRad = std::max({haloR * (1.0 + 0.26 * stretchMix), spikeSpan + 4.0, pillW * 0.5 + 8.0});
        markLogicalDirty(nx - maxRad - 4.0, ny - maxRad - 4.0, nx + maxRad + 4.0, ny + std::max(maxRad, labelY + pillH + 6.0) + 4.0);

        double hitW = std::max(68.0, pillW);
        double hitH = isSelected ? 40.0 : (labelY + pillH + 20.0);
        u.hitX = nx - hitW * 0.5;
        u.hitY = ny - 20.0;
        u.hitW = hitW;
        u.hitH = hitH;
    }

    promptRect_ = {};
    closeRect_ = {};
    forgetRect_ = {};
    inputRect_ = {};
    eyeRect_ = {};
    actionRect_ = {};

    if (!st.promptMode.empty() && !st.selectedSsid.empty()) {
        double pw = 336.0;
        double ph = 84.0;
        double px = cx - pw * 0.5;
        double py = std::round(cy + 168.0);
        const UiNode* anchor = nullptr;
        for (const auto& u : nodes_) {
            if (u.net.ssid == st.selectedSsid) {
                anchor = &u;
                break;
            }
        }
        bool attached = (anchor != nullptr);
        bool placeBelow = true;
        double anchorX = cx, anchorY = cy;
        double tipX = cx;
        const double notchHalf = 7.0;
        const double notchH = 7.0;
        const double starGap = 20.0;
        const double edgePad = 16.0;
        const double bottomReserve = st.statusMsg.empty() ? 16.0 : 60.0;
        if (attached) {
            anchorX = clampVal(anchor->screenX, 0.0, st.logicalW);
            anchorY = clampVal(anchor->screenY, 0.0, st.logicalH);
            px = std::round(clampVal(anchorX - pw * 0.5, edgePad, std::max(edgePad, st.logicalW - pw - edgePad)));
            if (anchorY + starGap + ph <= st.logicalH - bottomReserve) {
                py = std::round(anchorY + starGap);
                placeBelow = true;
            } else {
                py = std::round(clampVal(anchorY - starGap - ph, edgePad, std::max(edgePad, st.logicalH - ph - bottomReserve)));
                placeBelow = false;
            }
            tipX = clampVal(anchorX, px + 22.0, px + pw - 22.0);
        }
        promptRect_ = {px, py, pw, ph};
        double dirtyMinX = std::min(px, attached ? anchorX : px) - 8.0;
        double dirtyMaxX = std::max(px + pw, attached ? anchorX : (px + pw)) + 8.0;
        double dirtyMinY = std::min(py - (attached && placeBelow ? notchH : 0.0), attached ? anchorY : py) - 8.0;
        double dirtyMaxY = std::max(py + ph + (attached && !placeBelow ? notchH : 0.0), attached ? anchorY : (py + ph)) + 8.0;
        markLogicalDirty(dirtyMinX, dirtyMinY, dirtyMaxX, dirtyMaxY);

        if (attached) {
            // Subtle leader line bridging star halo edge to pointer notch tip
            double tipY = placeBelow ? (py - notchH) : (py + ph + notchH);
            double dx = anchorX - tipX;
            double dy = anchorY - tipY;
            double dist = std::hypot(dx, dy);
            if (dist > 10.0) {
                double endGap = 8.0;
                double ex = anchorX - (dx / dist) * endGap;
                double ey = anchorY - (dy / dist) * endGap;
                cairo_pattern_t* lp = cairo_pattern_create_linear(tipX, tipY, ex, ey);
                cairo_pattern_add_color_stop_rgba(lp, 0.0, pri.r, pri.g, pri.b, 0.44);
                cairo_pattern_add_color_stop_rgba(lp, 1.0, pri.r, pri.g, pri.b, 0.14);
                cairo_new_path(cr);
                cairo_move_to(cr, tipX, tipY);
                cairo_line_to(cr, ex, ey);
                cairo_set_line_width(cr, 0.9);
                cairo_set_source(cr, lp);
                cairo_stroke(cr);
                cairo_pattern_destroy(lp);
            }

            // Unified rounded-rect + pointer notch outline so border never cuts across notch base
            const double r = 11.0;
            cairo_new_path(cr);
            cairo_move_to(cr, px + r, py);
            if (placeBelow) {
                cairo_line_to(cr, tipX - notchHalf, py);
                cairo_line_to(cr, tipX, py - notchH);
                cairo_line_to(cr, tipX + notchHalf, py);
            }
            cairo_arc(cr, px + pw - r, py + r, r, -M_PI * 0.5, 0.0);
            cairo_arc(cr, px + pw - r, py + ph - r, r, 0.0, M_PI * 0.5);
            if (!placeBelow) {
                cairo_line_to(cr, tipX + notchHalf, py + ph);
                cairo_line_to(cr, tipX, py + ph + notchH);
                cairo_line_to(cr, tipX - notchHalf, py + ph);
            }
            cairo_arc(cr, px + r, py + ph - r, r, M_PI * 0.5, M_PI);
            cairo_arc(cr, px + r, py + r, r, M_PI, M_PI * 1.5);
            cairo_close_path(cr);
        } else {
            drawRoundedRect(cr, px, py, pw, ph, 11.0);
        }
        cairo_set_source_rgba(cr, bg.r, bg.g, bg.b, 0.93);
        cairo_fill_preserve(cr);
        cairo_set_source_rgba(cr, pri.r, pri.g, pri.b, 0.44);
        cairo_set_line_width(cr, 0.9);
        cairo_stroke(cr);

        std::string icon = (st.promptMode == "connected") ? "󰤨" : "󰌾";
        drawText(cr, layout, icon, px + 14.0, py + 12.0, 13.0, fg, false, false, 0);
        std::string ssidDraw = truncateUtf8(st.selectedNet.ssid, st.selectedNet.saved ? 20 : 25);
        drawText(cr, layout, ssidDraw, px + 36.0, py + 12.0, 12.0, fg, true, false, 0);

        if (st.selectedNet.saved) {
            double fw = 54.0, fh = 19.0;
            double fx = px + pw - 86.0, fy = py + 9.5;
            forgetRect_ = {fx, fy, fw, fh};
            drawRoundedRect(cr, fx, fy, fw, fh, 5.5);
            if (st.hoverForget) cairo_set_source_rgba(cr, 0.898, 0.451, 0.451, 0.28);
            else cairo_set_source_rgba(cr, col8.r, col8.g, col8.b, 0.45);
            cairo_fill_preserve(cr);
            cairo_set_source_rgba(cr, st.hoverForget ? 0.96 : pri.r, st.hoverForget ? 0.56 : pri.g, st.hoverForget ? 0.56 : pri.b, 0.46);
            cairo_set_line_width(cr, 0.7);
            cairo_stroke(cr);
            ColorRGBA fCol = st.hoverForget ? ColorRGBA{1.0f, 0.72f, 0.72f, 1.0f} : fg;
            if (!st.hoverForget) fCol.a = 0.78f;
            drawText(cr, layout, "Forget", fx + fw * 0.5, fy + 4.0, 9.2, fCol, false, false, 1);
        }

        closeRect_ = {px + pw - 28.0, py + 8.0, 22.0, 22.0};
        ColorRGBA dimFg = fg; dimFg.a = 0.65f;
        drawText(cr, layout, "✕", px + pw - 14.0, py + 13.0, 11.0, dimFg, false, false, 2);

        if (st.promptMode == "password") {
            double ix = px + 12.0, iy = py + 41.0, iw = 232.0, ih = 30.0;
            inputRect_ = {ix, iy, iw, ih};
            drawRoundedRect(cr, ix, iy, iw, ih, 7.0);
            cairo_set_source_rgba(cr, col8.r, col8.g, col8.b, 0.46);
            cairo_fill_preserve(cr);
            cairo_set_source_rgba(cr, fg.r, fg.g, fg.b, 0.52);
            cairo_set_line_width(cr, 0.9);
            cairo_stroke(cr);

            cairo_save(cr);
            cairo_rectangle(cr, ix + 8.0, iy + 2.0, iw - 34.0, ih - 4.0);
            cairo_clip(cr);
            if (st.passwordText.empty()) {
                ColorRGBA phCol = fg; phCol.a = 0.40f;
                drawText(cr, layout, "Password WiFi...", ix + 9.0, iy + 9.0, 10.0, phCol, false, false, 0);
                if (st.caretVisible) {
                    cairo_set_source_rgba(cr, fg.r, fg.g, fg.b, 0.85);
                    cairo_rectangle(cr, ix + 9.0, iy + 8.0, 1.2, 14.0);
                    cairo_fill(cr);
                }
            } else {
                std::string shown = st.showPassword ? st.passwordText : makeMasked(utf8CharCount(st.passwordText));
                double tw = 0, th = 0;
                prepareLayout(layout, shown, 11.0, false, tw, th);
                double scroll = std::max(0.0, tw - (iw - 40.0));
                drawPreparedLayout(cr, layout, ix + 9.0 - scroll, iy + 8.0, tw, fg, false, 0);
                if (st.caretVisible) {
                    cairo_set_source_rgba(cr, fg.r, fg.g, fg.b, 0.85);
                    cairo_rectangle(cr, ix + 10.0 + tw - scroll, iy + 8.0, 1.2, 14.0);
                    cairo_fill(cr);
                }
            }
            cairo_restore(cr);

            eyeRect_ = {ix + iw - 28.0, iy, 28.0, ih};
            ColorRGBA eyeCol = fg; eyeCol.a = 0.72f;
            drawText(cr, layout, st.showPassword ? "󰈈" : "󰈉", ix + iw - 14.0, iy + 8.0, 12.0, eyeCol, false, false, 1);

            double ax = ix + iw + 6.0, ay = iy, aw = 74.0, ah = 30.0;
            actionRect_ = {ax, ay, aw, ah};
            drawRoundedRect(cr, ax, ay, aw, ah, 7.0);
            ColorRGBA btnBg = st.hoverAction ? fg : pri;
            cairo_set_source_rgba(cr, btnBg.r, btnBg.g, btnBg.b, 1.0);
            cairo_fill(cr);
            drawText(cr, layout, st.busy ? "..." : "Connect", ax + aw * 0.5, ay + 9.0, 10.0, bg, true, false, 1);
        } else {
            ColorRGBA infoCol = fg; infoCol.a = 0.72f;
            std::string info = "Sinyal " + std::to_string(st.selectedNet.signal) + "% · " + st.selectedNet.security;
            drawText(cr, layout, info, px + 14.0, py + 49.0, 10.0, infoCol, false, false, 0);

            double aw = 88.0, ah = 28.0;
            double ax = px + pw - aw - 12.0, ay = py + 42.0;
            actionRect_ = {ax, ay, aw, ah};
            drawRoundedRect(cr, ax, ay, aw, ah, 7.0);
            if (st.hoverAction) cairo_set_source_rgba(cr, fg.r, fg.g, fg.b, 0.22);
            else cairo_set_source_rgba(cr, col8.r, col8.g, col8.b, 0.65);
            cairo_fill_preserve(cr);
            cairo_set_source_rgba(cr, pri.r, pri.g, pri.b, 0.52);
            cairo_set_line_width(cr, 0.9);
            cairo_stroke(cr);
            drawText(cr, layout, st.busy ? "..." : "Disconnect", ax + aw * 0.5, ay + 8.0, 10.0, fg, true, false, 1);
        }
    }

    if (!st.statusMsg.empty()) {
        double tw = 0, th = 0;
        prepareLayout(layout, st.statusMsg, 10.0, false, tw, th);
        double boxW = std::min(480.0, tw + 24.0);
        double boxH = th + 12.0;
        double bx = cx - boxW * 0.5;
        double by = st.logicalH - 28.0 - boxH;
        markLogicalDirty(bx - 6.0, by - 6.0, bx + boxW + 6.0, by + boxH + 6.0);
        drawRoundedRect(cr, bx, by, boxW, boxH, 8.0);
        cairo_set_source_rgba(cr, bg.r, bg.g, bg.b, 0.90);
        cairo_fill_preserve(cr);
        if (st.statusError) cairo_set_source_rgba(cr, 0.898, 0.451, 0.451, 1.0);
        else cairo_set_source_rgba(cr, pri.r, pri.g, pri.b, 0.45);
        cairo_set_line_width(cr, 1.0);
        cairo_stroke(cr);

        ColorRGBA txtCol = st.statusError ? ColorRGBA{1.0f, 0.62f, 0.62f, 1.0f} : fg;
        cairo_save(cr);
        cairo_rectangle(cr, bx + 8.0, by, boxW - 16.0, boxH);
        cairo_clip(cr);
        drawPreparedLayout(cr, layout, cx, by + (boxH - th) * 0.5, tw, txtCol, false, 1);
        cairo_restore(cr);
    }

    g_object_unref(subLayout);
    g_object_unref(layout);
    cairo_destroy(cr);
    cairo_surface_flush(surface_);

    int curPx0 = 0, curPy0 = 0, curPxW = 0, curPxH = 0;
    bool curPxValid = false;
    if (curHasDirty) {
        int x0 = clampVal(static_cast<int>(std::floor(curMinX * sx)), 0, physW_);
        int y0 = clampVal(static_cast<int>(std::floor(curMinY * sy)), 0, physH_);
        int x1 = clampVal(static_cast<int>(std::ceil(curMaxX * sx)), 0, physW_);
        int y1 = clampVal(static_cast<int>(std::ceil(curMaxY * sy)), 0, physH_);
        if (x1 > x0 && y1 > y0) {
            curPx0 = x0;
            curPy0 = y0;
            curPxW = x1 - x0;
            curPxH = y1 - y0;
            curPxValid = true;
        }
    }

    if (hasPrevDirty_ && curPxValid) {
        int ux0 = std::min(prevDirtyX_, curPx0);
        int uy0 = std::min(prevDirtyY_, curPy0);
        int ux1 = std::max(prevDirtyX_ + prevDirtyW_, curPx0 + curPxW);
        int uy1 = std::max(prevDirtyY_ + prevDirtyH_, curPy0 + curPxH);
        dirtyX_ = ux0; dirtyY_ = uy0; dirtyW_ = ux1 - ux0; dirtyH_ = uy1 - uy0;
        hasDirtyRect_ = true;
    } else if (hasPrevDirty_) {
        dirtyX_ = prevDirtyX_; dirtyY_ = prevDirtyY_; dirtyW_ = prevDirtyW_; dirtyH_ = prevDirtyH_;
        hasDirtyRect_ = true;
    } else if (curPxValid) {
        dirtyX_ = curPx0; dirtyY_ = curPy0; dirtyW_ = curPxW; dirtyH_ = curPxH;
        hasDirtyRect_ = true;
    } else {
        dirtyX_ = dirtyY_ = dirtyW_ = dirtyH_ = 0;
        hasDirtyRect_ = false;
    }

    hasPrevDirty_ = curPxValid;
    prevDirtyX_ = curPx0; prevDirtyY_ = curPy0; prevDirtyW_ = curPxW; prevDirtyH_ = curPxH;
}

HitResult UiCairo::hitTest(double lx, double ly, const UiState& st) const {
    if (!st.promptMode.empty() && promptRect_.contains(lx, ly)) {
        if (closeRect_.contains(lx, ly)) return {HitKind::PromptClose, -1};
        if (st.selectedNet.saved && forgetRect_.contains(lx, ly)) return {HitKind::PromptForget, -1};
        if (st.promptMode == "password" && eyeRect_.contains(lx, ly)) return {HitKind::PromptEye, -1};
        if (st.promptMode == "password" && inputRect_.contains(lx, ly)) return {HitKind::PromptInput, -1};
        if (actionRect_.contains(lx, ly)) return {HitKind::PromptAction, -1};
        return {HitKind::PromptBg, -1};
    }

    for (int i = static_cast<int>(nodes_.size()) - 1; i >= 0; i--) {
        const auto& u = nodes_[i];
        if (lx >= u.hitX && lx <= u.hitX + u.hitW && ly >= u.hitY && ly <= u.hitY + u.hitH) {
            return {HitKind::Node, i};
        }
    }

    if (coreRect_.contains(lx, ly)) {
        return {HitKind::CoreRescan, -1};
    }
    return {HitKind::None, -1};
}

} // namespace bh
