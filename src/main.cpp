#include "app.hpp"
#include "renderer.hpp"
#include "ui_cairo.hpp"
#include "wallust.hpp"

#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
bh::App* g_app = nullptr;

void handleTerm(int) {
    if (g_app) g_app->requestImmediateQuit();
}

void handleUsr1(int) {
    if (g_app) g_app->requestSmoothClose();
}

bool parseFloatArg(const char* flag, const char* raw, float& out) {
    if (!raw || !raw[0]) {
        std::fprintf(stderr, "[bin-idris] Invalid numeric value for %s\n", flag);
        return false;
    }
    errno = 0;
    char* endp = nullptr;
    float v = std::strtof(raw, &endp);
    if (endp == raw || *endp != '\0' || errno == ERANGE || !std::isfinite(v)) {
        std::fprintf(stderr, "[bin-idris] Invalid numeric value '%s' for %s\n", raw, flag);
        return false;
    }
    out = v;
    return true;
}

void printUsage(const char* argv0) {
    std::printf(
        "Usage: %s [OPTIONS]\n\n"
        "Options:\n"
        "  --mode <wifi|surf|surf-pin>    Overlay mode (default: wifi, or BH_MODE env)\n"
        "  --render-preview <out.png>     Render an offscreen preview PNG and exit\n"
        "  --preview-time <sec>           Simulation time for offscreen preview (default: 3.2)\n"
        "  --preview-zoom <factor>        Camera zoom for offscreen preview (default: 1.0)\n"
        "  --conn-start <0..1.05>         Tidal plasma stream tail progress (default: 0.0)\n"
        "  --conn-end <0..1.05>           Tidal plasma stream head progress (default: 1.05)\n"
        "  --render-scale <0.35..1.0>     Internal ray-march scale (default: 0.60 live, 1.0 preview; or BH_RENDER_SCALE env)\n"
        "  -h, --help                     Show this help message\n",
        argv0
    );
}
} // namespace

int main(int argc, char** argv) {
    std::string modeStr = "wifi";
    std::string previewOut;
    float previewTime = 3.2f;
    float previewZoom = 1.0f;
    float connStart = 0.0f;
    float connEnd = 1.05f;
    bool renderScaleSet = false;
    float renderScale = 0.60f;
    if (const char* envMode = std::getenv("BH_MODE"); envMode && envMode[0]) {
        modeStr = envMode;
    }
    if (const char* envScale = std::getenv("BH_RENDER_SCALE"); envScale && envScale[0]) {
        if (parseFloatArg("BH_RENDER_SCALE", envScale, renderScale)) {
            renderScale = bh::clampVal(renderScale, 0.35f, 1.0f);
            renderScaleSet = true;
        } else {
            return 1;
        }
    }
    for (int i = 1; i < argc; i++) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
            printUsage(argv[0]);
            return 0;
        } else if (std::strcmp(arg, "--mode") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --mode\n");
                return 1;
            }
            modeStr = argv[++i];
        } else if (std::strcmp(arg, "--render-preview") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing output path for --render-preview\n");
                return 1;
            }
            previewOut = argv[++i];
        } else if (std::strcmp(arg, "--preview-time") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --preview-time\n");
                return 1;
            }
            if (!parseFloatArg("--preview-time", argv[++i], previewTime)) return 1;
        } else if (std::strcmp(arg, "--preview-zoom") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --preview-zoom\n");
                return 1;
            }
            if (!parseFloatArg("--preview-zoom", argv[++i], previewZoom)) return 1;
            if (previewZoom <= 0.0f) {
                std::fprintf(stderr, "[bin-idris] --preview-zoom must be > 0\n");
                return 1;
            }
        } else if (std::strcmp(arg, "--conn-start") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --conn-start\n");
                return 1;
            }
            if (!parseFloatArg("--conn-start", argv[++i], connStart)) return 1;
            connStart = bh::clampVal(connStart, -0.2f, 1.1f);
        } else if (std::strcmp(arg, "--conn-end") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --conn-end\n");
                return 1;
            }
            if (!parseFloatArg("--conn-end", argv[++i], connEnd)) return 1;
            connEnd = bh::clampVal(connEnd, -0.2f, 1.1f);
        } else if (std::strcmp(arg, "--render-scale") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --render-scale\n");
                return 1;
            }
            if (!parseFloatArg("--render-scale", argv[++i], renderScale)) return 1;
            renderScale = bh::clampVal(renderScale, 0.35f, 1.0f);
            renderScaleSet = true;
        } else {
            std::fprintf(stderr, "[bin-idris] Unknown option: %s (try --help)\n", arg);
            return 1;
        }
    }

    if (!previewOut.empty()) {
        bh::Renderer renderer;
        const int physW = 1920;
        const int physH = 1200;
        const double scale = 1.2;
        const double logicalW = physW / scale;
        const double logicalH = physH / scale;
        if (!renderer.initOffscreen(physW, physH)) {
            return 1;
        }
        bh::WallustPalette pal;
        bh::UiCairo ui;
        std::vector<bh::WifiNet> sampleNets = {
            {"Kasminingsih", 96, "WPA2", true, true, true, "2.4 GHz", "Connected · 2.4 GHz"},
            {"Server karanggeneng", 89, "WPA2", true, false, false, "2.4 GHz", "89% · 2.4 GHz"},
        };
        ui.syncNodes(sampleNets, logicalW, logicalH);

        bh::UiState st;
        st.logicalW = logicalW;
        st.logicalH = logicalH;
        st.physW = physW;
        st.physH = physH;
        st.scale = scale;
        st.bhZoom = previewZoom;
        st.bhTilt = 0.115;
        st.bhTime = previewTime;
        ui.render(st, pal);

        double connX = 0.0, connY = 0.0;
        bool hasConn = ui.getConnectedScreenPos(logicalW, logicalH, 0.0, 0.0, st.bhZoom, st.bhTilt, st.bhTime, connX, connY);

        bh::RenderParams rp;
        rp.logicalW = logicalW;
        rp.logicalH = logicalH;
        rp.physW = physW;
        rp.physH = physH;
        rp.scale = scale;
        rp.renderScale = renderScaleSet ? renderScale : 1.0f;
        rp.bhTime = previewTime;
        rp.warpProgress = 1.0f;
        rp.bhTilt = 0.115f;
        rp.bhZoom = previewZoom;
        rp.connX = static_cast<float>(connX);
        rp.connY = static_cast<float>(connY);
        rp.connActive = hasConn;
        rp.connStrength = 1.0f;
        rp.connStart = connStart;
        rp.connEnd = connEnd;
        rp.snapReady = true;
        rp.drawUi = true;
        rp.bgCol = pal.color("background", "#04030A", 1.0f);
        rp.fgCol = pal.color("foreground", "#EBEAE6", 1.0f);

        return renderer.renderOffscreenPreview(rp, ui.data(), ui.width(), ui.height(), previewOut) ? 0 : 1;
    }

    bh::Mode mode = bh::Mode::Wifi;
    if (modeStr == "wifi") mode = bh::Mode::Wifi;
    else if (modeStr == "surf") mode = bh::Mode::Surf;
    else if (modeStr == "surf-pin") mode = bh::Mode::SurfPin;
    else {
        std::fprintf(stderr, "[bin-idris] Invalid --mode '%s' (expected: wifi, surf, surf-pin)\n", modeStr.c_str());
        return 1;
    }

    bh::App app(mode, renderScale);
    g_app = &app;
    std::signal(SIGTERM, handleTerm);
    std::signal(SIGINT, handleTerm);
    std::signal(SIGUSR1, handleUsr1);

    if (!app.init()) {
        return 1;
    }
    int rc = app.run();
    g_app = nullptr;
    return rc;
}
