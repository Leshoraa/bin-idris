#include "app.hpp"
#include "renderer.hpp"
#include "ui_cairo.hpp"
#include "wallust.hpp"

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
    if (const char* envMode = std::getenv("BH_MODE"); envMode && envMode[0]) {
        modeStr = envMode;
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
            previewTime = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(arg, "--preview-zoom") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --preview-zoom\n");
                return 1;
            }
            previewZoom = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(arg, "--conn-start") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --conn-start\n");
                return 1;
            }
            connStart = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(arg, "--conn-end") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[bin-idris] Missing value for --conn-end\n");
                return 1;
            }
            connEnd = std::strtof(argv[++i], nullptr);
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

    bh::App app(mode);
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
