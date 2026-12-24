#include "app.hpp"
#include "renderer.hpp"
#include "ui_cairo.hpp"
#include "wallust.hpp"

#include <csignal>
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
} // namespace

int main(int argc, char** argv) {
    std::string modeStr;
    std::string previewOut;
    float previewTime = 3.2f;
    float previewZoom = 1.0f;
    float connStart = 0.0f;
    float connEnd = 1.05f;
    if (const char* envMode = std::getenv("BH_MODE")) {
        modeStr = envMode;
    }
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            modeStr = argv[++i];
        } else if (std::strcmp(argv[i], "--render-preview") == 0 && i + 1 < argc) {
            previewOut = argv[++i];
        } else if (std::strcmp(argv[i], "--preview-time") == 0 && i + 1 < argc) {
            previewTime = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--preview-zoom") == 0 && i + 1 < argc) {
            previewZoom = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--conn-start") == 0 && i + 1 < argc) {
            connStart = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--conn-end") == 0 && i + 1 < argc) {
            connEnd = std::strtof(argv[++i], nullptr);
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
    if (modeStr == "surf") mode = bh::Mode::Surf;
    else if (modeStr == "surf-pin") mode = bh::Mode::SurfPin;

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
