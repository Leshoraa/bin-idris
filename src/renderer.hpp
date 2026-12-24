#pragma once

#include "hypr_ipc.hpp"
#include "screencopy.hpp"
#include "util.hpp"

#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <wayland-egl.h>

namespace bh {

struct RenderParams {
    double logicalW = 1600.0;
    double logicalH = 1000.0;
    int physW = 1920;
    int physH = 1200;
    double scale = 1.2;
    float bhTime = 0.0f;
    float warpProgress = 0.0f;
    float surfOffsetX = 0.0f;
    float surfOffsetY = 0.0f;
    float bhTilt = 0.115f;
    float bhZoom = 1.0f;
    float connX = 0.0f;
    float connY = 0.0f;
    bool connActive = false;
    float connStrength = 1.0f;
    float connStart = 0.0f;
    float connEnd = 1.05f;
    bool hasPanned = false;
    bool snapReady = false;
    bool drawUi = false;
    bool hasFullscreenWin = false;
    ColorRGBA bgCol{0.043f, 0.043f, 0.047f, 1.0f};
    ColorRGBA fgCol{0.859f, 0.863f, 0.871f, 1.0f};
    int monX = 0;
    int monY = 0;
};

struct DrawWinInfo {
    std::string bareAddr;
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    int z = 10;
};

class Renderer {
public:
    Renderer() = default;
    ~Renderer();

    bool init(wl_display* display, wl_surface* surface, int physW, int physH);
    bool initOffscreen(int physW, int physH);
    void resize(int physW, int physH);
    bool loadWallpaper(const std::string& path);

    void uploadUiSurface(const uint8_t* data, int w, int h);
    void renderFrame(
        const RenderParams& params,
        const std::vector<DrawWinInfo>& wins,
        ScreencopyManager& screencopy
    );
    bool renderOffscreenPreview(
        const RenderParams& params,
        const uint8_t* uiData,
        int uiW,
        int uiH,
        const std::string& outPath
    );

    bool isReady() const { return ready_; }
    void destroy();

private:
    EGLDisplay eglDisplay_ = EGL_NO_DISPLAY;
    EGLContext eglContext_ = EGL_NO_CONTEXT;
    EGLSurface eglSurface_ = EGL_NO_SURFACE;
    wl_egl_window* eglWin_ = nullptr;
    bool ready_ = false;

    int physW_ = 1920;
    int physH_ = 1200;

    GLuint quadVao_ = 0;
    GLuint quadVbo_ = 0;

    GLuint progBlit_ = 0;
    GLuint progGeo_ = 0;
    GLuint progFallback_ = 0;
    GLuint progBloomDown_ = 0;
    GLuint progBloomUp_ = 0;
    GLuint progComposite_ = 0;

    GLint blitPosRect_ = -1, blitUvRect_ = -1, blitTex_ = -1, blitBgra_ = -1, blitForceOpaque_ = -1, blitAlpha_ = -1;

    GLint geoTex_ = -1, geoItemSize_ = -1, geoCenter_ = -1, geoTime_ = -1;
    GLint geoWarp_ = -1, geoTilt_ = -1, geoZoom_ = -1, geoTint_ = -1;
    GLint geoFlipY_ = -1, geoConnPos_ = -1, geoConnActive_ = -1, geoConnRange_ = -1;

    GLint fbItemSize_ = -1, fbBg_ = -1, fbFg_ = -1, fbOpacity_ = -1;

    GLint bdTex_ = -1, bdTexel_ = -1, bdExtract_ = -1, bdThr_ = -1, bdKnee_ = -1;
    GLint buTex_ = -1, buTexel_ = -1, buRadius_ = -1, buWeight_ = -1;
    GLint compScene_ = -1, compBloom0_ = -1, compBloom2_ = -1, compPxSize_ = -1, compTime_ = -1, compWarp_ = -1, compZoom_ = -1;

    GLuint wallpaperTex_ = 0;
    int wpW_ = 0, wpH_ = 0;

    GLuint outputTex_ = 0;
    int outTexW_ = 0, outTexH_ = 0;
    bool outIsBgra_ = true, outHasAlpha_ = false;

    GLuint uiTex_ = 0;
    int uiTexW_ = 0, uiTexH_ = 0;

    static constexpr int kBloomLevels = 5;
    GLuint desktopFbo_ = 0;
    GLuint desktopTex_ = 0;
    GLuint sceneFbo_ = 0;
    GLuint sceneTex_ = 0;
    GLuint bloomFbos_[kBloomLevels] = {};
    GLuint bloomTexs_[kBloomLevels] = {};
    int bloomW_[kBloomLevels] = {};
    int bloomH_[kBloomLevels] = {};
    GLuint previewFbo_ = 0;
    GLuint previewTex_ = 0;
    wl_display* ownedWlDisplay_ = nullptr;

    struct WinTex {
        GLuint id = 0;
        int w = 0;
        int h = 0;
        bool isBgra = true;
        bool hasAlpha = false;
    };
    std::unordered_map<std::string, WinTex> winTextures_;

    bool compilePrograms();
    void ensureDesktopFbo(int w, int h);
    void ensureHdrFbos(int w, int h);
    void renderHdrComposite(const RenderParams& params, float cx, float cy, GLuint targetFbo);
    GLuint makeTexture();
    void syncTextures(ScreencopyManager& screencopy, const std::vector<DrawWinInfo>& wins);
    void drawBlit(GLuint tex, float x0, float y0, float x1, float y1, float u0, float v0, float u1, float v1, bool isBgra, bool forceOpaque, float alpha);
};

} // namespace bh
