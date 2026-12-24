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
    float renderScale = 1.0f;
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

    void uploadUiSurface(const uint8_t* data, int w, int h, int rx = 0, int ry = 0, int rw = 0, int rh = 0);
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
    GLint geoWarp_ = -1, geoTilt_ = -1;
    GLint geoFlipY_ = -1, geoConnPos_ = -1, geoConnRange_ = -1;
    // Precomputed per-frame uniforms for kGeoFrag
    GLint geoInvHalfMinDim_ = -1, geoEffZoom_ = -1, geoFarBlend_ = -1;
    GLint geoCamDist_ = -1, geoTiltCS_ = -1, geoCamPos_ = -1, geoForward_ = -1, geoCamRight_ = -1, geoCamUp_ = -1;
    GLint geoViewHalfAngle_ = -1, geoOptZoom_ = -1, geoGravStrength_ = -1, geoClosePlunge_ = -1, geoHorizonDive_ = -1, geoPlungeMix_ = -1, geoDeepSing_ = -1;
    GLint geoRExit_ = -1, geoDiskROut_ = -1;
    GLint geoSky3DBlend_ = -1, geoDesktopDiveFade_ = -1, geoEin2DFade_ = -1, geoStarPxScale_ = -1;
    GLint geoConnAct_ = -1, geoConnImpactXZ_ = -1;
    GLint geoWispP1_ = -1, geoWispP2_ = -1, geoWispP3_ = -1, geoWispBBox_ = -1;
    GLint geoKsE0_ = -1, geoKsE1_ = -1, geoKsE2_ = -1, geoKsE3_ = -1, geoKsInfo_ = -1;
    GLint geoKsLcH_ = -1, geoKsRadii_ = -1, geoInteriorDyn_ = -1, geoQuantum_ = -1;

    GLint fbItemSize_ = -1, fbBg_ = -1, fbFg_ = -1, fbOpacity_ = -1;

    GLint bdTex_ = -1, bdTexel_ = -1, bdExtract_ = -1, bdThr_ = -1, bdKnee_ = -1;
    GLint buTex_ = -1, buTexel_ = -1, buRadius_ = -1, buWeight_ = -1;
    GLint compScene_ = -1, compBloom0_ = -1, compBloom2_ = -1, compPxSize_ = -1, compTime_ = -1, compWarp_ = -1, compZoom_ = -1;
    GLint compSceneTexel_ = -1, compSharpen_ = -1;

    GLuint wallpaperTex_ = 0;
    int wpW_ = 0, wpH_ = 0;

    GLuint outputTex_ = 0;
    int outTexW_ = 0, outTexH_ = 0;
    bool outIsBgra_ = true, outHasAlpha_ = false;
    bool desktopStaticBaked_ = false;
    ColorRGBA bakedBgCol_{0.0f, 0.0f, 0.0f, -1.0f};
    float lastDynTime_ = -1.0f;
    double fdPhase_ = 0.0;
    double infallPhase_ = 0.0;
    double cauchyPhase_ = 0.0;

    struct TetherCache {
        bool valid = false;
        float connX = 0.0f, connY = 0.0f, cx = 0.0f, cy = 0.0f;
        float zoom = 0.0f, tilt = 0.0f, warp = 0.0f;
        float logW = 0.0f, logH = 0.0f;
        float impX = 0.0f, impZ = 0.0f;
        float p1x = 0.0f, p1y = 0.0f, p2x = 0.0f, p2y = 0.0f, p3x = 0.0f, p3y = 0.0f;
        float bbMinX = 0.0f, bbMinY = 0.0f, bbMaxX = -1.0f, bbMaxY = -1.0f;
    };
    TetherCache tetherCache_;

    GLuint uiTex_ = 0;
    int uiTexW_ = 0, uiTexH_ = 0;

    static constexpr int kBloomLevels = 5;
    int sceneW_ = 0;
    int sceneH_ = 0;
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
    void ensureHdrFbos(int sceneW, int sceneH);
    void renderHdrComposite(const RenderParams& params, float cx, float cy, GLuint targetFbo);
    GLuint makeTexture();
    void syncTextures(ScreencopyManager& screencopy, const std::vector<DrawWinInfo>& wins);
    void drawBlit(GLuint tex, float x0, float y0, float x1, float y1, float u0, float v0, float u1, float v1, bool isBgra, bool forceOpaque, float alpha);
};

} // namespace bh
