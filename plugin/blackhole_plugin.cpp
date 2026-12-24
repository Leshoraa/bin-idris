#define WLR_USE_UNSTABLE

#include <GLES3/gl32.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <hyprland/src/plugins/PluginAPI.hpp>
#include <hyprland/src/event/EventBus.hpp>
#include <hyprland/src/output/Monitor.hpp>
#include <hyprland/src/render/Shader.hpp>
#include <hyprland/src/render/Texture.hpp>
#include <hyprland/src/render/Framebuffer.hpp>
#include <hyprland/src/render/Renderbuffer.hpp>
#include <hyprland/src/render/pass/Pass.hpp>
#include <hyprland/src/render/gl/GLFramebuffer.hpp>
#include <hyprland/src/render/gl/GLRenderbuffer.hpp>
#include <hyprland/src/render/pass/TexPassElement.hpp>
#include <hyprland/src/render/WindowRenderPresentation.hpp>
#include <hyprland/src/render/ShaderLoader.hpp>
#include <hyprland/src/render/SyncFDManager.hpp>
#include <hyprland/src/protocols/core/Compositor.hpp>
#define private public
#include <hyprland/src/render/OpenGL.hpp>
#undef private
#include <hyprland/src/render/Renderer.hpp>

namespace {

inline HANDLE g_handle = nullptr;
constexpr const char* kSockPath = "/tmp/hypr_blackhole_plugin.sock";
constexpr const char* kShaderPath = "/tmp/hypr_blackhole_screen.frag";

constexpr const char* kScreenShaderSrc = R"(#version 300 es
precision highp float;

in vec2 v_texcoord;
out vec4 fragColor;

uniform sampler2D tex;
uniform float bhTime;
uniform float bhWarp;
uniform vec2 bhCenter; // normalized 0..1 screen coords (0,0 = top-left)
uniform float bhTilt;
uniform float bhZoom;
uniform vec3 bhTint;
uniform vec2 bhRes;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + vec3(33.33));
    return fract((p3.x + p3.y) * p3.z);
}

float starLayer(vec2 sp, float cellSize, float seedOffset, float density) {
    vec2 gv = sp / cellSize;
    vec2 id = floor(gv);
    vec2 f = fract(gv) - vec2(0.5);
    float h = hash21(id + vec2(seedOffset, seedOffset * 1.7));
    if (h < density) return 0.0;
    float ox = (hash21(id * 1.37 + vec2(11.3, 4.7 + seedOffset)) - 0.5) * 0.72;
    float oy = (hash21(id * 2.13 + vec2(5.1 + seedOffset, 19.3)) - 0.5) * 0.72;
    float d = length(f - vec2(ox, oy)) * cellSize;
    float mag = pow(clamp((h - density) / max(1.0 - density, 0.001), 0.0, 1.0), 1.8);
    float core = exp(-(d * d) / (0.85 + mag * 1.65));
    return core * (0.14 + 0.34 * mag);
}

float smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / max(k, 0.0001), 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

float bhHash(vec2 p) {
    float p1 = fract(p.x * 0.1031);
    float p2 = fract(p.y * 0.1030);
    float p3 = fract((p.x + p.y) * 0.0973);
    float d = p1 * (p2 + 33.33) + p2 * (p3 + 33.33) + p3 * (p1 + 33.33);
    p1 = fract(p1 + d);
    return fract((p1 + p2) * p3 + p1 * 0.71);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = bhHash(i);
    float b = bhHash(i + vec2(1.0, 0.0));
    float c = bhHash(i + vec2(0.0, 1.0));
    float d = bhHash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm3(vec2 p) {
    float v = 0.0;
    float amp = 0.56;
    vec2 c = p;
    for (int i = 0; i < 3; i++) {
        v += amp * vnoise(c);
        vec2 n = vec2(
            0.80 * c.x + 0.60 * c.y,
           -0.60 * c.x + 0.80 * c.y
        ) * 2.04 + vec2(7.3, 11.9);
        c = n;
        amp *= 0.48;
    }
    return v;
}

vec3 acesTone(vec3 x) {
    return clamp(
        (x * (2.51 * x + vec3(0.028))) / (x * (2.43 * x + vec3(0.58)) + vec3(0.14)),
        vec3(0.0),
        vec3(1.0)
    );
}

void main() {
    float w = clamp(bhWarp, 0.0, 1.0);
    if (w <= 0.001) {
        fragColor = texture(tex, v_texcoord);
        return;
    }

    vec2 res = max(bhRes, vec2(1.0));
    vec2 px = v_texcoord * res;
    vec2 centerPx = bhCenter * res;
    vec2 rel = px - centerPx;
    float r = length(rel);
    vec2 dir = (r > 0.001) ? (rel / r) : vec2(1.0, 0.0);

    float zoom = clamp(bhZoom, 0.45, 2.20);
    float bhW = min(res.x * 0.65, 1040.0 * (res.x / 1600.0)) * zoom;
    float bhH = bhW * 0.70;
    float baseRs = bhH * 0.139;
    float Rs = max(baseRs, 1.0) * (0.25 + 0.75 * w);
    float u = r / max(Rs, 1.0);

    float rE = Rs * 1.88;
    float rFalloff = min(res.x, res.y) * 0.42 * (0.75 + 0.25 * zoom);
    float env = 1.0 / (1.0 + pow(max(r / max(rFalloff, 1.0), 0.0), 2.6));
    float rSafe = max(r, Rs * 1.005);

    float einsteinShift = ((rE * rE) / (rSafe * rSafe)) * env * w;
    float strongLog = 0.22 * log(1.0 + 1.0 / max(u - 0.992, 0.008)) * smoothstep(2.6, 1.0, u) * w;
    float betaScale = 1.0 - einsteinShift - strongLog * (Rs / rSafe) * 0.35;
    vec2 beta = rel * betaScale;

    float swirl = 0.22 * w * pow(1.0 / max(u, 1.0), 2.8) * env;
    float cs = cos(swirl);
    float sn = sin(swirl);
    beta = vec2(cs * beta.x - sn * beta.y, sn * beta.x + cs * beta.y);

    vec2 lensedPx = centerPx + beta;
    vec2 uvLens = clamp(lensedPx / res, vec2(0.002), vec2(0.998));
    float dispPx = clamp((einsteinShift * 2.2 + strongLog * 1.4) * w, 0.0, 4.5);
    vec2 dispUv = (dir * dispPx) / res;

    float cr = texture(tex, clamp(uvLens + dispUv, vec2(0.002), vec2(0.998))).r;
    float cg = texture(tex, uvLens).g;
    float cb = texture(tex, clamp(uvLens - dispUv, vec2(0.002), vec2(0.998))).b;
    vec3 warpedDesktop = vec3(cr, cg, cb);

    float horizonMask = smoothstep(Rs * 0.985, Rs * 1.16, r);
    float horizonFade = mix(1.0, horizonMask, w);
    float normR = r / (max(res.x, res.y) * 0.68);
    float dimTarget = mix(0.68, 0.44, clamp(normR, 0.0, 1.0));
    vec3 bgCol = warpedDesktop * (1.0 - dimTarget * w) * horizonFade;

    vec3 tintCol = (bhTint.r + bhTint.g + bhTint.b > 0.05) ? bhTint : vec3(0.86, 0.86, 0.87);
    float eDist = (r - rE * 0.94) / max(Rs * 0.26, 1.0);
    float caustic = exp(-(eDist * eDist)) * 0.055 * w;
    bgCol += tintCol * caustic * horizonFade;

    float stars = starLayer(lensedPx, 78.0 * (res.x / 1600.0), 1.3, 0.90)
                + starLayer(lensedPx, 134.0 * (res.x / 1600.0), 7.9, 0.87) * 0.85;
    float starMask = horizonFade * smoothstep(Rs * 1.12, Rs * 1.42, r) * w;
    bgCol += tintCol * (stars * starMask);

    float bhScale = 0.84 + 0.16 * w;
    vec2 bhSize = vec2(bhW, bhH) * bhScale;
    vec2 bhUv = (px - centerPx) / max(bhSize, vec2(1.0)) + vec2(0.5);

    if (bhUv.x >= 0.0 && bhUv.x <= 1.0 && bhUv.y >= 0.0 && bhUv.y <= 1.0) {
        float bx = (bhUv.x * 2.0 - 1.0) * 1.4285;
        float by = bhUv.y * 2.0 - 1.0;

        float edgeFade = (1.0 - smoothstep(1.06, 1.41, abs(bx)))
                       * (1.0 - smoothstep(0.74, 0.99, abs(by)));

        float ca = cos(bhTilt);
        float sa = sin(bhTilt);
        float ptx = ca * bx + sa * by;
        float pty = -sa * bx + ca * by;

        float rShadow = 0.278;
        float br = length(vec2(ptx, pty));
        float ang = (br > 0.0001) ? atan(pty, ptx) : 0.0;

        vec3 colDust = vec3(0.16, 0.155, 0.15);
        vec3 colMid  = vec3(0.46, 0.45, 0.43);
        vec3 colBri  = vec3(0.78, 0.77, 0.74);
        vec3 colHot  = vec3(0.98, 0.97, 0.95);
        float maxC = max(0.001, max(tintCol.r, max(tintCol.g, tintCol.b)));
        vec3 mul = mix(vec3(1.0), tintCol / maxC, 0.55);
        colDust *= mul; colMid *= mul; colBri *= mul; colHot *= mul;

        float dopplerLum = 0.62 + 0.46 * smoothstep(0.58, -0.58, ptx);
        float dopplerTemp = smoothstep(0.45, -0.50, ptx);

        float archSy = (pty < 0.0) ? 0.95 : 1.05;
        float rArch = length(vec2(ptx, pty * archSy));
        float dArch = max(0.0, rArch - rShadow);

        float ax = abs(ptx);
        float wingStart = smoothstep(rShadow * 0.56, rShadow * 1.12, ax);
        float wingTaper = mix(1.55, 3.65, smoothstep(rShadow, 1.34, ax));
        float yWingC = 0.022 * exp(-ax * 1.5);
        float dWingRaw = abs(pty - yWingC) * wingTaper + max(0.0, ax - rShadow * 0.92) * 0.15;
        float dWing = mix(dArch + 0.45, dWingRaw, wingStart);
        float dUni = smin(dArch, dWing, 0.11);

        float wingBlend = smoothstep(rShadow * 0.88, rShadow * 1.48, ax);
        float tVal = bhTime * 0.42 + 2.4;
        float flowPhase = ang * 2.0 - tVal * 0.76 + log(max(br, 0.14)) * 3.4;
        vec2 uvSwirl = vec2(flowPhase, dUni * 24.0 + tVal * 0.2);
        vec2 uvWing = vec2(ptx * 4.6 - tVal * 1.42, (pty - yWingC) * 38.0);
        vec2 uu = mix(uvSwirl, uvWing, wingBlend * 0.68);

        float turbA = fbm3(uu);
        float turbB = fbm3(vec2(uu.x * 2.35 + turbA * 1.25 - tVal * 0.48, uu.y * 2.35 - turbA * 0.65));

        float contour = dUni * 64.0 + (turbA - 0.5) * 2.6 + (turbB - 0.5) * 1.25;
        float fineTracks = pow(max(0.5 + 0.5 * sin(contour * 1.85), 0.0), 2.1);
        float silk = smoothstep(0.18, 0.92, fineTracks * 0.68 + turbB * 0.45);

        float innerBand = exp(-dUni * 12.2) * (0.28 + 0.92 * silk);
        float outerDust = exp(-dUni * 5.6) * (0.14 + 0.36 * turbA) * (1.0 - smoothstep(0.75, 1.38, ax * 0.96));
        float archBias = (pty < 0.0) ? 1.05 : 0.80;
        float uniBody = (innerBand * 0.94 + outerDust * 0.22) * mix(archBias, 1.0, wingBlend) * dopplerLum;
        float dustCarve = 1.0 - 0.55 * smoothstep(0.36, 0.82, turbA) * smoothstep(0.025, 0.22, dUni);
        uniBody *= dustCarve;

        float photonMain = exp(-abs(br - (rShadow + 0.006)) * 125.0) * 1.65 * (0.85 + 0.28 * dopplerTemp);
        float photonEcho = exp(-abs(br - (rShadow + 0.042)) * 68.0) * 0.48 * (0.55 + 0.55 * silk);

        float fx1 = (ptx + rShadow + 0.048) * 3.8;
        float fy1 = (pty - 0.015) * 4.8;
        float leftFlare = exp(-(fx1 * fx1 + fy1 * fy1)) * 0.55;

        float fx2 = (ptx + rShadow + 0.16) * 1.75;
        float fy2 = (pty - 0.015) * 4.2;
        float leftGlow = exp(-(fx2 * fx2 + fy2 * fy2)) * 0.24;

        vec3 haloCol = mix(colDust, colMid, vec3(smoothstep(0.04, 0.28, uniBody)));
        haloCol = mix(haloCol, colBri, vec3(smoothstep(0.24, 0.62, uniBody)));
        haloCol = mix(haloCol, colHot, vec3(smoothstep(0.58, 1.15, uniBody) * (0.68 + 0.32 * dopplerTemp)));

        vec3 back = haloCol * uniBody
                  + mix(colBri, colHot, vec3(0.55 + 0.45 * dopplerTemp)) * photonEcho
                  + colHot * photonMain
                  + mix(colBri, colHot, vec3(0.85)) * leftFlare
                  + mix(colMid, colBri, vec3(0.65)) * leftGlow;

        float softBloom = exp(-dUni * 3.8) * 0.11 * (0.75 + 0.35 * dopplerLum)
                        + exp(-abs(br - rShadow) * 15.0) * 0.08;
        back += ((colDust + colMid) * 0.5) * softBloom;

        float shadowMask = smoothstep(rShadow - 0.006, rShadow + 0.007, br);
        vec3 bhRgb = back * shadowMask;

        float sphereT = clamp(ptx / rShadow, -1.0, 1.0);
        float yBridge = 0.022 + 0.024 * cos(sphereT * 1.5708) * smoothstep(1.25, 0.0, ax / rShadow);
        float dyB = pty - yBridge;
        float bHalf = (0.014 + 0.018 * smoothstep(0.0, rShadow * 1.35, ax))
                    * (1.0 - 0.50 * smoothstep(rShadow * 1.35, 1.32, ax));
        float ybN = abs(dyB) / max(bHalf, 0.004);
        float bf1 = fbm3(vec2(ptx * 6.0 - tVal * 1.65, dyB * 46.0 + 1.3));
        float bf2 = fbm3(vec2(ptx * 13.0 - tVal * 2.75 + bf1 * 0.8, dyB * 88.0 - 2.9));
        float bPlasma = 0.48 + 0.48 * bf1 + 0.34 * bf2;
        float bEnv = exp(-pow(max(ax * 0.72, 0.0), 2.2)) * (1.0 - smoothstep(0.95, 1.38, ax));
        float bCore = exp(-ybN * ybN * 3.4) * bPlasma;
        float bSpine = exp(-abs(dyB) * 165.0) * (0.76 + 0.40 * bf2) * (1.0 - smoothstep(0.68, 1.28, ax));
        float bSheath = exp(-abs(dyB) * 30.0) * 0.16 * bf1;
        float bEnergy = (bCore * 0.82 + bSheath) * bEnv * dopplerLum;
        vec3 bCol = mix(colMid, colBri, vec3(smoothstep(0.14, 0.58, bEnergy)));
        bCol = mix(bCol, colHot, vec3(smoothstep(0.55, 1.15, bEnergy)));
        vec3 frontRgb = bCol * (bEnergy * 0.84)
                      + mix(colBri, colHot, vec3(0.72 + 0.28 * dopplerTemp)) * (bSpine * 0.96);
        float occ = clamp(bCore * bEnv * 0.86 + bSpine * 0.86, 0.0, 1.0);
        bhRgb = bhRgb * (1.0 - occ * 0.52) + frontRgb;
        bhRgb *= edgeFade;

        vec3 outRgb = acesTone(bhRgb * 0.78);
        float shadowAlpha = (1.0 - shadowMask) * edgeFade;
        float lumMax = max(outRgb.r, max(outRgb.g, outRgb.b));
        float outAlpha = clamp(max(shadowAlpha * 0.998, lumMax * 1.06) * edgeFade, 0.0, 1.0);
        outRgb = min(outRgb, vec3(outAlpha));

        float a = outAlpha * w;
        bgCol = bgCol * (1.0 - a) + outRgb * w;
    }

    fragColor = vec4(clamp(bgCol, vec3(0.0), vec3(1.0)), 1.0);
}
)";

struct PluginState {
    bool pinnedOn = false;
    bool autoActive = false;
    bool pausedForWifi = false;
    bool shaderApplied = false;

    float warp = 0.0f;
    float targetWarp = 0.0f;
    float bhTime = 0.0f;

    float cx = 0.5f, cy = 0.488f;
    float targetCx = 0.5f, targetCy = 0.488f;
    float tilt = 0.115f;
    float targetTilt = 0.115f;
    float zoom = 1.0f;
    float targetZoom = 1.0f;
    float speedBoost = 0.0f;

    float tintR = 0.86f, tintG = 0.86f, tintB = 0.87f;

    double lastTime = 0.0;
    double lastWallustLoad = 0.0;
    int sockFd = -1;

    GLuint cachedProg = 0;
    GLint locTime = -1, locWarp = -1, locCenter = -1, locTilt = -1, locZoom = -1, locTint = -1, locRes = -1;

    PHLMONITORREF lastMon;
    CHyprSignalListener tickListener;
    CHyprSignalListener renderListener;
};

PluginState g_st;

double nowSec() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

void loadWallustTint() {
    std::string cfg;
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0]) {
        cfg = xdg;
    } else if (const char* home = std::getenv("HOME"); home && home[0]) {
        cfg = std::string(home) + "/.config";
    } else {
        return;
    }
    std::string path = cfg + "/waybar/wallust/colors-waybar.css";
    std::ifstream f(path);
    if (!f.is_open()) return;
    std::string line;
    while (std::getline(f, line)) {
        if (line.find("@define-color foreground ") == std::string::npos &&
            line.find("@define-color foreground\t") == std::string::npos) continue;
        size_t hash = line.find('#');
        if (hash == std::string::npos || hash + 7 > line.size()) continue;
        auto hb = [](char a, char b) -> float {
            auto d = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + c - 'a';
                if (c >= 'A' && c <= 'F') return 10 + c - 'A';
                return 0;
            };
            return static_cast<float>((d(a) << 4) | d(b)) / 255.0f;
        };
        g_st.tintR = hb(line[hash + 1], line[hash + 2]);
        g_st.tintG = hb(line[hash + 3], line[hash + 4]);
        g_st.tintB = hb(line[hash + 5], line[hash + 6]);
        break;
    }
    g_st.lastWallustLoad = nowSec();
}

void writeShaderFile() {
    std::ofstream out(kShaderPath, std::ios::trunc);
    out << kScreenShaderSrc;
}

void updateTargetWarp() {
    bool wantOn = (g_st.pinnedOn || g_st.autoActive) && !g_st.pausedForWifi;
    if (wantOn && g_st.targetWarp < 0.5f) {
        loadWallustTint();
    }
    g_st.targetWarp = wantOn ? 1.0f : 0.0f;
}

void damageCurrentMonitor() {
    if (!g_pHyprRenderer) return;
    if (auto mon = g_st.lastMon.lock()) {
        g_pHyprRenderer->damageMonitor(mon);
    }
}

void handleMove(float dxPx, float dyPx, bool wakeAuto) {
    float mw = 1600.0f, mh = 1000.0f;
    if (auto mon = g_st.lastMon.lock()) {
        if (mon->m_size.x > 10.0 && mon->m_size.y > 10.0) {
            mw = static_cast<float>(mon->m_size.x);
            mh = static_cast<float>(mon->m_size.y);
        }
    }
    g_st.targetCx = clampf(g_st.targetCx + dxPx / mw, -0.08f, 1.08f);
    g_st.targetCy = clampf(g_st.targetCy + dyPx / mh, -0.08f, 1.08f);
    float mag = std::hypot(dxPx, dyPx);
    g_st.speedBoost = std::min(30.0f, g_st.speedBoost + mag * 0.45f);
    if (wakeAuto && !g_st.pinnedOn && !g_st.pausedForWifi) {
        g_st.autoActive = true;
    }
    updateTargetWarp();
    damageCurrentMonitor();
}

void handleCam(float dTilt, float dZoom) {
    g_st.targetTilt = clampf(g_st.targetTilt + dTilt, -1.45f, 1.45f);
    g_st.targetZoom = clampf(g_st.targetZoom + dZoom, 0.45f, 2.20f);
    damageCurrentMonitor();
}

void handleReset() {
    g_st.targetCx = 0.5f;
    g_st.targetCy = 0.488f;
    g_st.targetTilt = 0.115f;
    g_st.targetZoom = 1.0f;
    damageCurrentMonitor();
}

void processCmd(const std::string& raw) {
    std::istringstream iss(raw);
    std::string cmd;
    if (!(iss >> cmd)) return;
    if (cmd == "toggle") {
        g_st.pinnedOn = !g_st.pinnedOn;
        if (g_st.pinnedOn) g_st.autoActive = false;
        updateTargetWarp();
        damageCurrentMonitor();
    } else if (cmd == "on") {
        g_st.pinnedOn = true;
        g_st.pausedForWifi = false;
        updateTargetWarp();
        damageCurrentMonitor();
    } else if (cmd == "off") {
        g_st.pinnedOn = false;
        g_st.autoActive = false;
        updateTargetWarp();
        damageCurrentMonitor();
    } else if (cmd == "pause") {
        g_st.pausedForWifi = true;
        updateTargetWarp();
        damageCurrentMonitor();
    } else if (cmd == "resume") {
        g_st.pausedForWifi = false;
        updateTargetWarp();
        damageCurrentMonitor();
    } else if (cmd == "move") {
        float dx = 0.0f, dy = 0.0f;
        iss >> dx >> dy;
        handleMove(dx, dy, false);
    } else if (cmd == "auto_ping") {
        float dx = 0.0f, dy = 0.0f;
        iss >> dx >> dy;
        handleMove(dx, dy, true);
    } else if (cmd == "auto_end") {
        g_st.autoActive = false;
        updateTargetWarp();
        damageCurrentMonitor();
    } else if (cmd == "cam") {
        float dtilt = 0.0f, dzoom = 0.0f;
        iss >> dtilt >> dzoom;
        handleCam(dtilt, dzoom);
    } else if (cmd == "reset") {
        handleReset();
    } else if (cmd == "reload_wallust") {
        loadWallustTint();
        damageCurrentMonitor();
    }
}

void drainSocket() {
    if (g_st.sockFd < 0) return;
    char buf[1024];
    while (true) {
        ssize_t n = recv(g_st.sockFd, buf, sizeof(buf) - 1, MSG_TRUNC);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        if (n >= static_cast<ssize_t>(sizeof(buf))) {
            // Drop oversized datagram cleanly instead of executing truncated command
            continue;
        }
        buf[n] = '\0';
        std::istringstream iss(buf);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty()) processCmd(line);
        }
    }
}

void stepAnimation() {
    double now = nowSec();
    float dt = (g_st.lastTime > 0.0) ? clampf(static_cast<float>(now - g_st.lastTime), 0.0f, 0.05f) : 0.016f;
    g_st.lastTime = now;

    // Smooth warp transition (~300ms)
    float warpRate = (g_st.targetWarp > g_st.warp) ? 10.5f : 12.0f;
    float wk = 1.0f - std::exp(-warpRate * dt);
    g_st.warp += (g_st.targetWarp - g_st.warp) * wk;
    if (std::fabs(g_st.targetWarp - g_st.warp) < 0.002f) {
        g_st.warp = g_st.targetWarp;
    }

    // Smooth persistent center, tilt, and zoom damping
    float mk = 1.0f - std::exp(-16.0f * dt);
    g_st.cx += (g_st.targetCx - g_st.cx) * mk;
    g_st.cy += (g_st.targetCy - g_st.cy) * mk;
    g_st.tilt += (g_st.targetTilt - g_st.tilt) * mk;
    g_st.zoom += (g_st.targetZoom - g_st.zoom) * mk;

    g_st.speedBoost *= std::exp(-8.0f * dt);
    if (g_st.speedBoost < 0.05f) g_st.speedBoost = 0.0f;
    g_st.bhTime += dt + std::min(0.06f, g_st.speedBoost * 0.002f);

    if (g_st.warp > 0.001f && !g_st.shaderApplied && Render::GL::g_pHyprOpenGL) {
        Render::GL::g_pHyprOpenGL->applyScreenShader(kShaderPath);
        g_st.shaderApplied = true;
    } else if (g_st.warp <= 0.001f && g_st.targetWarp <= 0.001f && g_st.shaderApplied && Render::GL::g_pHyprOpenGL) {
        Render::GL::g_pHyprOpenGL->applyScreenShader("");
        g_st.shaderApplied = false;
    }
}

void onRenderStage(const Event::SRenderStageEvent& ev) {
    if (ev.monitor) {
        g_st.lastMon = ev.monitor;
    }
    if (ev.stage == RENDER_BEGIN) {
        drainSocket();
        stepAnimation();
    } else if (ev.stage == RENDER_LAST_MOMENT) {
        if (!g_st.shaderApplied || !Render::GL::g_pHyprOpenGL) return;
        auto shader = Render::GL::g_pHyprOpenGL->m_finalScreenShader;
        if (!shader || !shader->program()) return;

        auto prev = Render::GL::g_pHyprOpenGL->useShader(shader);
        GLuint prog = shader->program();
        if (prog != g_st.cachedProg) {
            g_st.cachedProg = prog;
            g_st.locTime = glGetUniformLocation(prog, "bhTime");
            g_st.locWarp = glGetUniformLocation(prog, "bhWarp");
            g_st.locCenter = glGetUniformLocation(prog, "bhCenter");
            g_st.locTilt = glGetUniformLocation(prog, "bhTilt");
            g_st.locZoom = glGetUniformLocation(prog, "bhZoom");
            g_st.locTint = glGetUniformLocation(prog, "bhTint");
            g_st.locRes = glGetUniformLocation(prog, "bhRes");
        }

        float resW = 1920.0f, resH = 1200.0f;
        if (ev.monitor) {
            if (ev.monitor->m_pixelSize.x > 1.0 && ev.monitor->m_pixelSize.y > 1.0) {
                resW = static_cast<float>(ev.monitor->m_pixelSize.x);
                resH = static_cast<float>(ev.monitor->m_pixelSize.y);
            }
        }

        if (g_st.locTime >= 0) glUniform1f(g_st.locTime, g_st.bhTime);
        if (g_st.locWarp >= 0) glUniform1f(g_st.locWarp, g_st.warp);
        if (g_st.locCenter >= 0) glUniform2f(g_st.locCenter, g_st.cx, g_st.cy);
        if (g_st.locTilt >= 0) glUniform1f(g_st.locTilt, g_st.tilt);
        if (g_st.locZoom >= 0) glUniform1f(g_st.locZoom, g_st.zoom);
        if (g_st.locTint >= 0) glUniform3f(g_st.locTint, g_st.tintR, g_st.tintG, g_st.tintB);
        if (g_st.locRes >= 0) glUniform2f(g_st.locRes, resW, resH);

        Render::GL::g_pHyprOpenGL->useShader(prev);

        if ((g_st.warp > 0.001f || g_st.targetWarp > 0.001f) && ev.monitor && g_pHyprRenderer) {
            g_pHyprRenderer->damageMonitor(ev.monitor);
        }
    }
}

void setupSocket() {
    unlink(kSockPath);
    int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return;
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, kSockPath, sizeof(addr.sun_path) - 1);
    if (bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return;
    }
    chmod(kSockPath, 0600);
    g_st.sockFd = fd;
}

SDispatchResult dispatchWrapper(const std::string& cmd, const std::string& args) {
    processCmd(args.empty() ? cmd : (cmd + " " + args));
    return SDispatchResult{ .success = true, .error = "" };
}

} // namespace

APICALL EXPORT std::string PLUGIN_API_VERSION() {
    return HYPRLAND_API_VERSION;
}

APICALL EXPORT PLUGIN_DESCRIPTION_INFO PLUGIN_INIT(HANDLE handle) {
    g_handle = handle;
    writeShaderFile();
    loadWallustTint();
    setupSocket();
    g_st.lastTime = nowSec();

    g_st.tickListener = Event::bus()->m_events.tick.listen([]() {
        drainSocket();
        // Only kick damage from tick when waking up before the render loop drives damage itself
        if ((g_st.warp > 0.001f || g_st.targetWarp > 0.001f) && !g_st.shaderApplied) {
            damageCurrentMonitor();
        }
    });
    g_st.renderListener = Event::bus()->m_events.render.stage.listen(onRenderStage);

    HyprlandAPI::addDispatcherV2(g_handle, "blackhole:toggle", [](std::string a) { return dispatchWrapper("toggle", a); });
    HyprlandAPI::addDispatcherV2(g_handle, "blackhole:on",     [](std::string a) { return dispatchWrapper("on", a); });
    HyprlandAPI::addDispatcherV2(g_handle, "blackhole:off",    [](std::string a) { return dispatchWrapper("off", a); });
    HyprlandAPI::addDispatcherV2(g_handle, "blackhole:pause",  [](std::string a) { return dispatchWrapper("pause", a); });
    HyprlandAPI::addDispatcherV2(g_handle, "blackhole:resume", [](std::string a) { return dispatchWrapper("resume", a); });
    HyprlandAPI::addDispatcherV2(g_handle, "blackhole:move",   [](std::string a) { return dispatchWrapper("move", a); });
    HyprlandAPI::addDispatcherV2(g_handle, "blackhole:cam",    [](std::string a) { return dispatchWrapper("cam", a); });
    HyprlandAPI::addDispatcherV2(g_handle, "blackhole:reset",  [](std::string a) { return dispatchWrapper("reset", a); });

    return {
        "blackhole",
        "Native Gargantua Black Hole & Schwarzschild Spacetime Lensing for Infinite Desktop",
        "Fioren",
        "1.0.0"
    };
}

APICALL EXPORT void PLUGIN_EXIT() {
    g_st.tickListener.reset();
    g_st.renderListener.reset();
    if (g_st.shaderApplied && Render::GL::g_pHyprOpenGL) {
        Render::GL::g_pHyprOpenGL->applyScreenShader("");
        g_st.shaderApplied = false;
    }
    if (g_st.sockFd >= 0) {
        close(g_st.sockFd);
        g_st.sockFd = -1;
    }
    unlink(kSockPath);
}
