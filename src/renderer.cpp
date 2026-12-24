#include "renderer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <gdk-pixbuf/gdk-pixbuf.h>
#include <set>

namespace bh {

namespace {

const char* kBlitVert = R"(#version 300 es
layout(location = 0) in vec2 aPos;
uniform vec4 uPosRect; // x0, y0, x1, y1 in NDC
uniform vec4 uUvRect;  // u0, v0, u1, v1
out vec2 vUv;
void main() {
    gl_Position = vec4(mix(uPosRect.x, uPosRect.z, aPos.x), mix(uPosRect.y, uPosRect.w, aPos.y), 0.0, 1.0);
    vUv = vec2(mix(uUvRect.x, uUvRect.z, aPos.x), mix(uUvRect.y, uUvRect.w, aPos.y));
}
)";

const char* kBlitFrag = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform int uBgra;
uniform int uForceOpaque;
uniform float uAlpha;
void main() {
    vec4 c = texture(uTex, vUv);
    if (uBgra != 0) c = c.bgra;
    if (uForceOpaque != 0) c.a = 1.0;
    fragColor = c * uAlpha;
}
)";

const char* kPostVert = R"(#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
    gl_Position = vec4(aPos * 2.0 - 1.0, 0.0, 1.0);
    vUv = aPos;
}
)";

const char* kBloomDownFrag = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform int uExtract;
uniform float uThr;
uniform float uKnee;

vec3 unpackHdr(vec3 p) {
    vec3 q = clamp(p, vec3(0.0), vec3(0.985));
    vec3 q2 = q * q;
    return (2.4 * q2) / max(vec3(1.0) - q2, vec3(0.025));
}

vec3 sampleSrc(vec2 uv) {
    vec3 c = texture(uTex, clamp(uv, vec2(0.001), vec2(0.999))).rgb;
    if (uExtract != 0) {
        vec3 hdr = unpackHdr(c);
        float lum = max(hdr.r, max(hdr.g, hdr.b));
        float rq = clamp(lum - (uThr - uKnee), 0.0, 2.0 * uKnee);
        float soft = (rq * rq) / max(4.0 * uKnee, 1e-4);
        float w = max(soft, lum - uThr) / max(lum, 1e-4);
        return min(hdr * clamp(w, 0.0, 1.0), vec3(8.0)) * 0.125;
    }
    return c;
}

void main() {
    vec2 h = uTexel * 1.15;
    vec3 s = sampleSrc(vUv) * 0.50;
    s += sampleSrc(vUv + vec2(-h.x, -h.y)) * 0.125;
    s += sampleSrc(vUv + vec2( h.x, -h.y)) * 0.125;
    s += sampleSrc(vUv + vec2(-h.x,  h.y)) * 0.125;
    s += sampleSrc(vUv + vec2( h.x,  h.y)) * 0.125;
    fragColor = vec4(s, 1.0);
}
)";

const char* kBloomUpFrag = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uRadius;
uniform float uWeight;

void main() {
    vec2 d = uTexel * uRadius;
    vec3 s = texture(uTex, clamp(vUv, vec2(0.001), vec2(0.999))).rgb * 0.25;
    s += texture(uTex, clamp(vUv + vec2(-d.x, 0.0), vec2(0.001), vec2(0.999))).rgb * 0.125;
    s += texture(uTex, clamp(vUv + vec2( d.x, 0.0), vec2(0.001), vec2(0.999))).rgb * 0.125;
    s += texture(uTex, clamp(vUv + vec2(0.0, -d.y), vec2(0.001), vec2(0.999))).rgb * 0.125;
    s += texture(uTex, clamp(vUv + vec2(0.0,  d.y), vec2(0.001), vec2(0.999))).rgb * 0.125;
    s += texture(uTex, clamp(vUv + vec2(-d.x, -d.y), vec2(0.001), vec2(0.999))).rgb * 0.0625;
    s += texture(uTex, clamp(vUv + vec2( d.x, -d.y), vec2(0.001), vec2(0.999))).rgb * 0.0625;
    s += texture(uTex, clamp(vUv + vec2(-d.x,  d.y), vec2(0.001), vec2(0.999))).rgb * 0.0625;
    s += texture(uTex, clamp(vUv + vec2( d.x,  d.y), vec2(0.001), vec2(0.999))).rgb * 0.0625;
    fragColor = vec4(s * uWeight, 1.0);
}
)";

const char* kCompositeFrag = R"(#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uScene;
uniform sampler2D uBloom0;
uniform sampler2D uBloom2;
uniform vec2 uPxSize;
uniform float uTime;
uniform float uWarp;
uniform float uZoom;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 unpackHdr(vec3 p) {
    vec3 q = clamp(p, vec3(0.0), vec3(0.985));
    vec3 q2 = q * q;
    return (2.4 * q2) / max(vec3(1.0) - q2, vec3(0.025));
}

vec3 acesTone(vec3 x) {
    vec3 s = x / (vec3(1.0) + x * 0.18);
    return clamp(
        (s * (2.51 * s + vec3(0.03))) / (s * (2.43 * s + vec3(0.59)) + vec3(0.14)),
        vec3(0.0),
        vec3(1.0)
    );
}

void main() {
    vec3 raw = texture(uScene, vUv).rgb;
    float w = clamp(uWarp, 0.0, 1.0);
    if (w <= 0.001) {
        fragColor = vec4(raw, 1.0);
        return;
    }

    vec3 hdr = unpackHdr(raw);
    vec3 bloomTight = texture(uBloom0, vUv).rgb * 8.0;
    vec3 bloomWide = texture(uBloom2, vUv).rgb * 8.0;
    float closeBloom = smoothstep(1.2, 6.0, uZoom);
    vec3 linearOut = hdr + (bloomTight * mix(0.14, 0.22, closeBloom) + bloomWide * mix(0.05, 0.25, closeBloom) * vec3(1.0, 0.84, 0.68)) * w;

    vec3 toned = acesTone(linearOut * 0.92);
    toned += (vec3(1.0) - toned) * vec3(0.003, 0.004, 0.007) * w;
    float tl = dot(toned, vec3(0.299, 0.587, 0.114));
    toned = clamp(mix(vec3(tl), toned, 1.0 + 0.22 * smoothstep(0.12, 0.58, tl) * w), 0.0, 1.0);
    float grain = (hash12(vUv * uPxSize + fract(uTime * 17.3) * 100.0) - 0.5) * 0.007 * w;
    vec3 outCol = clamp(toned + grain, vec3(0.0), vec3(1.0));
    fragColor = vec4(mix(raw, outCol, smoothstep(0.0, 0.08, w)), 1.0);
}
)";

const char* kFullscreenVert = R"(#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vTexCoord;
void main() {
    gl_Position = vec4(mix(-1.0, 1.0, aPos.x), mix(1.0, -1.0, aPos.y), 0.0, 1.0);
    vTexCoord = aPos;
}
)";

const char* kGeoFrag = R"(#version 300 es
precision highp float;
in vec2 vTexCoord;
out vec4 fragColor;

uniform sampler2D uTex;
uniform vec2 uItemSize;
uniform vec2 uCenterPx;
uniform float uTime;
uniform float uWarp;
uniform float uTiltRad;
uniform float uZoom;
uniform vec3 uTint;
uniform int uFlipY;
uniform vec2 uConnPos;
uniform float uConnActive;
uniform vec2 uConnRange;

float streamWindow(float s, vec2 range) {
    float headW = 1.0 - smoothstep(range.y - 0.11, range.y + 0.02, s);
    float tailW = smoothstep(range.x - 0.08, range.x + 0.10, s);
    return headW * tailW;
}

vec2 sampUv(vec2 uv) {
    return (uFlipY != 0) ? vec2(uv.x, 1.0 - uv.y) : uv;
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Analytical value-noise + spatial gradient (val, d/dx, d/dy) for incompressible curl (nabla x psi)
vec3 vnoiseGrad(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    vec2 du = 6.0 * f * (1.0 - f);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;
    return vec3(
        a + k1 * u.x + k2 * u.y + k3 * u.x * u.y,
        du.x * (k1 + k3 * u.y),
        du.y * (k2 + k3 * u.x)
    );
}

vec3 fbmGrad2(vec2 p) {
    float v = 0.0;
    vec2 g = vec2(0.0);
    float amp = 0.62;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    mat2 rotT = mat2(0.80, -0.60, 0.60, 0.80);
    mat2 accM = mat2(1.0, 0.0, 0.0, 1.0);
    for (int i = 0; i < 2; i++) {
        vec3 ng = vnoiseGrad(p);
        v += amp * ng.x;
        g += amp * (accM * ng.yz);
        p = rot * p * 2.05 + vec2(5.7, 13.1);
        accM = rotT * accM * 2.05;
        amp *= 0.40;
    }
    return vec3(v, g);
}

vec3 fbmGrad3(vec2 p) {
    float v = 0.0;
    vec2 g = vec2(0.0);
    float amp = 0.54;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    mat2 rotT = mat2(0.80, -0.60, 0.60, 0.80);
    mat2 accM = mat2(1.0, 0.0, 0.0, 1.0);
    for (int i = 0; i < 3; i++) {
        vec3 ng = vnoiseGrad(p);
        v += amp * ng.x;
        g += amp * (accM * ng.yz);
        p = rot * p * 2.04 + vec2(7.3, 11.9);
        accM = rotT * accM * 2.04;
        amp *= 0.48;
    }
    return vec3(v, g);
}

float ridged2(vec2 p) {
    float v = 0.0;
    float amp = 0.62;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 2; i++) {
        float n = vnoise(p);
        float r = 1.0 - abs(n * 2.0 - 1.0);
        v += amp * r * r;
        p = rot * p * 2.05 + vec2(5.7, 17.3);
        amp *= 0.45;
    }
    return v;
}

vec3 spectralSilk(float t) {
    vec3 a = vec3(0.55, 0.52, 0.58);
    vec3 b = vec3(0.42, 0.38, 0.44);
    vec3 d = vec3(0.08, 0.34, 0.64);
    return clamp(a + b * cos(6.28318 * (t + d)), 0.0, 1.0);
}

vec3 blackbodyPlanck(float t) {
    float x = clamp(t, 0.0, 1.0);
    vec3 cUmber   = vec3(0.09, 0.042, 0.020);
    vec3 cEmber   = vec3(0.54, 0.235, 0.088);
    vec3 cFire    = vec3(0.92, 0.49,  0.19);
    vec3 cAmber   = vec3(0.99, 0.74,  0.42);
    vec3 cCream   = vec3(1.00, 0.90,  0.74);
    vec3 cPlanckW = vec3(1.00, 0.96,  0.90);
    vec3 c = mix(cUmber, cEmber, smoothstep(0.02, 0.24, x));
    c = mix(c, cFire, smoothstep(0.22, 0.48, x));
    c = mix(c, cAmber, smoothstep(0.46, 0.72, x));
    c = mix(c, cCream, smoothstep(0.70, 0.90, x));
    return mix(c, cPlanckW, smoothstep(0.88, 1.00, x));
}

vec3 starBlackbody(float seed) {
    vec3 colKM = vec3(1.00, 0.78, 0.58);
    vec3 colGF = vec3(1.00, 0.93, 0.77);
    vec3 colAB = vec3(0.76, 0.88, 1.00);
    vec3 c = mix(colKM, colGF, smoothstep(0.28, 0.76, seed));
    return mix(c, colAB, smoothstep(0.76, 0.98, seed));
}

vec3 starLayerLensed(vec2 sp, float cellSize, float density, float seed, vec2 tangDir, float tangStretch, bool heroVanes, float dustExt, float starPxScale) {
    vec2 gv = sp / cellSize;
    vec2 id = floor(gv);
    vec2 f = fract(gv) - 0.5;
    float h = hash12(id + vec2(seed, seed * 1.73));
    if (h < density) return vec3(0.0);

    vec2 off = (vec2(hash12(id * 1.31 + seed), hash12(id * 2.17 + seed)) - 0.5) * 0.78;
    vec2 dVec = (f - off) * (cellSize / max(starPxScale, 0.04));
    float d2;
    if (tangStretch > 1.02) {
        vec2 radDir = vec2(-tangDir.y, tangDir.x);
        float dtang = dot(dVec, tangDir) / tangStretch;
        float radCompress = mix(1.0, 1.48, clamp((tangStretch - 1.0) * 0.38, 0.0, 1.0));
        float drad = dot(dVec, radDir) * radCompress;
        d2 = dtang * dtang + drad * drad;
    } else {
        d2 = dot(dVec, dVec);
    }

    float mag = pow(clamp((h - density) / max(1.0 - density, 0.001), 0.0, 1.0), 1.55);
    float core = exp(-d2 / (0.56 + mag * 1.35)) * (0.44 + 1.12 * mag);
    float halo = exp(-d2 / 15.0) * (0.20 * smoothstep(0.45, 1.0, mag));

    float spikes = 0.0;
    if (heroVanes && mag > 0.68 && tangStretch < 1.35) {
        const float cs = 0.924, sn = 0.383;
        vec2 sd = vec2(dVec.x * cs - dVec.y * sn, dVec.x * sn + dVec.y * cs);
        float vx = exp(-abs(sd.y) * 2.1) * exp(-abs(sd.x) * 0.16);
        float vy = exp(-abs(sd.x) * 2.1) * exp(-abs(sd.y) * 0.16);
        spikes = (vx + vy) * 0.36 * smoothstep(0.68, 1.0, mag);
    }

    float tempSeed = hash12(id * 3.71 + seed * 2.1);
    // Asynchronous deep-sky scintillation per star (non-synchronized irrational frequencies)
    float scint = 0.85 + 0.15 * sin(uTime * (0.95 + fract(tempSeed * 13.7) * 1.65) + h * 97.3);
    vec3 res = starBlackbody(tempSeed) * ((core + halo + spikes) * scint);

    if (heroVanes) {
        if (h > 0.986) {
            // Orbiting bound binary companion
            float binAng = mod(uTime * 0.42, 6.2831853) + tempSeed * 6.2831853;
            vec2 binVec = dVec - vec2(cos(binAng), sin(binAng)) * 2.8;
            float bd2 = dot(binVec, binVec);
            res += starBlackbody(fract(tempSeed + 0.43)) * (exp(-bd2 / 0.62) * 0.46);
        } else if (h > 0.974 && tangStretch < 1.35) {
            // Tiny random JWST deep-field unresolved distant micro-galaxy (non-twinkling extended source)
            float gAng = hash12(id * 5.13 + seed) * 3.14159;
            float gc = cos(gAng), gs = sin(gAng);
            vec2 gd = vec2(dVec.x * gc - dVec.y * gs, dVec.x * gs + dVec.y * gc);
            float gEl = gd.x * gd.x * 0.08 + gd.y * gd.y * 0.78;
            float galCore = exp(-gEl * 1.15) * 0.24 + exp(-dot(dVec, dVec) * 0.85) * 0.20;
            vec3 galHue = mix(vec3(1.00, 0.82, 0.62), vec3(0.76, 0.88, 1.00), fract(tempSeed * 1.7));
            res += galHue * galCore;
        }
    }

    float absorb = clamp(dustExt * 0.72, 0.0, 0.80);
    res *= mix(vec3(1.0), vec3(1.0, 0.78, 0.58), absorb) * (1.0 - absorb);
    return res;
}

vec3 acesTone(vec3 x) {
    vec3 s = x / (vec3(1.0) + x * 0.20);
    return clamp(
        (s * (2.51 * s + vec3(0.03))) / (s * (2.43 * s + vec3(0.59)) + vec3(0.14)),
        vec3(0.0),
        vec3(1.0)
    );
}

// Multiscale Zel'dovich Cosmic Web, Milky Way Dust Corridor & Vascular/Rayleigh-Taylor IFN Filaments
// Plus real Barnard dark cloud extinction and faint unresolved star-cloud continuum (zero sticker shapes!)
vec4 sampleCosmicVoid(vec2 skyCoord, float minR, float scLen, out float galWeight) {
    float innerFade = smoothstep(1.48, 2.24, minR);

    // Oblique Milky Way corridor tilted opposite to disk plane for cosmic depth
    vec2 tiltP = vec2(skyCoord.x * 0.84 - skyCoord.y * 0.54, skyCoord.x * 0.54 + skyCoord.y * 0.84);
    float galPlane = exp(-pow((tiltP.y - 0.04) / 0.76, 2.0));
    galWeight = galPlane;

    vec2 driftVoid = vec2(-uTime * 0.016, uTime * 0.007);
    vec3 fg = vnoiseGrad(tiltP * 2.05 + vec2(4.2, -2.8) + driftVoid * 0.6);
    vec2 curl = vec2(-fg.z, fg.y);
    float nBranch = vnoise(tiltP * 4.45 + curl * 0.88 + vec2(8.7, 1.9) + driftVoid * 1.35);
    float nFine = vnoise(tiltP * 9.20 - curl * 0.62 + vec2(-3.4, 6.1) + driftVoid * 2.1);

    // Murray / Zel'dovich cellular caustic filamentation (organic cosmic web + vascular tendrils)
    float ridge1 = 1.0 - abs(fg.x * 2.0 - 1.0);
    float ridge2 = 1.0 - abs(nBranch * 2.0 - 1.0);
    float ridge3 = 1.0 - abs(nFine * 2.0 - 1.0);
    float dendrite = pow(clamp(ridge1 * 0.48 + ridge2 * 0.36 + ridge3 * 0.16, 0.0, 1.0), 1.95);

    // Cold Barnard carbonaceous dust lanes absorbing stars & light inside dark rifts
    float dustRift = smoothstep(0.38, 0.84, fg.x * 0.54 + nBranch * 0.32 + nFine * 0.14) * (0.35 + 0.65 * galPlane);
    float dustExt = dustRift * smoothstep(1.80, 2.7, minR);

    vec3 dustWarm = vec3(0.118, 0.084, 0.056);
    vec3 dustCool = vec3(0.044, 0.062, 0.094);
    float riftCarve = 1.0 - 0.70 * dustRift;
    vec3 webCirrus = mix(dustCool, dustWarm, smoothstep(0.18, 0.88, galPlane))
                   * (0.16 + 1.02 * dendrite) * (0.34 + 0.66 * galPlane) * riftCarve * smoothstep(2.85, 0.20, scLen);

    // Delicate unresolved stellar population glow along luminous Milky Way ridges
    float starMist = pow(clamp(galPlane * (1.0 - dustRift) * (0.45 + 0.55 * nBranch), 0.0, 1.0), 1.6);
    webCirrus += vec3(0.072, 0.068, 0.064) * starMist * 0.42;

    return vec4(webCirrus * innerFade, dustExt);
}

// Razor-thin gravitationally lensed Einstein galaxy arcs with subtle caustic shimmer outside the photon ring
vec3 sampleEinsteinArcs(vec2 rotPx, float minR, float critR) {
    if (minR < critR + 0.24 || minR > 3.20) return vec3(0.0);
    float th = atan(rotPx.y, rotPx.x);
    float tFlow = mod(uTime * 0.30, 6.2831853);
    float arcTex = 0.50 + 0.50 * vnoise(vec2(th * 7.5 - tFlow, minR * 12.0));
    float radEnv1 = exp(-pow((minR - 2.18) / 0.026, 2.0));
    float arc1 = smoothstep(0.42, 0.86, cos((th - 1.08) * 2.1)) * smoothstep(-0.25, 0.40, sin(th));
    float radEnv2 = exp(-pow((minR - 2.64) / 0.030, 2.0));
    float arc2 = smoothstep(0.46, 0.88, cos((th + 1.92) * 2.3)) * smoothstep(-0.25, 0.40, -sin(th));
    vec3 arcCol1 = mix(vec3(0.96, 0.82, 0.58), vec3(0.68, 0.82, 1.00), 0.35 + 0.35 * sin(th * 4.0 - tFlow));
    vec3 arcCol2 = vec3(0.62, 0.78, 1.00);
    return (arcCol1 * (radEnv1 * arc1 * 0.36) + arcCol2 * (radEnv2 * arc2 * 0.30)) * arcTex;
}

vec3 packHdr(vec3 c) {
    vec3 p = max(c, vec3(0.0));
    return sqrt(p / (p + vec3(2.4)));
}

float softFiber(vec2 p) {
    float n1 = vnoise(p);
    vec2 p2 = mat2(0.82, -0.57, 0.57, 0.82) * (p * 2.05) + vec2(3.7, -2.9);
    return clamp(n1 * 0.66 + vnoise(p2) * 0.34, 0.0, 1.0);
}

// Multi-octave sheared cloud billows (puffy gas sheets without circular pits)
float cloudBillow(vec2 p, vec2 warp) {
    float n1 = vnoise(p + warp * 0.55);
    vec2 p2 = mat2(0.84, -0.54, 0.54, 0.84) * (p * 2.12) + vec2(n1 * 0.85, -n1 * 0.62) + warp * 0.28;
    float n2 = vnoise(p2);
    vec2 p3 = mat2(0.62, 0.78, -0.78, 0.62) * (p * 4.55) + vec2(-n2 * 0.70, n1 * 0.48);
    float f = clamp(n1 * 0.48 + n2 * 0.34 + vnoise(p3) * 0.18, 0.0, 1.0);
    return smoothstep(0.14, 0.86, f);
}

// 360-degree Spherical Milky Way Belt for closing horizon window inside r < 2.8
vec4 sampleCosmicVoid3D(vec3 skyDir, out float galWeight) {
    vec3 gDir = vec3(
        skyDir.x * 0.84 - skyDir.y * 0.54,
        skyDir.x * 0.54 + skyDir.y * 0.84,
        skyDir.z
    );
    float galPlane = exp(-pow((gDir.y - 0.03) / 0.20, 2.0));
    float galCore = 0.54 + 0.46 * smoothstep(-0.7, 0.85, gDir.x * 0.65 - gDir.z * 0.76);
    galWeight = clamp(galPlane * galCore, 0.0, 1.0);

    vec2 pA = gDir.xz * 3.6 + gDir.yz * 2.1 + vec2(4.2, -2.8);
    vec2 pB = vec2(gDir.x - gDir.z, gDir.y * 1.6) * 6.4 + vec2(-1.7, 5.3);
    vec3 fg = vnoiseGrad(pA + vec2(-uTime * 0.008, uTime * 0.004));
    vec2 curl = vec2(-fg.z, fg.y);
    float nBranch = vnoise(pB + curl * 0.75 + vec2(uTime * 0.006, 0.0));
    float nFine = vnoise(pB * 2.15 - curl * 0.50);

    float ridge1 = 1.0 - abs(fg.x * 2.0 - 1.0);
    float ridge2 = 1.0 - abs(nBranch * 2.0 - 1.0);
    float dendrite = pow(clamp(ridge1 * 0.55 + ridge2 * 0.45, 0.0, 1.0), 1.85);

    float laneMask = exp(-pow((gDir.y - 0.03) / 0.11, 2.0));
    float dustRift = smoothstep(0.32, 0.78, fg.x * 0.52 + nBranch * 0.34 + nFine * 0.14) * (0.28 + 0.72 * laneMask);
    float dustExt = clamp(dustRift * galPlane * 1.15, 0.0, 0.90);

    vec3 dustWarm = vec3(0.095, 0.068, 0.044);
    vec3 dustCool = vec3(0.034, 0.048, 0.075);
    vec3 starCloud = vec3(0.115, 0.095, 0.072) * pow(clamp(galPlane * (1.0 - dustRift * 0.85) * (0.45 + 0.55 * nBranch), 0.0, 1.0), 1.55);
    vec3 bandCol = mix(dustCool, dustWarm, smoothstep(0.25, 0.85, galWeight))
                 * (0.14 + 0.92 * dendrite) * galPlane * (1.0 - 0.82 * dustRift) * (0.55 + 0.60 * galCore);
    vec3 ambCosmic = vec3(0.005, 0.007, 0.012) * (0.4 + 0.6 * ridge2);
    return vec4(bandCol * 0.82 + starCloud * 0.68 + ambCosmic, dustExt);
}

vec3 sampleStars3D(vec3 skyDir, float freq, float thresh, float seed, float dustExt, vec3 skyDeriv) {
    vec3 ad = abs(skyDir);
    vec2 uv;
    float faceId;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        uv = skyDir.yz / max(ad.x, 1e-4);
        faceId = (skyDir.x > 0.0) ? 1.0 : 2.0;
    } else if (ad.y >= ad.z) {
        uv = skyDir.xz / max(ad.y, 1e-4);
        faceId = (skyDir.y > 0.0) ? 3.0 : 4.0;
    } else {
        uv = skyDir.xy / max(ad.z, 1e-4);
        faceId = (skyDir.z > 0.0) ? 5.0 : 6.0;
    }

    vec2 p = uv * freq;
    vec2 id = floor(p);
    vec2 f = fract(p);

    vec2 edgeMargin = 1.0 - smoothstep(freq * 0.94, freq * 0.995, abs(id + 0.5));
    float seamSafe = min(edgeMargin.x, edgeMargin.y);
    if (seamSafe <= 0.01) return vec3(0.0);

    float h = hash12(id + vec2(faceId * 37.3 + seed * 11.1, seed * 29.7 + faceId * 13.7));
    if (h < thresh) return vec3(0.0);

    float jx = 0.20 + 0.60 * hash12(id * 1.37 + vec2(faceId, seed));
    float jy = 0.20 + 0.60 * hash12(id * 2.41 + vec2(seed, faceId));
    vec2 dVec = f - vec2(jx, jy);

    float pxCell = clamp(length(skyDeriv) * freq, 0.025, 0.16);
    float mag = clamp((h - thresh) / max(1.0 - thresh, 1e-4), 0.0, 1.0);
    float lum = pow(mag, 2.2) * (0.24 + 2.8 * step(0.86, mag));

    float coreSig = pxCell * (0.44 + 0.30 * mag);
    float d2 = dot(dVec, dVec);
    float core = exp(-d2 / max(coreSig * coreSig, 1e-4)) * lum * 1.65;
    float halo = exp(-d2 / max((coreSig * 2.6) * (coreSig * 2.6), 1e-3)) * lum * 0.20;

    float tempSeed = hash12(id * 3.19 + vec2(faceId, seed));
    float scint = 0.88 + 0.12 * sin(uTime * (0.9 + fract(tempSeed * 11.3) * 1.6) + h * 73.1);
    vec3 col = starBlackbody(tempSeed) * ((core + halo) * scint) * seamSafe;
    float absorb = clamp(dustExt * 0.72, 0.0, 0.82);
    return col * mix(vec3(1.0), vec3(1.0, 0.76, 0.56), absorb) * (1.0 - absorb);
}

float macroCloudSeed(vec2 p) {
    return (vnoise(p * vec2(0.18, 0.18) + vec2(9.1, 2.7)) - 0.5) * 3.0;
}

// Pulverized Stellar-Debris Accretion Disk:
// Differential Keplerian shear + curl eddies + Novikov-Thorne temperature + dark silicate dust lanes + relativistic beaming
vec4 sampleDisk(vec3 hit, vec3 rayDir, int crossIdx, vec3 tintMul, vec2 connImpactXZ, float connActive, float plungeMix, float bendSoFar, float farBlend) {
    const float rISCO = 1.48;
    const float rMinHard = 1.08;
    float rOut = mix(12.60, 19.20, clamp(farBlend * 2.8, 0.0, 1.0));
    float r = length(hit.xz);
    if (r < rMinHard || r > rOut) return vec4(0.0);

    float ang = atan(hit.z, hit.x);
    float logR = log(max(r, 0.5));

    float omegaKep = 1.0 / (pow(max(r, 0.8), 1.35) + 0.86);
    float baseRot = mod(uTime * 0.22, 6.2831853);
    float phiBase = ang - baseRot;
    float phiKep = ang - uTime * (0.14 + 0.44 * omegaKep);

    vec2 pDisk = vec2(cos(phiKep), sin(phiKep)) * r;
    float swirlAngle = phiBase + logR * 2.55;
    vec2 pShear = vec2(cos(swirlAngle), sin(swirlAngle)) * r;

    float tLoop = mod(uTime * 0.28, 6.2831853);
    vec2 drift = vec2(cos(tLoop), sin(tLoop)) * 0.38;

    vec3 curlField = fbmGrad2(pDisk * 0.42 + vec2(3.1, 1.4) + drift);
    vec2 curlVel = vec2(-curlField.z, curlField.y);
    vec2 wOff = curlVel * 0.20 + vec2(curlField.x - 0.5) * 0.30;

    vec3 macroGrad = fbmGrad2(pShear * 0.72 + wOff * 0.42);
    float macroCloud = macroGrad.x;

    vec2 pOrb = vec2(cos(phiKep + logR * mix(1.85, 1.35, farBlend)), sin(phiKep + logR * mix(1.85, 1.35, farBlend))) * (2.6 + 0.75 * logR)
              + vec2(logR * 11.0, -logR * 7.6) + wOff * 0.56;
    float fibMed = softFiber(pOrb * 1.18 + vec2(macroCloud * 0.40, -macroCloud * 0.30));
    float fibFine = softFiber(pOrb * 2.60 - wOff * 0.42 + vec2(fibMed * 0.42, -fibMed * 0.32));

    vec2 pCloud = vec2(cos(phiKep + logR * 0.90), sin(phiKep + logR * 0.90)) * (3.8 + 1.10 * logR)
                + vec2(logR * 5.2, -logR * 3.8) + wOff * 0.85;
    float billowBase = cloudBillow(pCloud * 0.85, wOff * 0.90);
    float billowSub = cloudBillow(pCloud * 1.92 + vec2(3.1, -1.9), -wOff * 0.65 + vec2(billowBase * 0.45, -billowBase * 0.35));
    float billowCloud = pow(clamp(mix(billowBase, billowSub, 0.46), 0.0, 1.0), 1.20);

    float grazing = smoothstep(0.032, 0.16, abs(rayDir.y));
    bool isLowerArch = (crossIdx >= 1 && rayDir.y > 0.0);
    float backHemi = smoothstep(0.55, -1.25, hit.z) * farBlend;
    float backOuterEase = 1.0 - 0.85 * smoothstep(4.0, 8.2, r);
    float upperArchMask = (crossIdx == 0) ? backHemi * backOuterEase : 0.0;
    float farArchDrop = isLowerArch
        ? exp(-max(r - 1.58, 0.0) * 0.86)
        : (crossIdx >= 1
            ? exp(-max(r - 1.62, 0.0) * 1.04)
            : mix(1.0, exp(-max(r - 1.64, 0.0) * 0.46), upperArchMask));
    float farDampExt = (crossIdx == 0)
        ? smoothstep(-16.0, 2.5, hit.z) * grazing * mix(1.0, farArchDrop, upperArchMask)
        : farArchDrop * smoothstep(0.11, 0.34, abs(rayDir.y));
    float farDampPlunge = (crossIdx == 0)
        ? grazing
        : exp(-max(r - 9.5, 0.0) * 0.07) * smoothstep(0.015, 0.10, abs(rayDir.y));
    float farDamp = mix(farDampExt, farDampPlunge, plungeMix);
    float bendAlias = smoothstep(mix(4.6, 3.6, plungeMix), mix(3.2, 1.6, plungeMix), bendSoFar);
    float ringSmooth = ((crossIdx <= 1) ? farDamp : farDamp * exp(-float(crossIdx - 1) * 1.85)) * bendAlias;

    float closeZoom = smoothstep(1.6, 7.0, uZoom);
    float detailDamp = ((crossIdx == 0) ? mix(0.25, 1.0, smoothstep(0.025, 0.12, abs(rayDir.y))) : exp(-float(crossIdx - 1) * 0.85) * smoothstep(0.035, 0.16, abs(rayDir.y))) * bendAlias;
    float deepDive = smoothstep(1.5, 5.5, uZoom) * detailDamp;

    float deepBillow = billowCloud;
    float deepFil = mix(fibMed, fibFine, 0.50);
    if (deepDive > 0.02) {
        float l2z = clamp(log2(max(uZoom, 1.5) / 1.5), 0.0, 36.0);
        float wA = 0.5 - 0.5 * cos(l2z * 3.14159265);
        float octA = mod(floor(l2z * 0.5) * 2.0, 7.0);
        float octB = mod(floor((l2z - 1.0) * 0.5) * 2.0 + 1.0, 7.0);
        float sA = pow(2.0, octA);
        float sB = pow(2.0, octB);
        float cA = cloudBillow(pCloud * (1.05 * sA), wOff * 0.62);
        float cB = cloudBillow(pCloud * (1.05 * sB), wOff * 0.62);
        deepBillow = pow(clamp(mix(cB, cA, wA), 0.0, 1.0), 1.20);
        float fA = softFiber(pOrb * (1.20 * sA) + wOff * 0.45);
        float fB = softFiber(pOrb * (1.20 * sB) + wOff * 0.45);
        deepFil = smoothstep(0.08, 0.92, mix(fB, fA, wA));
    }

    float strandMix = mix(fibMed * 0.65 + fibFine * 0.35, deepFil, deepDive * 0.78);
    float cloudMix = mix(billowCloud, billowCloud * 0.40 + deepBillow * 0.60, deepDive * 0.84);

    // Nolan-calibrated silk: silky smooth inner/lensed rings grading outward into fine powdery fibrous wisps
    float archSilkMix = (crossIdx == 0) ? 1.0 : exp(-max(r - 2.30, 0.0) * 0.58) * ((crossIdx >= 2) ? 0.15 : 1.0);
    float silkPhase = logR * 23.0 + curlField.x * 2.2 - curlVel.x * 0.55 - mod(uTime * 0.35, 6.2831853);
    float silkBase = pow(0.5 + 0.5 * sin(silkPhase + sin(phiBase * 2.0 + curlField.x * 1.1)), 1.65);
    float silkHi = pow(0.5 + 0.5 * sin(logR * 36.0 + curlVel.y * 1.4 + macroCloudSeed(pShear) - mod(uTime * 0.55, 6.2831853)), 1.85);
    float silkContrastMask = smoothstep(1.8, 5.2, r) * 0.55 + 0.25;
    float silkRibbons = mix(0.66, silkBase, (0.14 + 0.86 * farDamp) * archSilkMix * silkContrastMask) * 0.64
                      + mix(0.58, silkHi, farDamp * archSilkMix * silkContrastMask) * 0.36;

    float organicLane = smoothstep(0.14, 0.88, softFiber(vec2(cos(phiKep) * 1.4 + logR * 12.0, sin(phiKep) * 1.4 - logR * 8.5) + wOff * 0.55));
    float curFilW = (crossIdx == 1) ? 0.56 : mix(0.62, 0.34, closeZoom);
    float wispClose = mix(cloudMix, cloudMix * (1.0 - curFilW) + strandMix * curFilW, 0.38 + 0.62 * ringSmooth);
    wispClose = mix(wispClose, wispClose * 0.66 + organicLane * 0.34, ((crossIdx == 1) ? 0.52 : 0.34) * farDamp);

    // Subtle fine powdery texture ramping gently outward (smooth core, delicately textured outer wing like Nolan IMAX)
    float outerTexWeight = smoothstep(2.6, 8.2, r);
    float wispFar = mix(0.70, smoothstep(0.14, 0.90, mix(fibMed, fibFine, 0.58 * farDamp)), (0.18 + 0.56 * outerTexWeight) * farDamp);
    float wispDetail = mix(wispClose, wispFar, farBlend);

    float cloudMaskFar = smoothstep(0.04, 0.72, macroCloud * 0.68 + 0.32 * smoothstep(2.2, 6.5, r));
    cloudMaskFar = mix(0.78, cloudMaskFar, smoothstep(2.5, 9.5, r));
    float macroFloor = mix(mix(0.76, 0.38, closeZoom), 0.84, smoothstep(7.5, 2.0, r)) * (1.0 - smoothstep(9.2, rOut, r));
    float cloudMaskClose = mix(macroFloor, 1.0, smoothstep(0.08, 0.80, macroCloud));
    float cloudMask = mix(cloudMaskClose, cloudMaskFar, farBlend);

    float dustKnots = pow(clamp(wispFar * (0.50 + 0.50 * macroCloud), 0.0, 1.0), 2.1) * farDamp * outerTexWeight;
    float farWispBlend = mix(0.16, 0.62, smoothstep(2.2, 8.0, r));
    float rawFar = mix(cloudMaskFar, cloudMaskFar * (0.56 + 0.44 * wispFar + 0.38 * silkRibbons + 0.24 * dustKnots), farWispBlend);
    if (crossIdx == 0 && r > 3.2 && farBlend > 0.05) {
        float th = mod(phiBase, 6.2831853);
        float streak = softFiber(vec2(th * 4.2, logR * 17.5 + wOff.x * 0.36));
        if (th < 0.35 || th > 5.9331853) {
            float sB = softFiber(vec2((th - 6.2831853) * 4.2, logR * 17.5 + wOff.x * 0.36));
            streak = mix(streak, sB, th / 6.2831853);
        }
        streak = mix(0.62, streak, farDamp);
        rawFar *= mix(1.0, 0.82 + 0.34 * smoothstep(0.18, 0.88, streak), smoothstep(3.2, 7.5, r) * farBlend);
    }

    float rawClose = mix(cloudMaskClose, cloudMaskClose * (0.52 + 0.68 * wispClose + 0.26 * cloudMix), mix(0.32, 0.72, closeZoom));
    float rawSmoky = mix(rawClose, rawFar, farBlend);

    float rimTurb = ((macroCloud - 0.5) * 0.20 + (wispDetail - 0.5) * 0.14) * mix(0.18, 1.0, closeZoom);
    float plungeMask = smoothstep(1.42, rISCO + 0.24, r);
    float innerEdgeClose = smoothstep(mix(1.36, 1.24, plungeMix) + rimTurb, mix(1.64, 1.72, plungeMix) + rimTurb * 0.45, r);
    float innerEdgeFar = mix(plungeMask * 0.24, 1.0, smoothstep(rISCO - 0.10, rISCO + 0.32, r));
    float innerEdge = mix(innerEdgeClose, innerEdgeFar, farBlend);

    float rEdge = rOut * (0.78 + 0.20 * macroCloud);
    float outerFadeClose = pow(max(1.0 - smoothstep(mix(7.0, 7.8, closeZoom), rOut * mix(0.94, 1.0, closeZoom), r), 0.0), mix(1.85, 1.35, closeZoom));
    float outerFadeFar = pow(max(1.0 - smoothstep(rOut * 0.32, rEdge, r), 0.0), 1.65);
    float outerFade = mix(outerFadeClose, outerFadeFar, farBlend);

    float veilPow = mix(mix(1.10, 1.18, closeZoom), 1.16, farBlend);
    float dustVeil = mix(mix(0.32, 0.18, farBlend), mix(1.70, 1.72, farBlend), pow(max(rawSmoky, 0.0), veilPow));

    // Close/mid: wider luminous cream-peach core; Far (1x): Nolan sweeping silky disk
    float pageThorne = max(1.0 - sqrt(rISCO / max(r, rISCO)), 0.0) / pow(max(r / rISCO, 1.0), 2.85);
    float ptNorm = pageThorne * 5.8;
    float radialPlunge = max(ptNorm, exp(-max(r - rISCO, 0.0) * 0.14) * 0.64);
    float radialClose = mix(ptNorm, radialPlunge, closeZoom);

    float ntStressFar = max(1.0 - sqrt(1.22 / max(r, 1.22)), 0.0) / pow(max(r / rISCO, 1.0), 0.72);
    float radialCoreFar = exp(-(r - rISCO) * 0.19);
    float radialTailFar = exp(-(r - rISCO) * 0.125) * 0.42;
    float radialFrontFar = mix(radialCoreFar, max(radialCoreFar, radialTailFar), smoothstep(7.0, 12.0, r));
    float radialUpperFar = exp(-max(r - rISCO, 0.0) * 0.54) * 0.84;
    float radialEnvFar = (crossIdx == 0)
        ? mix(radialFrontFar, radialUpperFar, upperArchMask)
        : exp(-max(r - rISCO, 0.0) * (isLowerArch ? 0.70 : 0.74)) * (isLowerArch ? 0.88 : 0.80);
    float outerFeatherFar = (crossIdx == 0)
        ? mix(1.0, 0.34 + 0.80 * cloudMaskFar, smoothstep(rISCO + 2.8, rOut * 0.60, r) * (1.0 - upperArchMask * 0.62))
        : 1.0;
    float iscoFrontFar = ntStressFar * 0.88 + exp(-pow((r - (rISCO + 0.28)) / 0.68, 2.0)) * 0.16;
    float iscoArchFar = exp(-pow((r - (rISCO + 0.18)) / 0.38, 2.0)) * 0.24;
    float iscoUpperFar = exp(-pow((r - (rISCO + 0.20)) / 0.42, 2.0)) * 0.38;
    float iscoBoostFar = (crossIdx == 0)
        ? mix(iscoFrontFar, iscoUpperFar, upperArchMask)
        : iscoArchFar;

    float densClose = innerEdge * outerFade * radialClose * dustVeil;
    float densFar = innerEdge * outerFade * outerFeatherFar * (radialEnvFar * dustVeil * 1.26 + iscoBoostFar * (0.62 + 0.38 * cloudMaskFar));
    float density = mix(densClose, densFar, farBlend);

    float cloudCrest = smoothstep(0.40, 0.88, wispClose * 0.56 + cloudMix * 0.44);
    float darkFold = pow(clamp(1.0 - wispClose * 0.58 - cloudMix * 0.42, 0.0, 1.0), 1.65) * mix(0.10, 0.36, closeZoom) * smoothstep(2.4, 4.8, r) * (1.0 - farBlend);
    if (crossIdx >= 1) darkFold *= 0.45;
    float darkLaneFar = (1.0 - cloudMaskFar) * (0.28 + 0.52 * wispFar) * smoothstep(3.8, 12.5, r) * farBlend;

    float impactHeat = 0.0;
    if (connActive > 0.01) {
        float impR = length(connImpactXZ);
        float impAng = atan(connImpactXZ.y, connImpactXZ.x);
        float impDist = length(hit.xz - connImpactXZ);
        float winImp = streamWindow(0.38, uConnRange);
        float impactFlare = exp(-(impDist * impDist) / 3.4) * (0.55 + 0.45 * wispDetail) * winImp;

        float dAng = mod(ang - impAng + 6.2831853, 6.2831853);
        float sWake = 0.36 + clamp(dAng / 2.35, 0.0, 1.0) * 0.64;
        float winWake = streamWindow(sWake, uConnRange);
        float surgeHead = exp(-pow((sWake - (uConnRange.y - 0.03)) / 0.07, 2.0)) * (1.0 - smoothstep(0.92, 1.04, uConnRange.y)) * step(0.02, uConnRange.y);
        float surgeTail = exp(-pow((sWake - (uConnRange.x + 0.03)) / 0.07, 2.0)) * smoothstep(0.01, 0.15, uConnRange.x) * (1.0 - smoothstep(0.96, 1.05, uConnRange.x));
        float wakeEnv = smoothstep(0.0, 0.22, dAng) * exp(-pow(dAng / 1.75, 1.65)) * (1.0 - smoothstep(1.60, 2.65, dAng));
        float rSpiral = mix(impR, rISCO + 0.64, smoothstep(0.0, 2.25, dAng));
        float wSpiral = mix(0.92, 1.95, smoothstep(0.0, 1.90, dAng));
        float dr = (r - rSpiral) / wSpiral;
        float spiralWake = exp(-dr * dr) * wakeEnv * mix(0.45 + 0.55 * wispDetail, (0.35 + 0.65 * silkRibbons) * (0.45 + 0.55 * wispFar), farBlend)
                         * (winWake + 0.55 * (surgeHead + surgeTail));

        float accreteBoost = (impactFlare * mix(0.95, 1.18, farBlend) + spiralWake * mix(0.75, 0.96, farBlend)) * connActive;
        density += accreteBoost * innerEdge;
        impactHeat = clamp((impactFlare * mix(0.50, 0.68, farBlend) + spiralWake * mix(0.36, 0.44, farBlend)) * connActive, 0.0, 0.84);
    }

    float silkSpec = (pow(clamp(silkRibbons * wispFar, 0.0, 1.0), 2.1) + dustKnots * 0.34) * radialCoreFar * outerFade * farBlend;

    vec3 vDir = normalize(vec3(hit.z, 0.0, -hit.x));
    float gravShift = sqrt(max(1.0 - 1.00 / max(r, 1.02), 0.04));
    float beta = clamp(sqrt(0.46 / max(r, 1.05)), 0.0, 0.52);
    float gammaInv = sqrt(max(1.0 - beta * beta, 0.25));
    float mu = dot(vDir, -rayDir);
    float g = clamp((gravShift * gammaInv) / max(1.0 - mu * beta * 0.68, 0.36), 0.44, 1.62);
    float doppler = clamp(pow(g, mix(1.15, 1.26, farBlend)), 0.64, 1.54);

    // Keep close-up foreground radiant cream-peach out to r~4.2 so deep orange/amber stays cleanly near bottom/outer rim
    float innerZone = exp(-max(r - 1.50, 0.0) * 0.62);
    float leftCoreHot = mix(1.0, 1.22, smoothstep(2.0, -2.5, hit.x) * closeZoom);
    float tempRadial = pow(max(2.90 / max(r, 2.90), 0.0), 0.56);
    float tempClose = clamp(
        (tempRadial * 0.58 + innerZone * 0.42 * leftCoreHot) * (0.76 + 0.24 * gravShift)
        + (doppler - 0.94) * 0.16 + cloudCrest * mix(0.14, 0.24, closeZoom) + impactHeat - darkFold * 0.18
        + ((crossIdx == 1) ? 0.08 * closeZoom : 0.0),
        0.0, 1.0
    );
    // Nolan Gargantua color curve: luminous warm cream-white inner zone grading into silky peach-orange outer stream
    float innerSilk = smoothstep(5.6, 1.65, r);
    float tempFar = clamp(
        (smoothstep(rOut * 0.48, rISCO + 0.16, r) * 0.52 + innerSilk * 0.24 + ntStressFar * 0.12) * (0.72 + 0.28 * gravShift)
        + (doppler - 0.94) * 0.22 + wispFar * 0.12 + impactHeat + silkSpec * 0.22 - darkLaneFar * 0.16
        - 0.015 * upperArchMask,
        0.0, 1.0
    );
    float temp = mix(tempClose, tempFar, farBlend);

    float lowerFar = isLowerArch ? clamp(farBlend * 2.8, 0.0, 1.0) : 0.0;
    float archOuterClose = (crossIdx == 0) ? 1.0 : exp(-max(r - mix(mix(1.90, 2.22, lowerFar), 7.20, plungeMix), 0.0) * mix(mix(0.46, 0.28, lowerFar), 0.022, plungeMix));
    float archOuterUpper = mix(1.0, exp(-max(r - 1.70, 0.0) * 0.42), upperArchMask);
    float archOuterFar = (crossIdx == 0) ? archOuterUpper : exp(-max(r - (isLowerArch ? 1.66 : 1.68), 0.0) * (isLowerArch ? 0.62 : 0.68));
    float archOuter = mix(archOuterClose, archOuterFar, farBlend);
    float lensBoostFar = (crossIdx == 0)
        ? mix(1.12, 0.90, upperArchMask)
        : ((crossIdx == 1) ? (isLowerArch ? 0.86 : 0.78) : (isLowerArch ? 0.54 : 0.46));
    float lensBoost = mix((crossIdx == 0) ? 1.0 : ((crossIdx == 1) ? mix(0.76, 1.36, plungeMix) : 0.42), lensBoostFar, farBlend)
                    * mix(1.0, 1.26, lowerFar);

    vec3 c = blackbodyPlanck(temp);
    if (farBlend > 0.01) {
        // Silky cream-peach core glow + soft apricot-amber outer haze matching Nolan reference
        float coreClean = smoothstep(0.58, 0.96, temp) * smoothstep(4.8, 1.65, r);
        vec3 cNolan = mix(c, vec3(1.00, 0.93, 0.82), coreClean * 0.48);
        float wingScatter = smoothstep(7.2, 18.5, r) * (1.0 - smoothstep(0.40, 0.76, temp));
        vec3 prismCol = spectralSilk(curlField.x * 0.62 + logR * 0.28 + silkRibbons * 0.18);
        cNolan = mix(cNolan, cNolan * 0.88 + prismCol * 0.12, wingScatter * (0.06 + 0.10 * silkRibbons));
        cNolan *= mix(vec3(1.0), vec3(0.62, 0.42, 0.30), darkLaneFar * 0.30);
        c = mix(c, cNolan, farBlend);
    }
    c *= mix(vec3(1.0), vec3(0.76, 0.54, 0.38), darkFold * 0.30);
    c *= tintMul;

    float slabBody = exp(-(r - rISCO) * 0.14) + radialClose * 0.95;
    float opticalSlab = innerEdge * outerFade * slabBody * (1.05 + 0.65 * rawSmoky);
    float alphaFrontClose = clamp(1.0 - exp(-opticalSlab * mix(7.6, 3.4, smoothstep(7.5, 11.8, r))), 0.0, 0.998);
    float alphaFrontFar = clamp(1.0 - exp(-(density + darkLaneFar * 0.22) * mix(1.56, 1.24, upperArchMask)), 0.0, mix(0.94, 0.82, upperArchMask));
    float alphaFront = mix(alphaFrontClose, alphaFrontFar, farBlend);

    float alphaBackClose = clamp(density * archOuter * mix(0.58, 0.76, plungeMix) * mix(1.0, 1.16, lowerFar), 0.0, mix(0.86, 0.92, plungeMix)) * smoothstep(0.015, 0.11, abs(rayDir.y));
    float alphaBackFar = clamp(density * archOuter * (isLowerArch ? 0.28 : 0.25), 0.0, isLowerArch ? 0.56 : 0.50);
    float alphaBack = mix(alphaBackClose, alphaBackFar, farBlend);
    float alpha = (crossIdx == 0) ? alphaFront : alphaBack;

    float frontVis = (crossIdx == 0) ? mix(1.0, mix(1.15, 1.28, farBlend), smoothstep(-1.5, 1.8, hit.z)) : 1.0;
    float leftWingLift = 1.0 + 0.08 * farBlend * smoothstep(1.5, -6.0, hit.x) * smoothstep(6.0, 11.5, r) * (1.0 - smoothstep(16.0, rOut, r));
    float closeExpoScale = mix(1.08, 1.52, farBlend);
    float archGlowAtten = (crossIdx == 0) ? (1.0 - 0.26 * upperArchMask) : (isLowerArch ? mix(1.0, 0.72, farBlend) : mix(1.0, 0.42, farBlend));
    float throatGlow = 1.0 + mix(mix(1.25, 2.35, closeZoom), 0.95, farBlend) * archGlowAtten * innerZone * leftCoreHot * (0.54 + 0.46 * wispDetail);
    float troughCut = 1.0 - 0.14 * darkFold;
    float bendAliasGate = (crossIdx == 0)
        ? mix(1.0, smoothstep(5.4, 3.2, bendSoFar), farBlend)
        : mix(1.0, smoothstep(4.2, 2.5, bendSoFar), farBlend);
    vec3 emit = c * (density + silkSpec * 0.24) * troughCut * archOuter * doppler * lensBoost * frontVis * leftWingLift * throatGlow * closeExpoScale * bendAliasGate;
    return vec4(emit, alpha * bendAliasGate);
}

vec3 cubicBezierSigned(vec2 p, vec2 a, vec2 b, vec2 c, vec2 d) {
    float bestD2 = 1e20;
    float bestT = 0.0;
    float bestSign = 1.0;
    const int N = 16;
    vec2 prev = a;
    for (int i = 1; i <= N; i++) {
        float t = float(i) / float(N);
        float u = 1.0 - t;
        float u2 = u * u;
        float t2 = t * t;
        vec2 cur = (u2 * u) * a + (3.0 * u2 * t) * b + (3.0 * u * t2) * c + (t2 * t) * d;
        vec2 pa = p - prev;
        vec2 ba = cur - prev;
        float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
        vec2 diff = pa - ba * h;
        float d2 = dot(diff, diff);
        if (d2 < bestD2) {
            bestD2 = d2;
            bestT = (float(i - 1) + h) / float(N);
            bestSign = (ba.x * pa.y - ba.y * pa.x >= 0.0) ? 1.0 : -1.0;
        }
        prev = cur;
    }
    return vec3(sqrt(bestD2) * bestSign, bestT, sqrt(bestD2));
}

vec3 evalTidalWisp(vec2 px, vec2 centerPx, vec2 starPx, vec2 diskEdge, vec2 diskVel, float zoom, vec3 tintMul, vec2 connRange) {
    float chordLen = max(length(diskEdge - starPx), 1.0);
    vec2 dirEdge = normalize(diskEdge - starPx);
    vec2 toBh = normalize(centerPx - starPx);
    vec2 p1 = starPx + normalize(mix(toBh, dirEdge, 0.62)) * (chordLen * 0.34);
    vec2 p2 = diskEdge - diskVel * (chordLen * 0.28);
    vec2 p3 = diskEdge + diskVel * (chordLen * 0.48);

    vec2 mn = min(min(starPx, p1), min(p2, p3)) - vec2(56.0 * zoom);
    vec2 mx = max(max(starPx, p1), max(p2, p3)) + vec2(56.0 * zoom);
    if (px.x < mn.x || px.x > mx.x || px.y < mn.y || px.y > mx.y) return vec3(0.0);

    vec3 bInfo = cubicBezierSigned(px, starPx, p1, p2, p3);
    float sDist = bInfo.x;
    float t = bInfo.y;

    float sPipe = t * 0.56;
    float win = streamWindow(sPipe, connRange);
    float headFlare = exp(-pow((sPipe - (connRange.y - 0.02)) / 0.055, 2.0)) * (1.0 - smoothstep(0.86, 1.02, connRange.y)) * step(0.015, connRange.y);
    float tailFlare = exp(-pow((sPipe - (connRange.x + 0.02)) / 0.065, 2.0)) * smoothstep(0.01, 0.14, connRange.x) * (1.0 - smoothstep(0.92, 1.04, connRange.x));
    if (win + headFlare + tailFlare <= 0.002) return vec3(0.0);

    float flow = t * (5.2 + 3.0 * t) - mod(uTime * 0.92, 600.0);
    vec3 gFlow = fbmGrad2(vec2(flow, sDist * 0.045));
    float warp1 = gFlow.x;
    float warp2 = clamp(0.5 + gFlow.y * 0.14 - gFlow.z * 0.10, 0.0, 1.0);

    float rootLock = smoothstep(0.0, 0.12, t);
    float envEnd = 1.0 - smoothstep(0.40, 0.96, t);
    float midBell = sin(clamp(t, 0.0, 1.0) * 3.14159);
    float zScale = max(0.75, zoom * 0.95);

    float waveS = ((warp1 - 0.5) * 6.0 * midBell + (warp2 - 0.5) * 3.6 * smoothstep(0.15, 0.78, t)) * rootLock;
    float dCore = sDist - waveS * 0.45;
    float widthCurve = mix(1.85, 1.0, smoothstep(0.0, 0.20, t)) * mix(1.0, 3.8, smoothstep(0.32, 0.90, t));
    float coreW = widthCurve * zScale;
    float coreFade = 1.0 - smoothstep(0.28, 0.74, t) * 0.68;
    float coreThread = exp(-(dCore * dCore) / max(coreW * coreW, 0.35))
                     * (0.58 + 0.42 * smoothstep(0.16, 0.86, warp1)) * coreFade;

    float filaments = 0.0;
    float braidAmp = mix(1.0, 5.4, smoothstep(0.16, 0.82, t)) * zScale;
    float phaseShift = mod(uTime * 2.2, 62.831853);
    for (int k = 0; k < 3; k++) {
        float fk = float(k);
        float braidOff = sin(t * 8.5 - phaseShift + fk * 2.094395) * braidAmp;
        float df = dCore - braidOff * (0.68 + 0.32 * warp1);
        float wf = mix(0.85, 3.40, smoothstep(0.15, 0.88, t)) * zScale;
        float shred = smoothstep(0.16, 0.86, vnoise(vec2(flow * (1.15 + 0.18 * fk) + fk * 2.1, sDist * 0.068 + fk)));
        filaments += exp(-(df * df) / max(wf * wf, 0.30)) * shred * 0.48;
    }
    filaments *= smoothstep(0.03, 0.20, t);

    float wakeW = mix(3.2, 14.5, smoothstep(0.15, 0.88, t)) * zScale;
    float wake = exp(-(dCore * dCore) / max(wakeW * wakeW, 1.0)) * smoothstep(0.18, 0.86, warp1) * 0.28;
    float sparkW = max(coreW * 1.45, 0.9);
    float spark = exp(-(dCore * dCore) / (sparkW * sparkW)) * (headFlare * 1.35 + tailFlare * 1.15);

    vec3 colStar = vec3(1.00, 0.94, 0.80);
    vec3 colMid  = vec3(1.00, 0.72, 0.32);
    vec3 colDisk = vec3(0.96, 0.50, 0.14);

    vec3 coreCol = mix(colStar, colMid, smoothstep(0.18, 0.65, t));
    vec3 bodyCol = mix(colStar, mix(colMid, colDisk, smoothstep(0.24, 0.76, t)), smoothstep(0.04, 0.48, t));
    vec3 outCol = (coreCol * (coreThread * 0.72 + spark * 0.95) + bodyCol * (filaments * 0.82 + wake)) * win
                + coreCol * (exp(-(dCore * dCore) / max(coreW * coreW * 2.8, 1.0)) * (headFlare * 0.90 + tailFlare * 0.70));

    return outCol * tintMul * envEnd;
}

void main() {
    float w = clamp(uWarp, 0.0, 1.0);
    if (w <= 0.001) {
        fragColor = texture(uTex, sampUv(vTexCoord));
        return;
    }

    vec2 res = max(uItemSize, vec2(1.0));
    vec2 px = vTexCoord * res;
    vec2 relPx = px - uCenterPx;
    float minDim = min(res.x, res.y);
    float rawZoom = max(uZoom, 0.015);
    float effZoom = clamp(rawZoom, 0.015, 1.0e8);
    float farSpan = 1.0 - smoothstep(1.65, 3.80, effZoom);
    float farBlend = 0.36 * (1.0 - smoothstep(2.20, 4.10, effZoom));

    // Subtle Wallust harmony (14%) preserving physical blackbody & deep-space gamut
    float maxT = max(0.001, max(uTint.r, max(uTint.g, uTint.b)));
    vec3 tintMul = mix(vec3(1.0), uTint / maxT, 0.14);

    float zClose = log(max(effZoom, 1.0));
    float camDist = (effZoom <= 1.0)
        ? clamp(24.5 * pow(effZoom, -0.45), 24.5, 52.0)
        : 1.26 + 23.24 * exp(-zClose * 0.68) / (1.0 + 0.08 * zClose);
    float outBlend = smoothstep(1.0, 0.22, effZoom);
    float approach = (effZoom > 1.0) ? smoothstep(22.0, 4.5, camDist) : 0.0;
    float closePlunge = (effZoom > 1.0) ? smoothstep(7.8, 2.6, camDist) : 0.0;
    float horizonDive = (effZoom > 1.0) ? smoothstep(2.35, 1.40, camDist) : 0.0;
    float plungeMix = smoothstep(4.2, 1.70, camDist);
    float deepSing = smoothstep(1.85, 1.32, camDist);

    float tiltAng = uTiltRad + 0.175 * (1.0 - 0.76 * closePlunge);
    float ct = cos(tiltAng);
    float st = sin(tiltAng);
    vec2 rotPx = vec2(relPx.x * ct - relPx.y * st, relPx.x * st + relPx.y * ct);
    vec2 scNorm = rotPx / (minDim * 0.5);
    vec2 sc = scNorm / effZoom;

    float camPitch = mix(mix(0.094, 0.140, outBlend), 0.070, approach);
    camPitch = mix(camPitch, 0.048, closePlunge * 0.85);
    camPitch = mix(camPitch, 0.072, horizonDive * 0.65);
    vec3 camPos = vec3(0.0, sin(camPitch) * camDist, cos(camPitch) * camDist);

    vec3 rHat = normalize(camPos);
    vec3 phiHat = normalize(vec3(camPos.z, 0.0, -camPos.x));

    float camAz = approach * 0.16 + closePlunge * 0.40 - horizonDive * 0.05;
    float aimDown = closePlunge * 0.064 - horizonDive * 0.038;
    vec3 worldUp = vec3(0.0, 1.0, 0.0);
    vec3 forward = normalize(-rHat * cos(camAz) + phiHat * sin(camAz) - worldUp * aimDown);
    vec3 camRight = normalize(cross(forward, worldUp));
    vec3 camUp = normalize(cross(camRight, forward));

    float optZoom = max(effZoom / 52.0, 1.0);
    float fovFar = mix(0.60, 0.67, farSpan);
    float viewHalfAngle = (effZoom <= 1.0)
        ? (24.5 * 0.67) / (camDist * effZoom)
        : mix(fovFar, mix(0.60, 0.74, closePlunge), 1.0 - farSpan) / (1.0 + 0.30 * log(optZoom));
    vec3 rdEye = normalize(forward + (camRight * scNorm.x - camUp * scNorm.y) * viewHalfAngle);

    float gravStrength = mix(0.18, 1.0, w);
    float vRadStat = sqrt(min(gravStrength / max(camDist, 0.1), 0.99));
    float vSpeed = clamp(mix(vRadStat, 0.56, horizonDive), 0.001, 0.68);
    float sinLag = 0.28 * closePlunge * (1.0 - 0.35 * horizonDive);
    vec3 vRel = normalize(rHat * sqrt(max(0.01, 1.0 - sinLag * sinLag)) - phiHat * sinLag) * vSpeed;

    float bObs = length(vRel);
    vec3 bDir = vRel / max(bObs, 1e-6);
    float gamObs = inversesqrt(max(1.0 - bObs * bObs, 1e-5));
    float rpObs = dot(rdEye, bDir);
    vec3 rperpObs = rdEye - bDir * rpObs;
    float lorDenom = max(1.0 - bObs * rpObs, 1e-4);
    vec3 rdRain = normalize(bDir * ((rpObs - bObs) / lorDenom) + rperpObs / (gamObs * lorDenom));

    float kLT = 0.16 * gravStrength;
    float denomCamW = camDist * camDist * camDist + 0.30;
    vec3 Vcam = -rHat * sqrt(gravStrength / camDist) + vec3(camPos.z, 0.0, -camPos.x) * (kLT / denomCamW);
    vec3 nhat = -rdRain;
    float gSky = 1.0 / max(abs(gamObs * lorDenom * (1.0 + dot(nhat, Vcam))), 0.15);

    vec3 hVec = cross(camPos, rdEye);
    float h2 = dot(hVec, hVec);
    float spinProj = clamp(hVec.y / max(sqrt(h2), 0.5), -1.0, 1.0);
    float critR = 1.50 + 0.12 * spinProj;

    vec2 connImpactXZ = vec2(0.0);
    vec2 connDiskPx = uCenterPx;
    vec2 connDiskVel = vec2(-ct, st);
    float connAct = (uConnActive > 0.01 && w > 0.02) ? uConnActive * w : 0.0;
    if (connAct > 0.001) {
        vec2 relStar = uConnPos - uCenterPx;
        vec2 rotStar = vec2(relStar.x * ct - relStar.y * st, relStar.x * st + relStar.y * ct);
        vec2 scStar = rotStar / (minDim * 0.5 * effZoom);
        float starAz = atan(scStar.y * 1.45, scStar.x);
        float impAng = starAz + mix(0.34, 0.24, farSpan);
        float impR = mix(5.2, 6.2, farSpan);
        connImpactXZ = vec2(cos(impAng), sin(impAng)) * impR;

        vec3 imp3D = vec3(connImpactXZ.x, 0.0, connImpactXZ.y);
        vec3 vCam = imp3D - camPos;
        float fwd = max(dot(vCam, forward), 0.1);
        vec2 scImp = vec2(dot(vCam, camRight), -dot(vCam, camUp)) / (fwd * viewHalfAngle);
        scImp *= (1.0 + mix(1.05, 1.38, farSpan) / impR);
        vec2 rotImp = scImp * (minDim * 0.5);
        connDiskPx = uCenterPx + vec2(rotImp.x * ct + rotImp.y * st, -rotImp.x * st + rotImp.y * ct);

        vec3 radDir3D = vec3(cos(impAng), 0.0, sin(impAng));
        vec3 orbDir3D = vec3(-sin(impAng), 0.0, cos(impAng));
        vec3 imp3D2 = imp3D + normalize(orbDir3D * 0.86 - radDir3D * 0.42) * 0.65;
        vec3 vCam2 = imp3D2 - camPos;
        float fwd2 = max(dot(vCam2, forward), 0.1);
        vec2 scImp2 = vec2(dot(vCam2, camRight), -dot(vCam2, camUp)) / (fwd2 * viewHalfAngle);
        scImp2 *= (1.0 + mix(1.05, 1.38, farSpan) / max(length(imp3D2), 1.0));
        vec2 rotImp2 = scImp2 * (minDim * 0.5);
        vec2 diskPx2 = uCenterPx + vec2(rotImp2.x * ct + rotImp2.y * st, -rotImp2.x * st + rotImp2.y * ct);
        connDiskVel = normalize(diskPx2 - connDiskPx);
    }

    vec3 diskAcc = vec3(0.0);
    float trans = 1.0;
    float minR = camDist;
    float bendAcc = 0.0;
    bool hitHorizon = false;
    int crossCount = 0;

    float rsExtHit = mix(0.35, 1.02, w);
    float rSingKill = min(0.22, camDist * 0.32);
    float rExit = max(36.0, camDist * 1.15);
    vec3 pos = camPos;
    float lapse0 = sqrt(max(1.0 - gravStrength / max(camDist, 1.02), 0.04));
    vec3 vel = rHat * dot(rdEye, rHat) + (rdEye - rHat * dot(rdEye, rHat)) / lapse0;
    nhat = -rdEye;

    if (!(camDist > 13.0 && h2 > 660.0)) {
        hitHorizon = true;
        vec3 spinJ = vec3(0.0, -mix(0.28, 0.42, farSpan) * gravStrength * gravStrength, 0.0);
        for (int i = 0; i < 72; i++) {
            float r2 = dot(pos, pos);
            float r = sqrt(max(r2, 1e-4));
            minR = min(minR, r);

            if (r < rSingKill || r <= rsExtHit || (r < 1.16 * gravStrength && dot(pos, vel) < 0.0 && i > 58)) {
                hitHorizon = true;
                break;
            }

            // Exact Schwarzschild Binet null geodesic d2x/dl2 = -1.5 * rs * |x x v|^2 / r^5 * x + Kerr frame drag
            vec3 L = cross(pos, vel);
            float lh2 = dot(L, L);
            vec3 aSchw = -(1.5 * gravStrength * lh2 / max(r2 * r2 * r, 1e-4)) * pos;
            vec3 Bg = (spinJ - 3.0 * dot(spinJ, pos) * pos / max(r2, 1e-4)) / max(r2 * r, 1e-3);
            vec3 a0 = aSchw + cross(vel, Bg);

            float vLen = max(length(vel), 1.0);
            float dt = clamp(0.14 * r / vLen, 0.002, 3.20);
            bendAcc += length(a0) * dt / max(dot(vel, vel), 1.0);

            vec3 nextPos = pos + vel * dt + 0.5 * a0 * dt * dt;
            float nr2 = dot(nextPos, nextPos);
            float nr = sqrt(max(nr2, 1e-4));
            vec3 vHalf = vel + a0 * dt;
            vec3 Ln = cross(nextPos, vHalf);
            vec3 a1 = -(1.5 * gravStrength * dot(Ln, Ln) / max(nr2 * nr2 * nr, 1e-4)) * nextPos
                    + cross(vHalf, (spinJ - 3.0 * dot(spinJ, nextPos) * nextPos / max(nr2, 1e-4)) / max(nr2 * nr, 1e-3));
            vec3 nextVel = vel + 0.5 * (a0 + a1) * dt;

            if (crossCount < 2 && ((pos.y > 0.0 && nextPos.y <= 0.0) || (pos.y < 0.0 && nextPos.y >= 0.0))) {
                float tCross = abs(pos.y) / max(abs(pos.y) + abs(nextPos.y), 1e-6);
                vec3 hit = mix(pos, nextPos, tCross) - 0.5 * dt * dt * tCross * (1.0 - tCross) * (0.5 * (a0 + a1));
                float hitR = length(hit.xz);
                if (hitR >= 1.08) {
                    vec3 hitDir = normalize(mix(vel, nextVel, tCross));
                    vec4 ds = sampleDisk(hit, hitDir, crossCount, tintMul, connImpactXZ, connAct, plungeMix, bendAcc, farBlend);
                    if (ds.a > 0.001) {
                        float innerAtten = mix(smoothstep(1.14, 1.54, hitR), smoothstep(1.42, 1.62, hitR), farBlend);
                        diskAcc += trans * ds.rgb * innerAtten;
                        trans *= (1.0 - ds.a * innerAtten);
                        if (trans < 0.04) {
                            hitHorizon = false;
                            break;
                        }
                    }
                    crossCount++;
                }
            }

            if (nr > rExit && dot(nextPos, nextVel) > 0.0) {
                pos = nextPos;
                vel = nextVel;
                hitHorizon = false;
                break;
            }

            if (i == 71 && nr > 1.18 * gravStrength) {
                pos = nextPos;
                vel = nextVel;
                hitHorizon = false;
                break;
            }

            pos = nextPos;
            vel = nextVel;
        }
        if (!hitHorizon) {
            vec3 dirEsc = normalize(vel);
            float pr = length(pos);
            vec3 bTail = pos - dirEsc * dot(pos, dirEsc);
            nhat = -normalize(dirEsc + bTail * (gravStrength / max(pr * pr, 1.0)));
        }

        // Crisp photon sub-ring caustics around shadow limb with smooth anti-aliased horizon edge
        // Crisp Nolan n=1 photon ring line hugging cleanly just outside the obsidian shadow edge
        float phCenter = 1.50 + 0.14 * spinProj + mix(0.0, 0.065, farBlend);
        float shadowGate = (hitHorizon ? 0.0 : 1.0) * smoothstep(critR - 0.04, critR + 0.05, minR);
        float extRingW = 1.0 - smoothstep(4.2, 1.8, camDist);
        float ringSharp = 1.0 / (1.0 + max(effZoom - 2.0, 0.0) * 0.14);
        float phDist = (minR - phCenter) / max(mix(0.042, 0.036, farBlend) * ringSharp, 0.0020);
        float phExt = exp(-phDist * phDist) * extRingW * shadowGate;
        float ein2Ext = exp(-pow((minR - (phCenter - mix(0.068, 0.045, farBlend) * max(ringSharp, 0.08))) / max(mix(0.018, 0.020, farBlend) * ringSharp, 0.0015), 2.0)) * extRingW * shadowGate * mix(0.56, 0.34, farBlend);

        float bendSharp = mix(0.42, 0.28, plungeMix);
        float bendCaustic = exp(-pow((minR - (1.50 + 0.12 * spinProj)) / max(0.045 / (1.0 + 0.08 * optZoom), 0.0025), 2.0)) * exp(-pow(max(3.6 - bendAcc, 0.0) / bendSharp, 2.0)) * shadowGate * mix(0.32, 1.15, plungeMix);
        float bendSub2 = exp(-pow((minR - (1.43 + 0.12 * spinProj)) / max(0.022 / (1.0 + 0.08 * optZoom), 0.0015), 2.0)) * shadowGate * 0.55 * plungeMix;

        float ringAng = atan(rotPx.y, rotPx.x);
        float ringCaustic = 0.84 + 0.16 * sin(ringAng * 5.0 - mod(uTime * 0.68, 6.2831853))
                                   * cos(ringAng * 3.0 - mod(uTime * 1.12, 6.2831853));
        float ringSide = 0.80 + 0.36 * smoothstep(0.55, -0.55, rotPx.x / max(minDim * 0.16, 1.0));
        vec3 phColWarm = mix(vec3(1.00, 0.82, 0.54), vec3(1.00, 0.96, 0.88), smoothstep(0.85, 1.15, ringSide));
        vec3 phCol = mix(phColWarm, vec3(0.92, 0.96, 1.00), deepSing * 0.42);
        float ghostVis = smoothstep(0.06, 0.30, trans);
        float phFarEase = mix(0.70, 1.0, smoothstep(0.8, 2.6, effZoom));
        float phTotal = (phExt * 1.32 + bendCaustic) * (1.0 + 0.85 * horizonDive) + (ein2Ext + bendSub2) * (1.0 + 0.55 * horizonDive) * ghostVis;
        diskAcc += trans * tintMul * phCol * (phTotal * phFarEase * ringSide * ringCaustic * w);

        // Soft warm dusty atmospheric veil outside shadow edge during close plunge
        float coronaProximity = closePlunge * smoothstep(3.2, 1.45, minR) * shadowGate;
        float coronaMask = exp(-max(minR - critR, 0.0) * 0.82);
        diskAcc += trans * mix(vec3(0.14, 0.12, 0.14), vec3(0.96, 0.82, 0.60), exp(-max(minR - critR, 0.0) * 1.4)) * (coronaMask * coronaProximity * 0.22 * w);
    } else {
        vec3 bVec = camPos - rdEye * dot(camPos, rdEye);
        vec3 escDir = normalize(rdEye - bVec * (2.0 * gravStrength / max(h2, 1.0)));
        nhat = -escDir;
    }

    vec3 skyDir = normalize(-nhat);
    vec3 skyDeriv = min(fwidth(skyDir), vec3(0.12));

    vec3 bgCol = vec3(0.0);
    // Defer 3D spherical sky swap until inside r < 2.6 so exterior zoom keeps exact 2D pinpoint stars
    float sky3DBlend = smoothstep(2.6, 1.35, camDist);
    if (!hitHorizon && trans > 0.02) {
        vec3 defl = skyDir - rdEye;
        float deflLen = length(defl);
        vec3 deflSoft = defl / (1.0 + deflLen * 0.85);

        vec2 deflCam = vec2(dot(deflSoft, camRight), -dot(deflSoft, camUp));
        float scLen = length(sc);
        float lensEnv = exp(-pow(scLen / 1.15, 2.0));

        vec2 deflRot = vec2(deflCam.x * ct + deflCam.y * st, -deflCam.x * st + deflCam.y * ct);
        vec2 uvShift = deflRot * (0.075 * lensEnv * w) * vec2(minDim / res.x, minDim / res.y);
        vec2 uvLens = clamp(vTexCoord + uvShift, vec2(0.002), vec2(0.998));

        float dispAmt = clamp(length(uvShift) * 0.018, 0.0, 0.0020) * w;
        vec2 dispDir = (length(relPx) > 0.5) ? normalize(relPx) * dispAmt : vec2(0.0);

        float cr = texture(uTex, sampUv(clamp(uvLens + dispDir, vec2(0.002), vec2(0.998)))).r;
        float cg = texture(uTex, sampUv(uvLens)).g;
        float cb = texture(uTex, sampUv(clamp(uvLens - dispDir, vec2(0.002), vec2(0.998)))).b;
        vec3 warpedDesktop = vec3(cr, cg, cb);

        float voidDark = smoothstep(critR, 3.2, minR);
        float bhVignette = exp(-pow(scLen / 0.90, 1.85));
        float dim = mix(0.994, 0.9995, bhVignette) * w;
        float desktopDiveFade = 1.0 - smoothstep(1.10, 2.40, effZoom);
        bgCol = warpedDesktop * (1.0 - dim) * mix(0.04, 1.0, voidDark) * desktopDiveFade;

        if (sky3DBlend < 0.999) {
            vec2 rdCam = vec2(dot(rdEye, camRight), -dot(rdEye, camUp)) / max(0.50, dot(rdEye, forward));
            vec2 skyDefl = rdCam + deflCam * (0.72 * lensEnv);
            float galWeight = 0.0;
            vec4 voidField = sampleCosmicVoid(skyDefl, minR, scLen, galWeight);
            float voidProxFade = mix(0.35, 1.0, smoothstep(0.20, 0.72, effZoom));
            vec3 col2D = voidField.rgb * voidProxFade;

            float ein2DFade = 1.0 - smoothstep(1.00, 1.45, effZoom);
            if (trans > 0.18 && ein2DFade > 0.01) {
                col2D += sampleEinsteinArcs(rotPx, minR, critR) * ein2DFade;
            }

            float tangStretch = 1.0;
            vec2 tangDir = vec2(0.0, 1.0);
            if (minR < 3.0) {
                float rPxLen = length(relPx);
                if (rPxLen > 1.0) tangDir = vec2(-relPx.y, relPx.x) / rPxLen;
                tangStretch = 1.0 + 1.5 * exp(-max(minR - critR, 0.0) * 2.8) * ein2DFade * w;
            }

            float starPxScale = pow(clamp(effZoom, 0.05, 18.0), -0.58);
            vec2 starUv = clamp(vTexCoord + deflRot * (0.14 * lensEnv * w) * vec2(minDim / res.x, minDim / res.y), vec2(0.002), vec2(0.998));
            vec2 sp = uCenterPx + (starUv * res - uCenterPx) * starPxScale;
            float starMask = smoothstep(critR + 0.03, critR + 0.42, minR);
            float dustExt = voidField.a;
            float mwThresh = mix(0.915, 0.835, galWeight);
            vec3 stars2D = starLayerLensed(sp, 28.0, mwThresh, 3.1, tangDir, tangStretch, false, dustExt, starPxScale) * 0.58
                         + starLayerLensed(sp, 62.0, 0.855, 1.7, tangDir, tangStretch, false, dustExt * 0.85, starPxScale) * 0.96
                         + starLayerLensed(sp, 134.0, 0.892, 9.3, tangDir, tangStretch, true, dustExt * 0.58, starPxScale) * 1.28;
            bgCol += (col2D + stars2D * starMask) * (1.0 - sky3DBlend) * w;
        }

        if (sky3DBlend > 0.001) {
            float galW3 = 0.0;
            vec4 void3D = sampleCosmicVoid3D(skyDir, galW3);
            float dustExt3 = void3D.a;
            vec3 stars3D = vec3(0.0);
            float starOcc = smoothstep(0.18, 0.65, trans);
            if (starOcc > 0.01) {
                float mwT3 = mix(0.962, 0.905, galW3);
                stars3D = sampleStars3D(skyDir, 44.0, mwT3, 3.1, dustExt3, skyDeriv) * 0.72
                        + sampleStars3D(skyDir, 96.0, 0.935, 1.7, dustExt3 * 0.72, skyDeriv) * 0.95;
            }
            float gClamped = clamp(gSky, 0.72, mix(1.28, 2.35, deepSing));
            vec3 relShift = mix(
                vec3(1.0),
                vec3(0.88 + 0.12 * gClamped, 0.94 + 0.12 * gClamped, 1.0 + 0.28 * (gClamped - 1.0)) * clamp(gSky, 0.70, mix(1.32, 2.50, deepSing)),
                max(plungeMix * 0.45, deepSing * 0.92)
            );
            bgCol += (void3D.rgb + stars3D * starOcc) * relShift * sky3DBlend * w;
        }
    }

    float singBlackout = 1.0 - smoothstep(18000.0, 55000.0, effZoom);
    vec3 linearOut = (bgCol * trans + diskAcc * (1.0 + 0.35 * deepSing) * w) * singBlackout;

    if (connAct > 0.001) {
        vec3 wisp = evalTidalWisp(px, uCenterPx, uConnPos, connDiskPx, connDiskVel, clamp(effZoom, 0.15, 5.0), tintMul, uConnRange);
        float shadowBlock = hitHorizon ? 0.15 : 1.0;
        linearOut += wisp * shadowBlock * connAct;
    }

    vec3 desktopRaw = texture(uTex, sampUv(vTexCoord)).rgb;
    vec3 hdrPacked = packHdr(linearOut);
    fragColor = vec4(mix(desktopRaw, hdrPacked, smoothstep(0.0, 0.08, w)), 1.0);
}
)";

// Fallback soft-dark radial wash + subtle pinpoint stars
const char* kFallbackFrag = R"(#version 300 es
precision highp float;
in vec2 vTexCoord;
out vec4 fragColor;
uniform vec2 uItemSize;
uniform vec3 uBg;
uniform vec3 uFg;
uniform float uOpacity;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + vec3(33.33));
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec2 px = vTexCoord * uItemSize;
    vec2 c = vec2(uItemSize.x * 0.5, uItemSize.y * 0.5 - 12.0);
    float r = length(px - c);
    float maxR = max(uItemSize.x, uItemSize.y) * 0.68;
    float t = clamp((r - 90.0) / max(maxR - 90.0, 1.0), 0.0, 1.0);
    vec3 col = mix(vec3(0.0), uBg, smoothstep(0.0, 0.45, t));
    col = mix(col, vec3(0.0), smoothstep(0.45, 1.0, t));
    float alpha = mix(0.74, 0.66, smoothstep(0.0, 0.45, t));
    alpha = mix(alpha, 0.58, smoothstep(0.45, 1.0, t));

    vec2 gv = px / 82.0;
    vec2 id = floor(gv);
    vec2 f = fract(gv) - 0.5;
    float h = hash21(id + vec2(3.1, 5.7));
    if (h > 0.90 && r > 145.0) {
        float d = length(f) * 82.0;
        float s = exp(-d * d / 1.4) * (0.14 + 0.28 * (h - 0.90) / 0.10);
        col += uFg * s;
        alpha = max(alpha, s);
    }
    fragColor = vec4(col * alpha, alpha) * uOpacity;
}
)";

GLuint compileShader(GLenum type, const char* src, const char* label) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::fprintf(stderr, "[wifi-blackhole] Shader compile error (%s): %s\n", label, log);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

GLuint linkProgram(const char* vsrc, const char* fsrc, const char* label) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vsrc, label);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsrc, label);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        std::fprintf(stderr, "[wifi-blackhole] Shader link error (%s): %s\n", label, log);
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

} // namespace

Renderer::~Renderer() {
    destroy();
}

void Renderer::destroy() {
    if (eglDisplay_ != EGL_NO_DISPLAY && eglContext_ != EGL_NO_CONTEXT) {
        eglMakeCurrent(eglDisplay_, eglSurface_, eglSurface_, eglContext_);
        for (auto& kv : winTextures_) {
            if (kv.second.id) glDeleteTextures(1, &kv.second.id);
        }
        winTextures_.clear();
        if (wallpaperTex_) { glDeleteTextures(1, &wallpaperTex_); wallpaperTex_ = 0; }
        if (outputTex_) { glDeleteTextures(1, &outputTex_); outputTex_ = 0; }
        if (uiTex_) { glDeleteTextures(1, &uiTex_); uiTex_ = 0; }
        if (desktopTex_) { glDeleteTextures(1, &desktopTex_); desktopTex_ = 0; }
        if (desktopFbo_) { glDeleteFramebuffers(1, &desktopFbo_); desktopFbo_ = 0; }
        if (sceneTex_) { glDeleteTextures(1, &sceneTex_); sceneTex_ = 0; }
        if (sceneFbo_) { glDeleteFramebuffers(1, &sceneFbo_); sceneFbo_ = 0; }
        for (int i = 0; i < kBloomLevels; i++) {
            if (bloomTexs_[i]) { glDeleteTextures(1, &bloomTexs_[i]); bloomTexs_[i] = 0; }
            if (bloomFbos_[i]) { glDeleteFramebuffers(1, &bloomFbos_[i]); bloomFbos_[i] = 0; }
            bloomW_[i] = 0;
            bloomH_[i] = 0;
        }
        if (previewTex_) { glDeleteTextures(1, &previewTex_); previewTex_ = 0; }
        if (previewFbo_) { glDeleteFramebuffers(1, &previewFbo_); previewFbo_ = 0; }
        if (progBlit_) { glDeleteProgram(progBlit_); progBlit_ = 0; }
        if (progGeo_) { glDeleteProgram(progGeo_); progGeo_ = 0; }
        if (progFallback_) { glDeleteProgram(progFallback_); progFallback_ = 0; }
        if (progBloomDown_) { glDeleteProgram(progBloomDown_); progBloomDown_ = 0; }
        if (progBloomUp_) { glDeleteProgram(progBloomUp_); progBloomUp_ = 0; }
        if (progComposite_) { glDeleteProgram(progComposite_); progComposite_ = 0; }
        if (quadVbo_) { glDeleteBuffers(1, &quadVbo_); quadVbo_ = 0; }
        if (quadVao_) { glDeleteVertexArrays(1, &quadVao_); quadVao_ = 0; }
    }
    if (eglDisplay_ != EGL_NO_DISPLAY) {
        eglMakeCurrent(eglDisplay_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (eglSurface_ != EGL_NO_SURFACE) eglDestroySurface(eglDisplay_, eglSurface_);
        if (eglContext_ != EGL_NO_CONTEXT) eglDestroyContext(eglDisplay_, eglContext_);
        eglTerminate(eglDisplay_);
    }
    eglSurface_ = EGL_NO_SURFACE;
    eglContext_ = EGL_NO_CONTEXT;
    eglDisplay_ = EGL_NO_DISPLAY;
    if (eglWin_) {
        wl_egl_window_destroy(eglWin_);
        eglWin_ = nullptr;
    }
    if (ownedWlDisplay_) {
        wl_display_disconnect(ownedWlDisplay_);
        ownedWlDisplay_ = nullptr;
    }
    ready_ = false;
}

bool Renderer::init(wl_display* display, wl_surface* surface, int physW, int physH) {
    physW_ = std::max(1, physW);
    physH_ = std::max(1, physH);

    eglDisplay_ = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(display));
    if (eglDisplay_ == EGL_NO_DISPLAY) {
        std::fprintf(stderr, "[wifi-blackhole] eglGetDisplay failed\n");
        return false;
    }
    if (!eglInitialize(eglDisplay_, nullptr, nullptr)) {
        std::fprintf(stderr, "[wifi-blackhole] eglInitialize failed\n");
        return false;
    }
    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        std::fprintf(stderr, "[wifi-blackhole] eglBindAPI failed\n");
        return false;
    }

    const EGLint cfgAttribs[] = {
        EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    EGLConfig cfg = nullptr;
    EGLint numCfg = 0;
    if (!eglChooseConfig(eglDisplay_, cfgAttribs, &cfg, 1, &numCfg) || numCfg < 1) {
        std::fprintf(stderr, "[wifi-blackhole] eglChooseConfig failed\n");
        return false;
    }

    const EGLint ctxAttribs[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    eglContext_ = eglCreateContext(eglDisplay_, cfg, EGL_NO_CONTEXT, ctxAttribs);
    if (eglContext_ == EGL_NO_CONTEXT) {
        std::fprintf(stderr, "[wifi-blackhole] eglCreateContext failed\n");
        return false;
    }

    eglWin_ = wl_egl_window_create(surface, physW_, physH_);
    if (!eglWin_) {
        std::fprintf(stderr, "[wifi-blackhole] wl_egl_window_create failed\n");
        return false;
    }

    eglSurface_ = eglCreateWindowSurface(eglDisplay_, cfg, reinterpret_cast<EGLNativeWindowType>(eglWin_), nullptr);
    if (eglSurface_ == EGL_NO_SURFACE) {
        std::fprintf(stderr, "[wifi-blackhole] eglCreateWindowSurface failed\n");
        return false;
    }

    if (!eglMakeCurrent(eglDisplay_, eglSurface_, eglSurface_, eglContext_)) {
        std::fprintf(stderr, "[wifi-blackhole] eglMakeCurrent failed\n");
        return false;
    }
    eglSwapInterval(eglDisplay_, 0); // driven by wl_surface_frame callback

    static const float kQuad[8] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f,
    };
    glGenVertexArrays(1, &quadVao_);
    glBindVertexArray(quadVao_);
    glGenBuffers(1, &quadVbo_);
    glBindBuffer(GL_ARRAY_BUFFER, quadVbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(kQuad), kQuad, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    if (!compilePrograms()) {
        return false;
    }

    ensureDesktopFbo(physW_, physH_);
    ensureHdrFbos(physW_, physH_);
    ready_ = true;
    return true;
}

bool Renderer::initOffscreen(int physW, int physH) {
    physW_ = std::max(1, physW);
    physH_ = std::max(1, physH);

    // Prefer Wayland display if available so Mesa EGL surfaceless/pbuffer initializes cleanly,
    // falling back to EGL_DEFAULT_DISPLAY.
    ownedWlDisplay_ = wl_display_connect(nullptr);
    if (ownedWlDisplay_) {
        eglDisplay_ = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(ownedWlDisplay_));
    }
    if (eglDisplay_ == EGL_NO_DISPLAY) {
        eglDisplay_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    }
    if (eglDisplay_ == EGL_NO_DISPLAY || !eglInitialize(eglDisplay_, nullptr, nullptr)) {
        std::fprintf(stderr, "[bin-idris] offscreen eglInitialize failed\n");
        return false;
    }
    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        std::fprintf(stderr, "[bin-idris] offscreen eglBindAPI failed\n");
        return false;
    }

    const EGLint cfgAttribs[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    EGLConfig cfg = nullptr;
    EGLint numCfg = 0;
    if (!eglChooseConfig(eglDisplay_, cfgAttribs, &cfg, 1, &numCfg) || numCfg < 1) {
        std::fprintf(stderr, "[bin-idris] offscreen eglChooseConfig failed\n");
        return false;
    }

    const EGLint ctxAttribs[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    eglContext_ = eglCreateContext(eglDisplay_, cfg, EGL_NO_CONTEXT, ctxAttribs);
    if (eglContext_ == EGL_NO_CONTEXT) {
        std::fprintf(stderr, "[bin-idris] offscreen eglCreateContext failed\n");
        return false;
    }

    if (!eglMakeCurrent(eglDisplay_, EGL_NO_SURFACE, EGL_NO_SURFACE, eglContext_)) {
        const EGLint pbAttribs[] = { EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE };
        eglSurface_ = eglCreatePbufferSurface(eglDisplay_, cfg, pbAttribs);
        if (eglSurface_ == EGL_NO_SURFACE || !eglMakeCurrent(eglDisplay_, eglSurface_, eglSurface_, eglContext_)) {
            std::fprintf(stderr, "[bin-idris] offscreen eglMakeCurrent failed\n");
            return false;
        }
    }

    static const float kQuad[8] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f,
    };
    glGenVertexArrays(1, &quadVao_);
    glBindVertexArray(quadVao_);
    glGenBuffers(1, &quadVbo_);
    glBindBuffer(GL_ARRAY_BUFFER, quadVbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(kQuad), kQuad, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    if (!compilePrograms()) {
        return false;
    }

    ensureDesktopFbo(physW_, physH_);
    ensureHdrFbos(physW_, physH_);
    previewTex_ = makeTexture();
    glBindTexture(GL_TEXTURE_2D, previewTex_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, physW_, physH_, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &previewFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, previewFbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, previewTex_, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    ready_ = true;
    return true;
}

bool Renderer::compilePrograms() {
    progBlit_ = linkProgram(kBlitVert, kBlitFrag, "blit");
    progGeo_ = linkProgram(kFullscreenVert, kGeoFrag, "interstellar_geodesic");
    progFallback_ = linkProgram(kFullscreenVert, kFallbackFrag, "fallback");
    progBloomDown_ = linkProgram(kPostVert, kBloomDownFrag, "bloom_down");
    progBloomUp_ = linkProgram(kPostVert, kBloomUpFrag, "bloom_up");
    progComposite_ = linkProgram(kPostVert, kCompositeFrag, "hdr_composite");
    if (!progBlit_ || !progGeo_ || !progFallback_ || !progBloomDown_ || !progBloomUp_ || !progComposite_) return false;

    blitPosRect_ = glGetUniformLocation(progBlit_, "uPosRect");
    blitUvRect_ = glGetUniformLocation(progBlit_, "uUvRect");
    blitTex_ = glGetUniformLocation(progBlit_, "uTex");
    blitBgra_ = glGetUniformLocation(progBlit_, "uBgra");
    blitForceOpaque_ = glGetUniformLocation(progBlit_, "uForceOpaque");
    blitAlpha_ = glGetUniformLocation(progBlit_, "uAlpha");

    geoTex_ = glGetUniformLocation(progGeo_, "uTex");
    geoItemSize_ = glGetUniformLocation(progGeo_, "uItemSize");
    geoCenter_ = glGetUniformLocation(progGeo_, "uCenterPx");
    geoTime_ = glGetUniformLocation(progGeo_, "uTime");
    geoWarp_ = glGetUniformLocation(progGeo_, "uWarp");
    geoTilt_ = glGetUniformLocation(progGeo_, "uTiltRad");
    geoZoom_ = glGetUniformLocation(progGeo_, "uZoom");
    geoTint_ = glGetUniformLocation(progGeo_, "uTint");
    geoFlipY_ = glGetUniformLocation(progGeo_, "uFlipY");
    geoConnPos_ = glGetUniformLocation(progGeo_, "uConnPos");
    geoConnActive_ = glGetUniformLocation(progGeo_, "uConnActive");
    geoConnRange_ = glGetUniformLocation(progGeo_, "uConnRange");

    fbItemSize_ = glGetUniformLocation(progFallback_, "uItemSize");
    fbBg_ = glGetUniformLocation(progFallback_, "uBg");
    fbFg_ = glGetUniformLocation(progFallback_, "uFg");
    fbOpacity_ = glGetUniformLocation(progFallback_, "uOpacity");

    bdTex_ = glGetUniformLocation(progBloomDown_, "uTex");
    bdTexel_ = glGetUniformLocation(progBloomDown_, "uTexel");
    bdExtract_ = glGetUniformLocation(progBloomDown_, "uExtract");
    bdThr_ = glGetUniformLocation(progBloomDown_, "uThr");
    bdKnee_ = glGetUniformLocation(progBloomDown_, "uKnee");

    buTex_ = glGetUniformLocation(progBloomUp_, "uTex");
    buTexel_ = glGetUniformLocation(progBloomUp_, "uTexel");
    buRadius_ = glGetUniformLocation(progBloomUp_, "uRadius");
    buWeight_ = glGetUniformLocation(progBloomUp_, "uWeight");

    compScene_ = glGetUniformLocation(progComposite_, "uScene");
    compBloom0_ = glGetUniformLocation(progComposite_, "uBloom0");
    compBloom2_ = glGetUniformLocation(progComposite_, "uBloom2");
    compPxSize_ = glGetUniformLocation(progComposite_, "uPxSize");
    compTime_ = glGetUniformLocation(progComposite_, "uTime");
    compWarp_ = glGetUniformLocation(progComposite_, "uWarp");
    compZoom_ = glGetUniformLocation(progComposite_, "uZoom");
    return true;
}

GLuint Renderer::makeTexture() {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
}

void Renderer::ensureDesktopFbo(int w, int h) {
    if (!desktopTex_) desktopTex_ = makeTexture();
    glBindTexture(GL_TEXTURE_2D, desktopTex_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    if (!desktopFbo_) glGenFramebuffers(1, &desktopFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, desktopFbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, desktopTex_, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::ensureHdrFbos(int w, int h) {
    int tw0 = std::max(4, w >> 2);
    int th0 = std::max(4, h >> 2);
    if (sceneFbo_ && sceneTex_ && bloomW_[0] == tw0 && bloomH_[0] == th0) return;

    if (!sceneTex_) sceneTex_ = makeTexture();
    glBindTexture(GL_TEXTURE_2D, sceneTex_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    if (!sceneFbo_) glGenFramebuffers(1, &sceneFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sceneTex_, 0);

    for (int i = 0; i < kBloomLevels; i++) {
        bloomW_[i] = std::max(4, w >> (i + 2));
        bloomH_[i] = std::max(4, h >> (i + 2));
        if (!bloomTexs_[i]) bloomTexs_[i] = makeTexture();
        glBindTexture(GL_TEXTURE_2D, bloomTexs_[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, bloomW_[i], bloomH_[i], 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        if (!bloomFbos_[i]) glGenFramebuffers(1, &bloomFbos_[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, bloomFbos_[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bloomTexs_[i], 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::resize(int physW, int physH) {
    if (!ready_) return;
    physW = std::max(1, physW);
    physH = std::max(1, physH);
    if (physW == physW_ && physH == physH_) return;
    physW_ = physW;
    physH_ = physH;
    wl_egl_window_resize(eglWin_, physW_, physH_, 0, 0);
    ensureDesktopFbo(physW_, physH_);
    ensureHdrFbos(physW_, physH_);
}

void Renderer::renderHdrComposite(const RenderParams& params, float cx, float cy, GLuint targetFbo) {
    ensureHdrFbos(physW_, physH_);

    glDisable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo_);
    glViewport(0, 0, physW_, physH_);
    glUseProgram(progGeo_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, desktopTex_);
    glUniform1i(geoTex_, 0);
    glUniform2f(geoItemSize_, static_cast<float>(params.logicalW), static_cast<float>(params.logicalH));
    glUniform2f(geoCenter_, cx, cy);
    glUniform1f(geoTime_, params.bhTime);
    glUniform1f(geoWarp_, params.warpProgress);
    glUniform1f(geoTilt_, params.bhTilt);
    glUniform1f(geoZoom_, params.bhZoom);
    glUniform3f(geoTint_, params.fgCol.r, params.fgCol.g, params.fgCol.b);
    glUniform1i(geoFlipY_, 1);
    glUniform2f(geoConnPos_, params.connX, params.connY);
    glUniform1f(geoConnActive_, params.connActive ? params.connStrength : 0.0f);
    glUniform2f(geoConnRange_, params.connStart, params.connEnd);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    if (params.warpProgress > 0.001f) {
        glUseProgram(progBloomDown_);
        glUniform1f(bdThr_, 0.96f);
        glUniform1f(bdKnee_, 0.48f);
        for (int i = 0; i < kBloomLevels; i++) {
            glBindFramebuffer(GL_FRAMEBUFFER, bloomFbos_[i]);
            glViewport(0, 0, bloomW_[i], bloomH_[i]);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, (i == 0) ? sceneTex_ : bloomTexs_[i - 1]);
            int sw = (i == 0) ? physW_ : bloomW_[i - 1];
            int sh = (i == 0) ? physH_ : bloomH_[i - 1];
            glUniform1i(bdTex_, 0);
            glUniform2f(bdTexel_, 1.0f / static_cast<float>(sw), 1.0f / static_cast<float>(sh));
            glUniform1i(bdExtract_, (i == 0) ? 1 : 0);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }

        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        glUseProgram(progBloomUp_);
        glUniform1f(buRadius_, 1.85f);
        glUniform1f(buWeight_, 0.56f);
        for (int i = kBloomLevels - 2; i >= 0; i--) {
            glBindFramebuffer(GL_FRAMEBUFFER, bloomFbos_[i]);
            glViewport(0, 0, bloomW_[i], bloomH_[i]);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, bloomTexs_[i + 1]);
            glUniform1i(buTex_, 0);
            glUniform2f(buTexel_, 1.0f / static_cast<float>(bloomW_[i + 1]), 1.0f / static_cast<float>(bloomH_[i + 1]));
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }
        glDisable(GL_BLEND);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, targetFbo);
    glViewport(0, 0, physW_, physH_);
    glUseProgram(progComposite_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, sceneTex_);
    glUniform1i(compScene_, 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, bloomTexs_[0]);
    glUniform1i(compBloom0_, 1);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, bloomTexs_[2]);
    glUniform1i(compBloom2_, 2);
    glUniform2f(compPxSize_, static_cast<float>(physW_), static_cast<float>(physH_));
    glUniform1f(compTime_, params.bhTime);
    glUniform1f(compWarp_, params.warpProgress);
    glUniform1f(compZoom_, params.bhZoom);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

bool Renderer::loadWallpaper(const std::string& path) {
    if (!ready_) return false;
    GError* err = nullptr;
    GdkPixbuf* raw = gdk_pixbuf_new_from_file(path.c_str(), &err);
    if (!raw) {
        if (err) g_error_free(err);
        return false;
    }
    GdkPixbuf* rgba = gdk_pixbuf_add_alpha(raw, FALSE, 0, 0, 0);
    g_object_unref(raw);
    if (!rgba) return false;

    int w = gdk_pixbuf_get_width(rgba);
    int h = gdk_pixbuf_get_height(rgba);
    int rowstride = gdk_pixbuf_get_rowstride(rgba);
    const guchar* px = gdk_pixbuf_get_pixels(rgba);

    std::vector<uint8_t> packed;
    const void* uploadPtr = px;
    if (rowstride != w * 4) {
        packed.resize(static_cast<size_t>(w) * h * 4);
        for (int y = 0; y < h; y++) {
            std::memcpy(packed.data() + static_cast<size_t>(y) * w * 4, px + static_cast<size_t>(y) * rowstride, static_cast<size_t>(w) * 4);
        }
        uploadPtr = packed.data();
    }

    if (!wallpaperTex_) wallpaperTex_ = makeTexture();
    glBindTexture(GL_TEXTURE_2D, wallpaperTex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, uploadPtr);
    wpW_ = w;
    wpH_ = h;
    g_object_unref(rgba);
    return true;
}

void Renderer::uploadUiSurface(const uint8_t* data, int w, int h) {
    if (!ready_ || !data || w <= 0 || h <= 0) return;
    if (!uiTex_) uiTex_ = makeTexture();
    glBindTexture(GL_TEXTURE_2D, uiTex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    if (uiTexW_ != w || uiTexH_ != h) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
        uiTexW_ = w;
        uiTexH_ = h;
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, data);
    }
}

void Renderer::syncTextures(ScreencopyManager& screencopy, const std::vector<DrawWinInfo>& wins) {
    if (screencopy.consumeOutputDirty() && screencopy.outputReady()) {
        const auto& out = screencopy.outputSlot();
        if (!out.savedPixels.empty()) {
            if (!outputTex_) outputTex_ = makeTexture();
            glBindTexture(GL_TEXTURE_2D, outputTex_);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, static_cast<GLsizei>(out.savedW), static_cast<GLsizei>(out.savedH), 0, GL_RGBA, GL_UNSIGNED_BYTE, out.savedPixels.data());
            outTexW_ = static_cast<int>(out.savedW);
            outTexH_ = static_cast<int>(out.savedH);
            outIsBgra_ = out.savedIsBgra;
            outHasAlpha_ = out.savedHasAlpha;
            screencopy.releaseOutputPixels();
        }
    }

    auto& slots = screencopy.windowSlots();
    if (slots.empty() && winTextures_.empty()) return;

    std::set<std::string> alive;
    for (const auto& wi : wins) alive.insert(wi.bareAddr);

    for (auto& kv : slots) {
        CaptureSlot& s = *kv.second;
        if (s.dirty && s.shmBuf.data && s.shmBuf.width > 0 && s.shmBuf.height > 0) {
            auto& wt = winTextures_[kv.first];
            if (!wt.id) wt.id = makeTexture();
            glBindTexture(GL_TEXTURE_2D, wt.id);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            int w = static_cast<int>(s.shmBuf.width);
            int h = static_cast<int>(s.shmBuf.height);
            if (wt.w != w || wt.h != h) {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, s.shmBuf.data);
                wt.w = w;
                wt.h = h;
            } else {
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, s.shmBuf.data);
            }
            wt.isBgra = s.isBgra;
            wt.hasAlpha = s.hasAlpha;
            s.dirty = false;
            if (s.pendingNext) {
                screencopy.submitNextCapture(s);
            }
        }
    }

    for (auto it = winTextures_.begin(); it != winTextures_.end();) {
        if (alive.count(it->first) == 0 && slots.count(it->first) == 0) {
            if (it->second.id) glDeleteTextures(1, &it->second.id);
            it = winTextures_.erase(it);
        } else {
            ++it;
        }
    }
}

void Renderer::drawBlit(GLuint tex, float x0, float y0, float x1, float y1, float u0, float v0, float u1, float v1, bool isBgra, bool forceOpaque, float alpha) {
    glUseProgram(progBlit_);
    glUniform4f(blitPosRect_, x0, y0, x1, y1);
    glUniform4f(blitUvRect_, u0, v0, u1, v1);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glUniform1i(blitTex_, 0);
    glUniform1i(blitBgra_, isBgra ? 1 : 0);
    glUniform1i(blitForceOpaque_, forceOpaque ? 1 : 0);
    glUniform1f(blitAlpha_, alpha);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

void Renderer::renderFrame(
    const RenderParams& params,
    const std::vector<DrawWinInfo>& wins,
    ScreencopyManager& screencopy
) {
    if (!ready_) return;
    eglMakeCurrent(eglDisplay_, eglSurface_, eglSurface_, eglContext_);

    syncTextures(screencopy, wins);
    glBindVertexArray(quadVao_);

    const bool hasWallpaper = (wallpaperTex_ != 0 && wpW_ > 0 && wpH_ > 0);
    const bool hasOutput = (outputTex_ != 0 && outTexW_ > 0 && outTexH_ > 0);
    int liveReadyCount = 0;
    for (const auto& wi : wins) {
        if (winTextures_.count(wi.bareAddr)) liveReadyCount++;
    }
    const bool canLens = (progGeo_ != 0) && (params.snapReady || hasWallpaper || hasOutput || liveReadyCount > 0 || params.warpProgress > 0.001f);

    if (canLens) {
        glBindFramebuffer(GL_FRAMEBUFFER, desktopFbo_);
        glViewport(0, 0, physW_, physH_);
        glDisable(GL_BLEND);
        glClearColor(params.bgCol.r, params.bgCol.g, params.bgCol.b, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        bool useSnapBase = hasOutput && (!hasWallpaper || (!params.hasPanned && liveReadyCount == 0));
        if (useSnapBase) {
            drawBlit(outputTex_, -1.0f, 1.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, outIsBgra_, !outHasAlpha_, 1.0f);
        } else if (hasWallpaper) {
            // PreserveAspectCrop UV mapping
            double dstAsp = static_cast<double>(physW_) / std::max(1, physH_);
            double srcAsp = static_cast<double>(wpW_) / std::max(1, wpH_);
            float u0 = 0.0f, v0 = 0.0f, u1 = 1.0f, v1 = 1.0f;
            if (srcAsp > dstAsp) {
                float span = static_cast<float>(dstAsp / srcAsp);
                u0 = (1.0f - span) * 0.5f;
                u1 = u0 + span;
            } else {
                float span = static_cast<float>(srcAsp / dstAsp);
                v0 = (1.0f - span) * 0.5f;
                v1 = v0 + span;
            }
            drawBlit(wallpaperTex_, -1.0f, 1.0f, 1.0f, -1.0f, u0, v0, u1, v1, false, true, 1.0f);
        }

        // Active-workspace live windows sorted by z
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        float LW = static_cast<float>(std::max(1.0, params.logicalW));
        float LH = static_cast<float>(std::max(1.0, params.logicalH));
        for (const auto& wi : wins) {
            auto it = winTextures_.find(wi.bareAddr);
            if (it == winTextures_.end() || !it->second.id) continue;
            float lx = static_cast<float>(wi.x - params.monX);
            float ly = static_cast<float>(wi.y - params.monY);
            float lw = static_cast<float>(wi.w);
            float lh = static_cast<float>(wi.h);
            float x0 = 2.0f * (lx / LW) - 1.0f;
            float x1 = 2.0f * ((lx + lw) / LW) - 1.0f;
            float y0 = 1.0f - 2.0f * (ly / LH);
            float y1 = 1.0f - 2.0f * ((ly + lh) / LH);
            drawBlit(it->second.id, x0, y0, x1, y1, 0.0f, 0.0f, 1.0f, 1.0f, it->second.isBgra, !it->second.hasAlpha, 1.0f);
        }

        // Top 30px Waybar strip preserved cleanly above panning windows
        if (hasOutput && !params.hasFullscreenWin) {
            float barH = 30.0f;
            float vEnd = clampVal(barH / LH, 0.0f, 1.0f);
            float yBot = 1.0f - 2.0f * (barH / LH);
            drawBlit(outputTex_, -1.0f, 1.0f, 1.0f, yBot, 0.0f, 0.0f, 1.0f, vEnd, outIsBgra_, !outHasAlpha_, 1.0f);
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    glViewport(0, 0, physW_, physH_);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    if (!params.snapReady && params.warpProgress <= 0.001f) {
        eglSwapBuffers(eglDisplay_, eglSurface_);
        return;
    }

    float cx = static_cast<float>(params.logicalW) * 0.5f + params.surfOffsetX;
    float cy = static_cast<float>(params.logicalH) * 0.5f - 12.0f + params.surfOffsetY;

    if (canLens) {
        renderHdrComposite(params, cx, cy, 0);
    } else {
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(progFallback_);
        glUniform2f(fbItemSize_, static_cast<float>(params.logicalW), static_cast<float>(params.logicalH));
        glUniform3f(fbBg_, params.bgCol.r, params.bgCol.g, params.bgCol.b);
        glUniform3f(fbFg_, params.fgCol.r, params.fgCol.g, params.fgCol.b);
        glUniform1f(fbOpacity_, params.warpProgress);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }

    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    if (params.drawUi && uiTex_ != 0 && params.warpProgress > 0.001f) {
        drawBlit(uiTex_, -1.0f, 1.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, true, false, params.warpProgress);
    }

    eglSwapBuffers(eglDisplay_, eglSurface_);
}

bool Renderer::renderOffscreenPreview(
    const RenderParams& params,
    const uint8_t* uiData,
    int uiW,
    int uiH,
    const std::string& outPath
) {
    if (!ready_ || !previewFbo_) return false;
    eglMakeCurrent(eglDisplay_, eglSurface_, eglSurface_, eglContext_);

    if (uiData && uiW > 0 && uiH > 0) {
        uploadUiSurface(uiData, uiW, uiH);
    }

    glBindVertexArray(quadVao_);

    // Populate desktopFbo_ with dark cosmic base (or wallpaper if loaded)
    glBindFramebuffer(GL_FRAMEBUFFER, desktopFbo_);
    glViewport(0, 0, physW_, physH_);
    glDisable(GL_BLEND);
    glClearColor(params.bgCol.r, params.bgCol.g, params.bgCol.b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    if (wallpaperTex_ != 0 && wpW_ > 0 && wpH_ > 0) {
        double dstAsp = static_cast<double>(physW_) / std::max(1, physH_);
        double srcAsp = static_cast<double>(wpW_) / std::max(1, wpH_);
        float u0 = 0.0f, v0 = 0.0f, u1 = 1.0f, v1 = 1.0f;
        if (srcAsp > dstAsp) {
            float span = static_cast<float>(dstAsp / srcAsp);
            u0 = (1.0f - span) * 0.5f;
            u1 = u0 + span;
        } else {
            float span = static_cast<float>(srcAsp / dstAsp);
            v0 = (1.0f - span) * 0.5f;
            v1 = v0 + span;
        }
        drawBlit(wallpaperTex_, -1.0f, 1.0f, 1.0f, -1.0f, u0, v0, u1, v1, false, true, 1.0f);
    }

    float cx = static_cast<float>(params.logicalW) * 0.5f + params.surfOffsetX;
    float cy = static_cast<float>(params.logicalH) * 0.5f - 12.0f + params.surfOffsetY;

    renderHdrComposite(params, cx, cy, previewFbo_);

    if (params.drawUi && uiTex_ != 0 && params.warpProgress > 0.001f) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        drawBlit(uiTex_, -1.0f, 1.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, true, false, params.warpProgress);
    }

    glFinish();
    std::vector<uint8_t> raw(static_cast<size_t>(physW_) * physH_ * 4);
    std::vector<uint8_t> flipped(static_cast<size_t>(physW_) * physH_ * 4);
    glReadPixels(0, 0, physW_, physH_, GL_RGBA, GL_UNSIGNED_BYTE, raw.data());

    const size_t rowBytes = static_cast<size_t>(physW_) * 4;
    for (int y = 0; y < physH_; y++) {
        const uint8_t* src = raw.data() + static_cast<size_t>(physH_ - 1 - y) * rowBytes;
        uint8_t* dst = flipped.data() + static_cast<size_t>(y) * rowBytes;
        std::memcpy(dst, src, rowBytes);
    }

    GdkPixbuf* pb = gdk_pixbuf_new_from_data(
        flipped.data(), GDK_COLORSPACE_RGB, TRUE, 8,
        physW_, physH_, static_cast<int>(rowBytes), nullptr, nullptr
    );
    if (!pb) return false;
    GError* err = nullptr;
    gboolean ok = gdk_pixbuf_save(pb, outPath.c_str(), "png", &err, nullptr);
    if (err) {
        std::fprintf(stderr, "[bin-idris] Failed to save preview: %s\n", err->message);
        g_error_free(err);
    }
    g_object_unref(pb);
    return ok == TRUE;
}

} // namespace bh
