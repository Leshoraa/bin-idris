#include "renderer.hpp"

#include <algorithm>
#include <cmath>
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
uniform vec2 uSceneTexel;
uniform float uSharpen;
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

    // Ringing-free 5-tap CAS-lite contrast-adaptive sharpening when sceneFbo is upscaled
    if (uSharpen > 0.005) {
        vec3 n = texture(uScene, clamp(vUv + vec2(0.0, uSceneTexel.y), vec2(0.001), vec2(0.999))).rgb;
        vec3 s = texture(uScene, clamp(vUv - vec2(0.0, uSceneTexel.y), vec2(0.001), vec2(0.999))).rgb;
        vec3 e = texture(uScene, clamp(vUv + vec2(uSceneTexel.x, 0.0), vec2(0.001), vec2(0.999))).rgb;
        vec3 wt = texture(uScene, clamp(vUv - vec2(uSceneTexel.x, 0.0), vec2(0.001), vec2(0.999))).rgb;
        vec3 mn = min(raw, min(min(n, s), min(e, wt)));
        vec3 mx = max(raw, max(max(n, s), max(e, wt)));
        vec3 sharp = raw + (raw * 4.0 - (n + s + e + wt)) * (0.20 * uSharpen);
        raw = clamp(sharp, mn, mx);
    }

    vec3 hdr = unpackHdr(raw);
    vec3 bloomTight = texture(uBloom0, vUv).rgb * 8.0;
    vec3 bloomWide = texture(uBloom2, vUv).rgb * 8.0;
    float closeBloom = smoothstep(1.2, 6.0, uZoom);
    vec3 bloomWideTint = mix(
        mix(vec3(1.0, 0.84, 0.68), vec3(0.84, 0.94, 1.08), smoothstep(1200.0, 35000.0, uZoom)),
        vec3(1.0, 0.93, 0.82),
        smoothstep(1200000.0, 18000000.0, uZoom)
    );
    vec3 linearOut = hdr + (bloomTight * mix(0.14, 0.22, closeBloom) + bloomWide * mix(0.05, 0.25, closeBloom) * bloomWideTint) * w;

    vec3 toned = acesTone(linearOut * 0.94);
    toned += (vec3(1.0) - toned) * vec3(0.002, 0.0018, 0.0022) * w;
    float tl = dot(toned, vec3(0.299, 0.587, 0.114));
    toned = clamp(mix(vec3(tl), toned, 1.0 + 0.06 * smoothstep(0.14, 0.55, tl) * w), 0.0, 1.0);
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
uniform int uFlipY;
uniform vec2 uConnPos;
uniform vec2 uConnRange;

// CPU-precomputed per-frame uniforms (eliminates millions of redundant ALU ops per frame)
uniform float uInvHalfMinDim;
uniform float uEffZoom;
uniform float uFarBlend;
uniform float uCamDist;
uniform vec2 uTiltCS;
uniform vec3 uCamPos;
uniform vec3 uForward;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform float uViewHalfAngle;
uniform float uOptZoom;
uniform float uGravStrength;
uniform float uClosePlunge;
uniform float uHorizonDive;
uniform float uPlungeMix;
uniform float uDeepSing;
uniform float uRExit;
uniform float uDiskROut;
uniform float uSky3DBlend;
uniform float uDesktopDiveFade;
uniform float uEin2DFade;
uniform float uStarPxScale;
uniform float uConnAct;
uniform vec2 uConnImpactXZ;
uniform vec2 uWispP1;
uniform vec2 uWispP2;
uniform vec2 uWispP3;
uniform vec4 uWispBBox;
uniform vec4 uKsE0;
uniform vec4 uKsE1;
uniform vec4 uKsE2;
uniform vec4 uKsE3;
uniform vec4 uKsInfo;
uniform vec4 uKsLcH;
uniform vec4 uKsRadii;
uniform vec4 uInteriorDyn; // (fdPhase, infallPhase, cauchyPhase, interiorMix)
uniform vec4 uQuantum;     // (lq, lq^4, dOmega, rISCO_BPT72)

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

float fbm2(vec2 p) {
    float v = 0.62 * vnoise(p);
    p = mat2(0.80, 0.60, -0.60, 0.80) * p * 2.05 + vec2(5.7, 13.1);
    return v + 0.248 * vnoise(p);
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

vec3 blackbodyPlanck(float t) {
    // Interstellar (Gargantua) filmic blackbody: dusty warm bronze outer rim -> silky champagne-gold mid disk -> luminous cream-ivory ISCO
    float x = clamp(t, 0.0, 1.0);
    vec3 cUmber   = vec3(0.13, 0.078, 0.044);
    vec3 cEmber   = vec3(0.60, 0.375, 0.205);
    vec3 cFire    = vec3(0.92, 0.645, 0.365);
    vec3 cAmber   = vec3(0.99, 0.835, 0.585);
    vec3 cCream   = vec3(1.00, 0.940, 0.820);
    vec3 cPlanckW = vec3(1.00, 0.972, 0.918);
    vec3 c = mix(cUmber, cEmber, smoothstep(0.02, 0.24, x));
    c = mix(c, cFire, smoothstep(0.22, 0.48, x));
    c = mix(c, cAmber, smoothstep(0.45, 0.70, x));
    c = mix(c, cCream, smoothstep(0.68, 0.89, x));
    return mix(c, cPlanckW, smoothstep(0.87, 1.00, x));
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
    if (d2 > (heroVanes ? 400.0 : 90.0)) return vec3(0.0);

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

// Multiscale Zel'dovich Cosmic Web, Milky Way Dust Corridor & Vascular/Rayleigh-Taylor IFN Filaments
// Plus real Barnard dark cloud extinction and faint unresolved star-cloud continuum (zero sticker shapes!)
vec4 sampleCosmicVoid(vec2 skyCoord, float minR, float scLen, out float galWeight) {
    if (minR <= 1.48) {
        galWeight = 0.0;
        return vec4(0.0);
    }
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
vec4 sampleCosmicVoid3D(vec3 skyDir, out float galWeight, float skyTime) {
    vec3 gDir = vec3(
        skyDir.x * 0.84 - skyDir.y * 0.54,
        skyDir.x * 0.54 + skyDir.y * 0.84,
        skyDir.z
    );
    float galPlane = exp(-pow((gDir.y - 0.02) / 0.18, 2.0));
    float galHalo = exp(-pow((gDir.y - 0.02) / 0.44, 2.0)) * 0.11;
    float galCore = 0.48 + 0.52 * smoothstep(-0.65, 0.85, gDir.x * 0.65 - gDir.z * 0.76);
    galWeight = clamp((galPlane * 0.92 + galHalo) * galCore, 0.0, 1.0);

    vec2 pA = gDir.xz * 3.2 + gDir.yz * 1.9 + vec2(4.2, -2.8);
    vec2 pB = vec2(gDir.x - gDir.z, gDir.y * 1.5) * 5.8 + vec2(-1.7, 5.3);
    vec3 fg = vnoiseGrad(pA + vec2(-skyTime * 0.036, skyTime * 0.018));
    vec2 curl = vec2(-fg.z, fg.y);
    float nBranch = vnoise(pB + curl * 0.86 + vec2(skyTime * 0.048, -skyTime * 0.022));
    float nFine = vnoise(pB * 2.25 - curl * 0.58 + vec2(-skyTime * 0.070, skyTime * 0.032));

    float ridge1 = 1.0 - abs(fg.x * 2.0 - 1.0);
    float ridge2 = 1.0 - abs(nBranch * 2.0 - 1.0);
    float ridge3 = 1.0 - abs(nFine * 2.0 - 1.0);
    float dendrite = pow(clamp(ridge1 * 0.46 + ridge2 * 0.36 + ridge3 * 0.18, 0.0, 1.0), 2.55);

    // Dark carbonaceous dust lanes carving dramatic contrast across the warm galactic core
    float laneMask = exp(-pow((gDir.y - 0.02) / 0.14, 2.0));
    float dustRift = smoothstep(0.30, 0.76, fg.x * 0.50 + nBranch * 0.34 + nFine * 0.16) * (0.30 + 0.70 * laneMask);
    float dustExt = clamp(dustRift * galPlane * 1.12, 0.0, 0.88);

    // Rich velvety unresolved starlight mist against deep cosmic midnight (zero discrete dots)
    vec3 dustWarm = vec3(0.165, 0.108, 0.056);
    vec3 dustCool = vec3(0.032, 0.062, 0.125);
    float bandEnv = clamp(galPlane + galHalo, 0.0, 1.0);
    vec3 starCloud = mix(vec3(0.062, 0.088, 0.145), vec3(0.195, 0.148, 0.095), smoothstep(0.24, 0.86, galWeight))
                   * pow(clamp(bandEnv * (1.0 - dustRift * 0.82) * (0.38 + 0.62 * nBranch), 0.0, 1.0), 2.15);
    vec3 bandCol = mix(dustCool, dustWarm, smoothstep(0.28, 0.82, galWeight))
                 * (0.10 + 1.18 * dendrite) * bandEnv * (1.0 - 0.86 * dustRift) * (0.50 + 0.68 * galCore);
    // Subtle ionized sapphire ribbon opposite the galactic core over deep midnight space
    float secVeil = exp(-pow((gDir.x * 0.45 + gDir.z * 0.89 + 0.15) / 0.32, 2.0)) * pow(clamp(ridge2, 0.0, 1.0), 1.8);
    vec3 deepField = vec3(0.0025, 0.0042, 0.0095) * (0.45 + 0.55 * ridge1)
                   + vec3(0.014, 0.028, 0.058) * secVeil * (0.4 + 0.6 * ridge3);
    return vec4(bandCol * 0.96 + starCloud * 0.86 + deepField, dustExt);
}

vec3 sampleStars3D(vec3 skyDir, vec3 dSkyX, vec3 dSkyY, float freq, float thresh, float seed, float dustExt, float softScale) {
    vec3 ad = abs(skyDir);
    vec2 uv;
    vec2 dUvX;
    vec2 dUvY;
    float faceId;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        float invC = 1.0 / max(ad.x, 1e-4);
        float sgn = (skyDir.x >= 0.0) ? 1.0 : -1.0;
        uv = skyDir.yz * invC;
        dUvX = (dSkyX.yz - uv * (dSkyX.x * sgn)) * invC;
        dUvY = (dSkyY.yz - uv * (dSkyY.x * sgn)) * invC;
        faceId = (skyDir.x > 0.0) ? 1.0 : 2.0;
    } else if (ad.y >= ad.z) {
        float invC = 1.0 / max(ad.y, 1e-4);
        float sgn = (skyDir.y >= 0.0) ? 1.0 : -1.0;
        uv = skyDir.xz * invC;
        dUvX = (dSkyX.xz - uv * (dSkyX.y * sgn)) * invC;
        dUvY = (dSkyY.xz - uv * (dSkyY.y * sgn)) * invC;
        faceId = (skyDir.y > 0.0) ? 3.0 : 4.0;
    } else {
        float invC = 1.0 / max(ad.z, 1e-4);
        float sgn = (skyDir.z >= 0.0) ? 1.0 : -1.0;
        uv = skyDir.xy * invC;
        dUvX = (dSkyX.xy - uv * (dSkyX.z * sgn)) * invC;
        dUvY = (dSkyY.xy - uv * (dSkyY.z * sgn)) * invC;
        faceId = (skyDir.z > 0.0) ? 5.0 : 6.0;
    }

    vec2 p = uv * freq;
    vec2 id = floor(p);
    vec2 f = fract(p);

    vec2 edgeMargin = 1.0 - smoothstep(freq * 0.975, freq * 1.015, abs(id + 0.5));
    float seamSafe = clamp(min(edgeMargin.x, edgeMargin.y), 0.15, 1.0);

    float h = hash12(id + vec2(faceId * 37.3 + seed * 11.1, seed * 29.7 + faceId * 13.7));
    if (h < thresh) return vec3(0.0);

    // Keep stars organically spaced inside cell interior (prevents border crowding & cell-edge clipping)
    float jx = 0.34 + 0.32 * hash12(id * 1.37 + vec2(faceId, seed));
    float jy = 0.34 + 0.32 * hash12(id * 2.41 + vec2(seed, faceId));
    vec2 dVec = f - vec2(jx, jy);
    float d2 = dot(dVec, dVec);
    if (d2 > 0.1156) return vec3(0.0);
    float cellFade = smoothstep(0.34, 0.14, sqrt(d2));

    // Exact anisotropic pixel-space PSF via inverse screen Jacobian -> silky anti-aliased streaks with zero beading
    vec2 dxP = dUvX * freq;
    vec2 dyP = dUvY * freq;
    float det = dxP.x * dyP.y - dxP.y * dyP.x;
    float mag = clamp((h - thresh) / max(1.0 - thresh, 1e-4), 0.0, 1.0);
    float lum = pow(mag, 2.05) * (0.28 + 2.0 * smoothstep(0.55, 1.0, mag));
    float rPx2;
    if (abs(det) > 1.0e-7) {
        vec2 dPx = vec2(dyP.y * dVec.x - dyP.x * dVec.y, -dxP.y * dVec.x + dxP.x * dVec.y) / det;
        // Cap extreme tangent exaggeration right at optical caustics so streaks stay slender & refined
        rPx2 = dot(dPx, dPx);
    } else {
        float pxCell = clamp(length(dxP) + length(dyP), 0.025, 0.10);
        rPx2 = d2 / max(pxCell * pxCell, 1e-4);
    }
    float sigPx = (1.05 + 0.82 * mag) * softScale;
    float invSig2 = 1.0 / max(sigPx * sigPx, 0.25);
    float core = exp(-rPx2 * invSig2) * lum * 1.48;
    float halo = exp(-rPx2 * invSig2 * 0.13) * lum * 0.42;
    // Slight flux conservation under strong lensing stretch so streaks glow silkily without blowing out
    float flux = clamp(0.65 + 0.35 / max(1.0 + sqrt(abs(det)) * 4.5, 1.0), 0.55, 1.0);

    float tempSeed = hash12(id * 3.19 + vec2(faceId, seed));
    float scint = 0.94 + 0.06 * sin(uTime * (0.7 + fract(tempSeed * 11.3) * 1.0) + h * 73.1);
    vec3 col = starBlackbody(tempSeed) * ((core + halo) * scint * cellFade * flux) * seamSafe;
    float absorb = clamp(dustExt * 0.68, 0.0, 0.78);
    return col * mix(vec3(1.0), vec3(1.0, 0.78, 0.58), absorb) * (1.0 - absorb);
}

float macroCloudSeed(vec2 p) {
    return (vnoise(p * vec2(0.18, 0.18) + vec2(9.1, 2.7)) - 0.5) * 3.0;
}

// Pulverized Stellar-Debris Accretion Disk:
// Differential Keplerian shear + curl eddies + Novikov-Thorne temperature + dark silicate dust lanes + relativistic beaming
vec4 sampleDisk(vec3 hit, vec3 rayDir, int crossIdx, vec2 connImpactXZ, float connActive, float plungeMix, float bendSoFar, float farBlend) {
    // Exact Bardeen-Press-Teukolsky (1972) prograde ISCO for a* = a/M (1.4533 at a*=0.80)
    float rISCO = uQuantum.w;
    const float rMinHard = 1.08;
    float rOut = uDiskROut;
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

    float macroCloud = fbm2(pShear * 0.72 + wOff * 0.42);

    float orbAng = phiKep + logR * mix(1.85, 1.35, farBlend);
    vec2 pOrb = vec2(cos(orbAng), sin(orbAng)) * (2.6 + 0.75 * logR)
              + vec2(logR * 11.0, -logR * 7.6) + wOff * 0.56;
    float fibMed = softFiber(pOrb * 1.18 + vec2(macroCloud * 0.40, -macroCloud * 0.30));
    float fibFine = softFiber(pOrb * 2.60 - wOff * 0.42 + vec2(fibMed * 0.42, -fibMed * 0.32));

    float cloudAng = phiKep + logR * 0.90;
    vec2 pCloud = vec2(cos(cloudAng), sin(cloudAng)) * (3.8 + 1.10 * logR)
                + vec2(logR * 5.2, -logR * 3.8) + wOff * 0.85;
    float billowBase = cloudBillow(pCloud * 0.85, wOff * 0.90);
    float billowSub = cloudBillow(pCloud * 1.92 + vec2(3.1, -1.9), -wOff * 0.65 + vec2(billowBase * 0.45, -billowBase * 0.35));
    float billowCloud = pow(clamp(mix(billowBase, billowSub, 0.46), 0.0, 1.0), 1.20);

    float grazing = smoothstep(0.032, 0.16, abs(rayDir.y));
    bool isLowerArch = (crossIdx >= 1 && rayDir.y > 0.0);
    // Strictly axisymmetric disk profile on primary crossing (zero hit.z clipping / shoulder kinks)
    float farArchDrop = isLowerArch
        ? exp(-max(r - 1.64, 0.0) * 0.72)
        : ((crossIdx >= 1) ? exp(-max(r - 1.64, 0.0) * 0.88) : 1.0);
    float farDampExt = (crossIdx == 0)
        ? grazing
        : farArchDrop * smoothstep(0.11, 0.34, abs(rayDir.y));
    float farDampPlunge = (crossIdx == 0)
        ? grazing
        : exp(-max(r - 9.5, 0.0) * 0.07) * smoothstep(0.015, 0.10, abs(rayDir.y));
    float farDamp = mix(farDampExt, farDampPlunge, plungeMix);
    float bendAlias = mix(
        smoothstep(mix(4.6, 3.6, plungeMix), mix(3.2, 1.6, plungeMix), bendSoFar),
        smoothstep(6.8, 3.6, bendSoFar),
        plungeMix
    );
    float ringSmooth = ((crossIdx <= 1) ? farDamp : farDamp * exp(-float(crossIdx - 1) * 1.85)) * bendAlias;

    float closeZoom = smoothstep(1.6, 7.0, uEffZoom);
    float detailDamp = ((crossIdx == 0) ? mix(0.25, 1.0, smoothstep(0.025, 0.12, abs(rayDir.y))) : exp(-float(crossIdx - 1) * 0.85) * smoothstep(0.035, 0.16, abs(rayDir.y))) * bendAlias;
    float deepDive = smoothstep(1.5, 5.5, uEffZoom) * detailDamp;

    float deepBillow = billowCloud;
    float deepFil = mix(fibMed, fibFine, 0.50);
    if (deepDive > 0.02) {
        float l2z = clamp(log2(max(uEffZoom, 1.5) / 1.5), 0.0, 36.0);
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

    float organicLane = smoothstep(0.14, 0.88, softFiber(vec2(cos(phiKep) * 1.4 + logR * 12.0, sin(phiKep) * 1.4 - logR * 8.5) + wOff * 0.55));
    float curFilW = (crossIdx == 1) ? 0.56 : mix(0.62, 0.34, closeZoom);
    float wispClose = mix(cloudMix, cloudMix * (1.0 - curFilW) + strandMix * curFilW, 0.38 + 0.62 * ringSmooth);
    wispClose = mix(wispClose, wispClose * 0.66 + organicLane * 0.34, ((crossIdx == 1) ? 0.52 : 0.34) * farDamp);

    float macroFloor = mix(mix(0.76, 0.38, closeZoom), 0.84, smoothstep(7.5, 2.0, r)) * (1.0 - smoothstep(9.2, rOut, r));
    float cloudMaskClose = mix(macroFloor, 1.0, smoothstep(0.08, 0.80, macroCloud));
    float rawClose = mix(cloudMaskClose, cloudMaskClose * (0.52 + 0.68 * wispClose + 0.26 * cloudMix), mix(0.32, 0.72, closeZoom));

    float silkRibbons = 0.62;
    float wispFar = 0.5;
    float cloudMaskFar = 1.0;
    float rawFar = rawClose;
    float ntStressFar = 0.0;
    float radialCoreFar = 0.0;
    float densFar = 0.0;
    float darkLaneFar = 0.0;
    float silkSpec = 0.0;

    if (farBlend > 0.002) {
        float archSilkMix = (crossIdx == 0) ? 1.0 : exp(-max(r - 2.30, 0.0) * 0.58) * ((crossIdx >= 2) ? 0.15 : 1.0);
        float silkPhase = logR * 23.0 + curlField.x * 2.2 - curlVel.x * 0.55 - mod(uTime * 0.35, 6.2831853);
        float silkBase = pow(0.5 + 0.5 * sin(silkPhase + sin(phiBase * 2.0 + curlField.x * 1.1)), 1.65);
        float silkHi = pow(0.5 + 0.5 * sin(logR * 36.0 + curlVel.y * 1.4 + macroCloudSeed(pShear) - mod(uTime * 0.55, 6.2831853)), 1.85);
        float silkContrastMask = smoothstep(1.8, 5.2, r) * 0.55 + 0.25;
        silkRibbons = mix(0.66, silkBase, (0.14 + 0.86 * farDamp) * archSilkMix * silkContrastMask) * 0.64
                    + mix(0.58, silkHi, farDamp * archSilkMix * silkContrastMask) * 0.36;

        float outerTexWeight = smoothstep(2.6, 8.2, r);
        wispFar = mix(0.70, smoothstep(0.14, 0.90, mix(fibMed, fibFine, 0.58 * farDamp)), (0.18 + 0.56 * outerTexWeight) * farDamp);

        cloudMaskFar = smoothstep(0.04, 0.72, macroCloud * 0.68 + 0.32 * smoothstep(2.2, 6.5, r));
        cloudMaskFar = mix(0.78, cloudMaskFar, smoothstep(2.5, 9.5, r));

        float dustKnots = pow(clamp(wispFar * (0.50 + 0.50 * macroCloud), 0.0, 1.0), 2.1) * farDamp * outerTexWeight;
        float farWispBlend = mix(0.16, 0.62, smoothstep(2.2, 8.0, r));
        rawFar = mix(cloudMaskFar, cloudMaskFar * (0.56 + 0.44 * wispFar + 0.38 * silkRibbons + 0.24 * dustKnots), farWispBlend);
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

        ntStressFar = max(1.0 - sqrt(1.22 / max(r, 1.22)), 0.0) / pow(max(r / rISCO, 1.0), 0.72);
        radialCoreFar = exp(-(r - rISCO) * 0.19);
        darkLaneFar = (1.0 - cloudMaskFar) * (0.28 + 0.52 * wispFar) * smoothstep(3.8, 12.5, r) * farBlend;
        silkSpec = (pow(clamp(silkRibbons * wispFar, 0.0, 1.0), 2.1) + dustKnots * 0.34) * radialCoreFar * farBlend;
    }

    float wispDetail = mix(wispClose, wispFar, farBlend);
    float rawSmoky = mix(rawClose, rawFar, farBlend);

    float rimTurb = ((macroCloud - 0.5) * 0.20 + (wispDetail - 0.5) * 0.14) * mix(0.18, 1.0, closeZoom);
    float plungeMask = smoothstep(1.42, rISCO + 0.24, r);
    float innerEdgeClose = smoothstep(mix(1.36, 1.24, plungeMix) + rimTurb, mix(1.64, 1.72, plungeMix) + rimTurb * 0.45, r);
    float innerEdge = (farBlend > 0.002)
        ? mix(innerEdgeClose, mix(plungeMask * 0.24, 1.0, smoothstep(rISCO - 0.10, rISCO + 0.32, r)), farBlend)
        : innerEdgeClose;

    float outerFadeClose = pow(max(1.0 - smoothstep(mix(6.8, 6.0, closeZoom), rOut * mix(0.94, 0.98 + 0.02 * macroCloud, closeZoom), r), 0.0), mix(1.85, 1.75, closeZoom));
    float outerFade = (farBlend > 0.002)
        ? mix(outerFadeClose, pow(max(1.0 - smoothstep(rOut * 0.32, rOut * (0.78 + 0.20 * macroCloud), r), 0.0), 1.65), farBlend)
        : outerFadeClose;

    float veilPow = mix(mix(1.10, 1.18, closeZoom), 1.16, farBlend);
    float dustVeil = mix(mix(0.32, 0.18, farBlend), mix(1.70, 1.72, farBlend), pow(max(rawSmoky, 0.0), veilPow));

    // Physical Novikov-Thorne / Page-Thorne radial emissivity for exterior/approach; boost near horizon only during true plunge
    float pageThorne = max(1.0 - sqrt(rISCO / max(r, rISCO)), 0.0) / pow(max(r / rISCO, 1.0), 2.55);
    float ptNorm = pageThorne * 5.2;
    float radialPlunge = max(ptNorm, exp(-max(r - rISCO, 0.0) * 0.14) * 0.64);
    float radialClose = mix(ptNorm, radialPlunge, plungeMix);
    float densClose = innerEdge * outerFade * radialClose * dustVeil;

    if (farBlend > 0.002) {
        float radialFrontFar = mix(radialCoreFar * 0.78, ptNorm * 1.25, 0.40);
        float radialEnvFar = (crossIdx == 0)
            ? radialFrontFar
            : exp(-max(r - rISCO, 0.0) * (isLowerArch ? 0.68 : 0.72)) * (isLowerArch ? 0.88 : 0.80);
        float outerFeatherFar = (crossIdx == 0)
            ? mix(1.0, 0.42 + 0.74 * cloudMaskFar, smoothstep(rISCO + 2.8, rOut * 0.62, r))
            : 1.0;
        float iscoFrontFar = ntStressFar * 0.88 + exp(-pow((r - (rISCO + 0.28)) / 0.68, 2.0)) * 0.16;
        float iscoArchFar = exp(-pow((r - (rISCO + 0.18)) / 0.38, 2.0)) * 0.24;
        float iscoBoostFar = (crossIdx == 0) ? iscoFrontFar : iscoArchFar;
        densFar = innerEdge * outerFade * outerFeatherFar * (radialEnvFar * dustVeil * 1.24 + iscoBoostFar * (0.62 + 0.38 * cloudMaskFar));
        silkSpec *= outerFade;
    }

    float density = mix(densClose, densFar, farBlend);

    float outerRimFade = smoothstep(8.2, rOut * 0.96, r);
    float cloudCrest = smoothstep(0.40, 0.88, wispClose * 0.56 + cloudMix * 0.44);
    float darkFold = pow(clamp(1.0 - wispClose * 0.58 - cloudMix * 0.42, 0.0, 1.0), 1.65) * mix(0.10, 0.36, closeZoom) * smoothstep(2.4, 4.8, r) * (1.0 - farBlend) * (1.0 - 0.90 * smoothstep(5.5, 9.5, r));
    if (crossIdx >= 1) darkFold *= 0.45;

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
        float surgeHead = exp(-pow((sWake - (uConnRange.y - 0.03)) / 0.07, 2.0)) * (1.0 - smoothstep(0.92, 1.04, uConnRange.y)) * smoothstep(0.0, 0.10, uConnRange.y);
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

    vec3 vDir = normalize(vec3(hit.z, 0.0, -hit.x));
    float gravShift = sqrt(max(1.0 - 1.00 / max(r, 1.02), 0.04));
    float beta = clamp(sqrt(0.62 / max(r, 1.05)), 0.0, 0.56);
    float gammaInv = sqrt(max(1.0 - beta * beta, 0.25));
    float mu = dot(vDir, -rayDir);
    float g = clamp((gravShift * gammaInv) / max(1.0 - mu * beta * 0.72, 0.34), 0.42, 1.68);
    float doppler = clamp(pow(g, mix(1.32, 1.46, farBlend)), 0.54, 1.78);

    // Keep close-up foreground radiant cream-peach out to r~4.2 so deep orange/amber stays cleanly near bottom/outer rim
    float innerZone = exp(-max(r - 1.50, 0.0) * 0.62);
    float leftCoreHot = mix(1.0, 1.22, smoothstep(2.0, -2.5, hit.x) * closeZoom);
    float tempRadial = pow(max(3.20 / max(r, 3.20), 0.0), 0.50);
    float tempClose = clamp(
        (tempRadial * 0.60 + innerZone * 0.40 * leftCoreHot) * (0.76 + 0.24 * gravShift)
        + (doppler - 0.96) * 0.24 + cloudCrest * mix(0.14, 0.24, closeZoom) + impactHeat - darkFold * 0.14
        + ((crossIdx == 1) ? 0.08 * closeZoom : 0.0),
        0.0, 1.0
    );
    tempClose = mix(tempClose, max(tempClose, 0.38), smoothstep(5.5, rOut * 0.90, r) * 0.55);
    // Nolan Gargantua color curve: luminous warm cream-ivory inner zone grading into silky champagne-amber outer stream
    float temp = tempClose;
    if (farBlend > 0.002) {
        float innerSilk = smoothstep(6.4, 1.65, r);
        float tempFar = clamp(
            (smoothstep(rOut * 0.54, rISCO + 0.16, r) * 0.54 + innerSilk * 0.26 + ntStressFar * 0.12) * (0.74 + 0.26 * gravShift)
            + (doppler - 0.96) * 0.28 + wispFar * 0.12 + impactHeat + silkSpec * 0.20 - darkLaneFar * 0.12,
            0.0, 1.0
        );
        temp = mix(tempClose, tempFar, farBlend);
    }

    float lowerFar = isLowerArch ? clamp(farBlend * 2.8, 0.0, 1.0) : 0.0;
    float archOuterClose = (crossIdx == 0) ? 1.0 : exp(-max(r - mix(mix(1.90, 2.22, lowerFar), 7.20, plungeMix), 0.0) * mix(mix(0.46, 0.28, lowerFar), 0.022, plungeMix));
    float archOuter = archOuterClose;
    float lensBoost = (crossIdx == 0) ? 1.0 : ((crossIdx == 1) ? mix(0.76, 1.36, plungeMix) : 0.42);
    if (farBlend > 0.002) {
        float archOuterFar = (crossIdx == 0) ? 1.0 : exp(-max(r - (isLowerArch ? 1.68 : 1.70), 0.0) * (isLowerArch ? 0.54 : 0.60));
        archOuter = mix(archOuterClose, archOuterFar, farBlend);
        float lensBoostFar = (crossIdx == 0)
            ? 1.08
            : ((crossIdx == 1) ? (isLowerArch ? 0.88 : 0.82) : (isLowerArch ? 0.54 : 0.46));
        lensBoost = mix(lensBoost, lensBoostFar, farBlend);
    }
    lensBoost *= mix(1.0, 1.26, lowerFar);

    vec3 c = blackbodyPlanck(temp);
    if (farBlend > 0.01) {
        float coreClean = smoothstep(0.52, 0.95, temp) * smoothstep(5.4, 1.65, r);
        vec3 cNolan = mix(c, vec3(1.00, 0.95, 0.84), coreClean * 0.52);
        float wingScatter = smoothstep(7.2, 18.5, r) * (1.0 - smoothstep(0.40, 0.76, temp));
        vec3 dustyGold = vec3(0.95, 0.74, 0.48);
        cNolan = mix(cNolan, mix(cNolan, dustyGold, 0.24), wingScatter * (0.10 + 0.14 * silkRibbons));
        cNolan *= mix(vec3(1.0), vec3(0.72, 0.54, 0.40), darkLaneFar * 0.26);
        c = mix(c, cNolan, farBlend);
    }
    c *= mix(vec3(1.0), vec3(0.82, 0.64, 0.48), darkFold * 0.28);

    float frontVis = 1.0;
    float leftWingLift = 1.0 + 0.14 * farBlend * smoothstep(1.5, -5.5, hit.x) * smoothstep(3.8, 10.5, r) * (1.0 - smoothstep(14.0, rOut, r));
    float closeExpoScale = mix(1.08, 1.54, farBlend);
    float archGlowAtten = (crossIdx == 0) ? 1.0 : (isLowerArch ? mix(1.0, 0.78, farBlend) : mix(1.0, 0.48, farBlend));
    float throatGlow = 1.0 + mix(mix(1.25, 2.35, closeZoom), 0.95, farBlend) * archGlowAtten * innerZone * leftCoreHot * (0.54 + 0.46 * wispDetail);
    float troughCut = 1.0 - 0.14 * darkFold;
    float bendAliasGate = (crossIdx == 0)
        ? mix(1.0, smoothstep(5.4, 3.2, bendSoFar), farBlend)
        : mix(1.0, smoothstep(4.2, 2.5, bendSoFar), farBlend);
    vec3 emit = c * (density + silkSpec * 0.24) * troughCut * archOuter * doppler * lensBoost * frontVis * leftWingLift * throatGlow * closeExpoScale * bendAliasGate;

    // Tie outer-rim opacity strictly below local plasma glow so dissolving edges blend seamlessly into cosmic background
    // Keep foreground (crossIdx == 0) opaque inside r < 8.2 so the lower lensed arch never bleeds through.
    float emitLum = max(emit.r, max(emit.g, emit.b));
    float alphaEmissive = clamp(emitLum * 0.95, 0.0, 0.96);
    float coolFade = 1.0 - smoothstep(0.12, 0.48, emitLum);
    float rimGate = max(outerRimFade, coolFade * smoothstep(6.2, 8.8, r));
    float grazingWingFade = mix(1.0, smoothstep(0.008, 0.048, abs(rayDir.y)), smoothstep(7.2, 10.5, r));

    float slabBody = exp(-(r - rISCO) * 0.16) + radialClose * 0.95;
    float opticalSlab = innerEdge * outerFade * slabBody * (1.05 + 0.65 * rawSmoky);
    float alphaFrontCloseRaw = clamp(1.0 - exp(-opticalSlab * mix(7.6, 3.4, smoothstep(7.5, 11.8, r))), 0.0, 0.998);
    float alphaFrontClose = mix(alphaFrontCloseRaw, min(alphaFrontCloseRaw, alphaEmissive), rimGate) * grazingWingFade;
    float outerFarLaneFade = 1.0 - smoothstep(9.5, rOut * 0.88, r);
    float alphaFront = (farBlend > 0.002)
        ? mix(alphaFrontClose, clamp(1.0 - exp(-(density + darkLaneFar * 0.22 * outerFarLaneFade) * 1.56), 0.0, 0.94), farBlend)
        : alphaFrontClose;

    float alphaBackCloseRaw = clamp(density * archOuter * mix(0.58, 0.76, plungeMix) * mix(1.0, 1.16, lowerFar), 0.0, mix(0.86, 0.92, plungeMix)) * smoothstep(0.015, 0.11, abs(rayDir.y));
    float archRimGate = max(smoothstep(5.4, 8.8, r), coolFade * smoothstep(3.8, 5.8, r));
    float alphaBackClose = mix(alphaBackCloseRaw, min(alphaBackCloseRaw, alphaEmissive * 0.85), archRimGate);
    float alphaBack = (farBlend > 0.002)
        ? mix(alphaBackClose, clamp(density * archOuter * (isLowerArch ? 0.28 : 0.25), 0.0, isLowerArch ? 0.56 : 0.50), farBlend)
        : alphaBackClose;
    float alpha = (crossIdx == 0) ? alphaFront : alphaBack;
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

vec3 evalTidalWisp(vec2 px, vec2 starPx, vec2 p1, vec2 p2, vec2 p3, float zoom, vec2 connRange) {
    vec3 bInfo = cubicBezierSigned(px, starPx, p1, p2, p3);
    float sDist = bInfo.x;
    float t = bInfo.y;

    float sPipe = t * 0.50;
    float win = streamWindow(sPipe, connRange);
    float headFlare = exp(-pow((sPipe - (connRange.y - 0.02)) / 0.055, 2.0)) * (1.0 - smoothstep(0.86, 1.02, connRange.y)) * smoothstep(0.0, 0.09, connRange.y);
    float tailFlare = exp(-pow((sPipe - (connRange.x + 0.02)) / 0.065, 2.0)) * smoothstep(0.01, 0.14, connRange.x) * (1.0 - smoothstep(0.92, 1.04, connRange.x));
    if (win + headFlare + tailFlare <= 0.002) return vec3(0.0);

    float flow = t * (5.2 + 3.0 * t) - mod(uTime * 0.92, 600.0);
    vec3 gFlow = fbmGrad2(vec2(flow, sDist * 0.045));
    float warp1 = gFlow.x;
    float warp2 = clamp(0.5 + gFlow.y * 0.14 - gFlow.z * 0.10, 0.0, 1.0);

    float rootLock = smoothstep(0.0, 0.12, t);
    float envEnd = 1.0 - smoothstep(0.74, 1.00, t);
    float midBell = sin(clamp(t, 0.0, 1.0) * 3.14159);
    float zScale = max(0.75, zoom * 0.95);

    float waveS = ((warp1 - 0.5) * 4.8 * midBell + (warp2 - 0.5) * 3.0 * smoothstep(0.15, 0.78, t)) * rootLock;
    float dCore = sDist - waveS * 0.42;
    float widthCurve = mix(1.75, 1.0, smoothstep(0.0, 0.20, t)) * mix(1.0, 2.35, smoothstep(0.36, 0.92, t));
    float coreW = widthCurve * zScale;
    float coreFade = 1.0 - smoothstep(0.42, 0.88, t) * 0.58;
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

    return outCol * envEnd;
}

// Quantum-Corrected (Asymptotic Safety / Hayward-type) 4D Kerr-Schild Null Hamiltonian Field
// Mass function: m_eff(r) = M * r^4 / (r^4 + l_q^4)  [Bonanno-Reuter 2000; Torres 2017; Bambi-Modesto 2013]
// Strictly C^inf on R, pole-free in r < 0 Antiverse, regularizes the ring singularity into a de Sitter core.
// Complex Newman-Penrose Weyl scalar: Psi_2 = -m_eff(r) / (r - i a cos theta)^3, Kretschmann K = 48 |Psi_2|^2
void evalKsField(
    vec3 p,
    vec3 pv,
    float side,
    float Econst,
    float mKS,
    float aKS,
    out vec3 u,
    out vec3 g,
    out float rOut,
    out float HksOut,
    out float SOut,
    out vec3 lOut,
    out float lyOut,
    out float mEffOut,
    out float kInv4Out
) {
    float a = -aKS;
    float a2 = max(aKS * aKS, 1.0e-5);
    float py2 = p.y * p.y;
    float rSq = dot(p, p);
    float q = rSq - a2;
    float disc = sqrt(q * q + 4.0 * a2 * py2 + 1.0e-6);
    float r2 = (q < 0.0)
        ? (2.0 * a2 * py2) / max(disc - q, 1.0e-7)
        : 0.5 * (q + disc);
    float rAbs = sqrt(max(r2, 0.0));
    float rSafe = max(rAbs, 2.0e-3);
    float r = side * rAbs;
    rOut = r;

    float r2Sq = r2 * r2;
    float q4 = uQuantum.y;
    float fq = r2Sq / (r2Sq + q4);
    float mEff = mKS * fq;
    mEffOut = mEff;

    float invDS = 1.0 / (r2Sq + a2 * py2 + 1.0e-6);
    float invR2a2 = 1.0 / (r2 + a2);
    float Hks = mEff * (r2 * r) * invDS;
    HksOut = Hks;

    // Exact identity ly = y / r = cos(theta) (avoids extra sqrt + division outside the tiny-r core)
    float sy = (p.y * side >= 0.0) ? 1.0 : -1.0;
    float invSR = 1.0 / (side * rSafe);
    float ly = (rAbs < 8.0e-3)
        ? sy * sqrt(max((disc - q) / (2.0 * a2), 0.0))
        : (p.y * invSR);
    lyOut = ly;
    float numX = r * p.x + a * p.z;
    float numZ = r * p.z - a * p.x;
    lOut = vec3(numX * invR2a2, ly, numZ * invR2a2);

    float S = Econst + dot(pv, lOut);
    SOut = S;
    float twHS = 2.0 * Hks * S;

    float invD = 1.0 / disc;
    float qD = 1.0 + q * invD;
    vec3 gr2 = vec3(p.x * qD, p.y * (qD + 2.0 * a2 * invD), p.z * qD);
    vec3 gr = (side * (0.5 / rSafe)) * gr2;

    // Exact RG-improved gradient: d(ln H)/d(r^2) = 3.5/r^2 - 2 r^2/(r^4+lq^4) - 2 r^2/(r^4+a^2 y^2)
    float kReg = 3.5 - 2.0 * fq - 2.0 * r2Sq * invDS;
    vec3 gH = (mEff * r * invDS * kReg) * gr2;
    gH.y -= Hks * (2.0 * a2 * p.y * invDS);

    float inv2 = invR2a2 * invR2a2;
    float dlDrXZ = pv.x * (p.x * invR2a2 - numX * (2.0 * r) * inv2)
                 + pv.z * (p.z * invR2a2 - numZ * (2.0 * r) * inv2);

    vec3 gly;
    if (rAbs < 8.0e-3) {
        float lySafe = (abs(ly) > 0.05) ? ly : (sy * 0.05);
        float inv2a2Ly = 1.0 / (2.0 * a2 * lySafe);
        float kQ = qD - 2.0;
        gly = vec3(kQ * p.x, (kQ + 2.0 * a2 * invD) * p.y, kQ * p.z) * inv2a2Ly;
    } else {
        gly = (vec3(0.0, 1.0, 0.0) - ly * gr) * invSR;
    }

    vec3 gpl = dlDrXZ * gr + pv.y * gly;
    gpl.x += (pv.x * r - pv.z * a) * invR2a2;
    gpl.z += (pv.z * r + pv.x * a) * invR2a2;

    // Exact K^{-1/4} = (48 |Psi_2|^2)^{-1/4} = 48^{-1/4} * Sigma^{3/4} / sqrt(m_eff) without computing Psi_2 cube in hot loop
    float sig = max(r2 + a2 * ly * ly, 1.0e-5);
    float psi2Mag = mEff * inversesqrt(sig) / sig;
    kInv4Out = 0.37991784 * inversesqrt(max(psi2Mag, 1.0e-6));

    u = -(pv - twHS * lOut);
    g = -(S * S * gH + twHS * gpl);
}

vec3 evalSky3DField(vec3 skyDir, vec3 dSkyX, vec3 dSkyY, float trans, float gClamped, float deepFactor, bool antiverse, float starFade, float midStarFade, float causticRing) {
    // Continuous Kerr frame-dragging swirl + latitude-dependent twist (omega ~ sin^2 theta) around spin axis +y
    float spinSign = antiverse ? -0.68 : 1.0;
    float latTwist = (1.0 - skyDir.y * skyDir.y) * 0.24 * sin(uInteriorDyn.z * 0.26) * uInteriorDyn.w * spinSign;
    float fdAng = uInteriorDyn.x * spinSign + latTwist;
    float cFd = cos(fdAng);
    float sFd = sin(fdAng);
    vec3 dragged = vec3(skyDir.x * cFd - skyDir.z * sFd, skyDir.y, skyDir.x * sFd + skyDir.z * cFd);
    vec3 dX = vec3(dSkyX.x * cFd - dSkyX.z * sFd, dSkyX.y, dSkyX.x * sFd + dSkyX.z * cFd);
    vec3 dY = vec3(dSkyY.x * cFd - dSkyY.z * sFd, dSkyY.y, dSkyY.x * sFd + dSkyY.z * cFd);
    // Antiverse (r < 0): smooth radial-inversion optical distortion instead of a flat static mirror
    vec3 sampleDir = antiverse
        ? normalize(vec3(-dragged.x, -dragged.y * 0.92 + 0.14 * sin(uInteriorDyn.z * 0.35), dragged.z))
        : dragged;
    if (antiverse) {
        dX = vec3(-dX.x, -dX.y * 0.92, dX.z);
        dY = vec3(-dY.x, -dY.y * 0.92, dY.z);
    }
    float galW3 = 0.0;
    vec4 void3D = sampleCosmicVoid3D(sampleDir, galW3, uInteriorDyn.z);
    float dustExt3 = void3D.a;
    vec3 stars3D = vec3(0.0);
    float starOcc = smoothstep(0.12, 0.56, trans) * starFade;
    if (starOcc > 0.01) {
        // Coherent multi-luminosity starfield (jewel-like stars over deep Milky Way, zero Ringularity dot collar)
        float mwT3 = mix(0.968, 0.942, galW3);
        float seedOff = antiverse ? 14.3 : 0.0;
        vec3 heroStars = sampleStars3D(sampleDir, dX, dY, 32.0, 0.956, 1.7 + seedOff, dustExt3 * 0.50, 1.24) * 1.38;
        vec3 midStars = (midStarFade > 0.02)
            ? sampleStars3D(sampleDir, dX, dY, 60.0, mwT3, 3.1 + seedOff, dustExt3, 0.96) * (0.88 * midStarFade)
            : vec3(0.0);
        stars3D = heroStars + midStars;
    }
    // Wien-like spectral shift from exact Kerr-Schild Killing-to-tetrad ratio g_GR = w_obs / w_inf
    float blueT = clamp((gClamped - 1.0) / 1.45, 0.0, 1.0);
    float redT = clamp((1.0 - gClamped) / 0.55, 0.0, 1.0);
    vec3 shiftTint = mix(vec3(1.0), vec3(0.70, 0.88, 1.38), blueT);
    shiftTint = mix(shiftTint, vec3(1.28, 0.76, 0.44), redT);
    vec3 antiTint = mix(vec3(0.84, 0.94, 1.12), vec3(1.16, 0.98, 0.82), 0.5 + 0.5 * sin(uInteriorDyn.z * 0.55 + sampleDir.y * 2.2));
    vec3 relShift = antiverse
        ? antiTint * clamp(0.82 + 0.36 * gClamped, 0.78, 1.55)
        : mix(vec3(1.0), shiftTint * clamp(gClamped, 0.62, 2.55), clamp(deepFactor, 0.0, 1.0));
    float voidLimbFade = mix(0.42, 1.0, starFade);
    float voidBoost = mix(1.0, 0.88, clamp(deepFactor, 0.0, 1.0));
    // Keep nebula/Milky Way velvety (no washed-out pastel blow-up at high g_GR), full shift on stars & caustic halo
    vec3 voidShift = antiverse
        ? antiTint * clamp(0.75 + 0.22 * gClamped, 0.72, 1.18)
        : mix(vec3(1.0), shiftTint * clamp(gClamped, 0.58, 1.48), clamp(deepFactor, 0.0, 1.0));
    // Continuous compressed-starlight caustic halo near the Kerr throat (smooth light, never discrete speckles)
    vec3 causticGlow = mix(vec3(0.46, 0.74, 1.24), vec3(1.00, 0.90, 0.72), smoothstep(0.2, 0.85, galW3))
                     * (causticRing * 0.16 * clamp(deepFactor, 0.0, 1.0));
    return void3D.rgb * (voidBoost * mix(1.0, voidLimbFade, clamp(deepFactor, 0.0, 1.0))) * voidShift
         + (causticGlow + stars3D * starOcc) * relShift;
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
    float effZoom = uEffZoom;
    float farBlend = uFarBlend;
    float camDist = uCamDist;
    float closePlunge = uClosePlunge;
    float horizonDive = uHorizonDive;
    float plungeMix = uPlungeMix;
    float deepSing = uDeepSing;
    float ct = uTiltCS.x;
    float st = uTiltCS.y;

    vec2 rotPx = vec2(relPx.x * ct - relPx.y * st, relPx.x * st + relPx.y * ct);
    vec2 scNorm = rotPx * uInvHalfMinDim;
    vec2 sc = scNorm / effZoom;

    vec3 camPos = uCamPos;
    vec3 forward = uForward;
    vec3 camRight = uCamRight;
    vec3 camUp = uCamUp;
    float viewHalfAngle = uViewHalfAngle;
    float optZoom = uOptZoom;
    vec3 nLoc = normalize(vec3(scNorm.x * viewHalfAngle, -scNorm.y * viewHalfAngle, 1.0));
    vec3 rdEye = normalize(forward + (camRight * scNorm.x - camUp * scNorm.y) * viewHalfAngle);

    float gravStrength = uGravStrength;
    vec3 hVec = cross(camPos, rdEye);
    float h2 = dot(hVec, hVec);
    float spinProj = clamp(hVec.y / max(sqrt(h2), 0.5), -1.0, 1.0);
    float critR = 1.50 + 0.12 * spinProj;

    vec2 connImpactXZ = uConnImpactXZ;
    float connAct = uConnAct;

    float camSide = uKsInfo.x;
    float camRk0 = uKsInfo.y;
    float mKS = uKsInfo.z;
    float aKS = uKsInfo.w;
    float rPlus = uKsRadii.x;
    float rMinus = uKsRadii.y;
    float rPlusHit = uKsRadii.z;

    // Exact 4D orthonormal observer tetrad contraction: k^mu = e0 - (n_x e1 + n_y e2 + n_z e3)
    vec4 k4 = uKsE0 - nLoc.x * uKsE1 - nLoc.y * uKsE2 - nLoc.z * uKsE3;

    // Precomputed Kerr-Schild covector l_c and H_c at camera center (uniform across all pixels)
    vec3 lc = uKsLcH.xyz;
    float Hc = uKsLcH.w;

    float lDotK = k4.x + dot(k4.yzw, lc);
    float Econst = -(-k4.x + 2.0 * Hc * lDotK);
    vec3 pv = k4.yzw + (2.0 * Hc * lDotK) * lc;
    float invSc0 = 1.0 / max(length(pv), 0.15);
    Econst *= invSc0;
    pv *= invSc0;

    vec3 pos = camPos;
    float side = camSide;
    vec3 diskAcc = vec3(0.0);
    float trans = 1.0;
    float minR = camDist;
    float bendAcc = 0.0;
    float cauchyDwell = 0.0;
    float cauchyFlux = 0.0;
    float cauchyTwist = 0.0;
    float cauchyPeak = 1.0;
    bool hitHorizon = false;
    bool escaped = false;
    float escSoftFade = 1.0;
    int crossCount = 0;

    float cauchyVis = (camSide > 0.0) ? smoothstep(0.46, 0.18, camRk0) : smoothstep(0.95, 0.14, camRk0);
    float ringVis = (camSide < 0.0) ? 1.0 : smoothstep(0.55, 0.16, camRk0);
    float plungeVis = (camSide > 0.0) ? smoothstep(1.06, 0.62, camDist) * smoothstep(0.20, 0.52, camRk0) : 0.0;
    float antiBounceVis = smoothstep(0.02, 0.35, -camPos.y);
    float extRingFade = (camSide > 0.0) ? smoothstep(1.25, 2.80, camRk0) : 0.0;
    bool extHorizonGate = (camSide > 0.0 && camRk0 > rPlus + 0.015);
    float tFlow = uKsRadii.w;
    float rExit = uRExit;

    vec3 lastU = rdEye;
    float lastPNorm = 1.0;

    float rSim = uDiskROut + 1.0;
    float rSim2 = rSim * rSim;
    // Epstein & Shapiro (1980) 2PN weak-field Kerr deflection fast-path for exterior rays far from photon shell (b > 10.2 = 20.4M)
    float bWeak = 10.2;
    bool useWeak2PN = (camSide > 0.0 && camDist > bWeak && h2 > bWeak * bWeak);
    if (useWeak2PN) {
        float b = sqrt(max(h2, 1.0));
        minR = b;
        float mG = mKS;
        vec3 bVec = camPos - rdEye * dot(camPos, rdEye);
        vec3 bHat = bVec / max(b, 1.0e-4);
        float cosStart = clamp(-dot(camPos, rdEye) / max(camDist, 1.0), -1.0, 1.0);
        float pathFrac = 0.5 * (1.0 + cosStart);
        float alpha2PN = ((4.0 * mG) / b + (11.78097 * mG * mG) / max(h2, 1.0) - (4.0 * aKS * mG * spinProj) / max(h2, 1.0)) * pathFrac;
        lastU = normalize(rdEye - bHat * alpha2PN);
        if (b < uDiskROut && abs(rdEye.y) > 0.012 && (camPos.y * rdEye.y < 0.0)) {
            float tHit = -camPos.y / rdEye.y;
            if (tHit > 0.0) {
                vec3 hRaw = camPos + rdEye * tHit;
                float hr = length(hRaw.xz);
                if (hr >= 1.08 && hr <= uDiskROut) {
                    vec3 hit = hRaw - bHat * (clamp(2.0 * mG / max(hr, 1.5), 0.0, 0.30) * max(tHit - dot(-camPos, rdEye), 0.0) * 0.45);
                    vec4 ds = sampleDisk(hit, rdEye, 0, connImpactXZ, connAct, plungeMix, alpha2PN, farBlend);
                    if (ds.a > 0.001) {
                        diskAcc += ds.rgb;
                        trans *= (1.0 - ds.a);
                    }
                }
            }
        }
        escaped = true;
    } else if (!(camSide > 0.0 && camDist > rSim && h2 > rSim2)) {
        // Skip empty near-flat exterior transit straight to bounding sphere r = rSim
        if (camSide > 0.0 && camDist > rSim + 0.5) {
            float tClos = -dot(pos, rdEye);
            float halfChord = sqrt(max(rSim2 - h2, 0.0));
            float tEnt = max(0.0, tClos - halfChord);
            if (tEnt > 0.2) {
                pos += rdEye * tEnt;
            }
        }
        float rExit2 = (camSide > 0.0 && camDist > rSim) ? (rSim + 0.6) * (rSim + 0.6) : rExit * rExit;
        bool doRing = (ringVis > 0.005);
        bool doCauchy = (cauchyVis > 0.005);
        bool doBounce = (antiBounceVis > 0.005);
        float rMinusStop = rMinus + 0.16;
        // Smooth observer proximity to Cauchy horizon r_- (physical blue-sheet shockwave & fast early budget)
        float cCross = (camSide > 0.0) ? exp(-pow((camRk0 - rMinus) / 0.082, 2.0)) : 0.0;
        int stepLim = (cCross > 0.80) ? 32 : 48;

        for (int i = 0; i < 48; i++) {
            if (i >= stepLim) break;
            vec3 u;
            vec3 g;
            float rk;
            float Hks;
            float S;
            vec3 lVec;
            float ly;
            float mEff;
            float kInv4;
            evalKsField(pos, pv, side, Econst, mKS, aKS, u, g, rk, Hks, S, lVec, ly, mEff, kInv4);

            float pNorm2 = dot(pv, pv);
            float pNorm = sqrt(max(pNorm2, 1.0e-8));
            lastPNorm = pNorm;
            lastU = u;
            float uMag2 = dot(u, u) + 1.0e-8;
            float invUMag = inversesqrt(uMag2);
            float uMag = uMag2 * invUMag;
            float R2 = dot(pos, pos);
            float R = sqrt(max(R2, 1.0e-8));
            float rAbs = abs(rk);
            minR = min(minR, R);

            if (extHorizonGate && rk <= rPlusHit) {
                hitHorizon = true;
                break;
            }
            // Early termination for horizon-pileup trapped rays in ingoing KS (pure obsidian shadow)
            if (side > 0.0 && pNorm2 > 46.24 && rk > rMinusStop && (extHorizonGate || dot(pos, u) > -0.08)) {
                hitHorizon = true;
                break;
            }

            // Volumetric crisp spinning 1D Kerr Ringularity torus modulated by complex Weyl phase arg(Psi_2)
            if (doRing && abs(pos.y) < 0.16) {
                float rho2 = pos.x * pos.x + pos.z * pos.z;
                if (rho2 < (aKS + 0.16) * (aKS + 0.16)) {
                    float rho = sqrt(rho2);
                    if (abs(rho - aKS) < 0.16) {
                        float dTorus2 = (rho - aKS) * (rho - aKS) + pos.y * pos.y;
                        float dTorus = sqrt(dTorus2);
                        float coreF = exp(-dTorus2 * 5600.0);
                        float haloF = exp(-dTorus2 * 520.0);
                        float angR = atan(pos.z, pos.x);
                        // Lazy exact complex Weyl phase arg(Psi_2) = arg(-1 / (r - i a cos theta)^3) = pi + 3 atan(a ly / r)
                        float weylPh = 3.14159265 + 3.0 * atan(aKS * ly, rk);
                        float beam = clamp(1.0 + 0.66 * ((pos.z * k4.y - pos.x * k4.w) / max(rho, 1.0e-3)), 0.36, 2.02);
                        float swirlA = sin(angR * 7.0 - tFlow * 4.8 + dTorus * 32.0 + weylPh * 0.5);
                        float swirlB = sin(angR * 13.0 + uInteriorDyn.z * uQuantum.z * 1.4 - tFlow * 3.4);
                        float swirlF = 0.58 + 0.27 * swirlA + 0.15 * swirlA * swirlB;
                        vec3 ringTint = mix(vec3(0.42, 0.84, 1.32), vec3(1.00, 0.87, 0.60), clamp(beam - 0.48, 0.0, 1.0));
                        vec3 ringCol = vec3(1.06, 1.02, 1.12) * (coreF * 0.72 * beam * (0.80 + 0.28 * swirlA))
                                     + ringTint * (haloF * 0.28 * swirlF * beam);
                        diskAcc += trans * ringCol * (ringVis * w);
                        trans *= (1.0 - clamp((coreF * 0.40 + haloF * 0.09) * ringVis, 0.0, 0.52));
                    }
                }
            }

            // Repulsive negative-mass antiverse (r < 0) outward-propagating bounce waves weighted by |Im(Psi_2)|
            if (doBounce && side < 0.0 && R2 > 0.0196 && R2 < 2.25) {
                float rhoB2 = pos.x * pos.x + pos.z * pos.z;
                float axisFade = smoothstep(0.12, 0.42, sqrt(rhoB2));
                if (axisFade > 0.001) {
                    float angA = atan(pos.z, pos.x);
                    float cT = uInteriorDyn.z;
                    // Lazy exact |Im(Psi_2)| from z = r - i a cos theta
                    float sigB = max(rk * rk + aKS * aKS * ly * ly, 1.0e-5);
                    float z3Im = 3.0 * rk * rk * (aKS * ly) - (aKS * ly) * (aKS * ly) * (aKS * ly);
                    float weylIm = abs(mEff * z3Im / (sigB * sigB * sigB));
                    float weylW = clamp(weylIm * 0.18 + 0.55, 0.45, 1.35);
                    float waveOut = 0.5 + 0.5 * sin(R * 9.5 - cT * 3.8 + angA * 2.0);
                    float jetTex = pow(clamp(0.5 + 0.5 * sin(angA * 4.0 + pos.y * 6.5 - cT * 2.6), 0.0, 1.0), 2.0);
                    float bounceE = exp(-R * 1.75) * smoothstep(0.14, 0.38, R) * axisFade * (0.45 + 0.85 * waveOut) * jetTex * 0.052 * weylW * antiBounceVis;
                    vec3 bounceCol = mix(vec3(0.58, 0.88, 1.28), vec3(1.00, 0.90, 0.68), waveOut);
                    diskAcc += trans * bounceCol * (bounceE * w);
                }
            }

            // Exact Kretschmann K = 48|Psi_2|^2 + Hamiltonian stiff-momentum step bound (prevents horizon overshoot)
            float gMag = sqrt(dot(g, g) + 1.0e-8);
            float outW = smoothstep(1.2, 3.6, R) * smoothstep(-0.1, 0.35, dot(pos, u) * invUMag / max(R, 1.0e-4));
            float farB = smoothstep(3.0, 8.5, rAbs) * 0.14;
            float extB = ((camSide > 0.0) ? smoothstep(rPlus, 1.65, rk) * 0.12 : smoothstep(0.45, 1.6, R) * 0.14) + farB;
            float stepArc = mix(0.14 + extB, 0.52, outW) * max(rAbs, 0.28);
            float dt = clamp(min(min(stepArc * invUMag, (0.28 * kInv4) * invUMag), 0.26 / max(gMag, 0.20)), 0.014, 3.2);

            // Semiclassical Cauchy horizon r- RSET integrated properly over affine parameter d(lambda) = dt:
            //   <T_VV>_ren ~ P_2(cos theta) / ((r - r_-)^2 + l_c^2)   [Zilberman-Casals-Ori 2022]
            //   <T_Vphi>_ren ~ (r - r_-) sin(theta) cos(theta) / denom [Hollands et al. 2024]
            //   Beer-Lambert optical depth exp(-tau_C) smoothly veils background rays piling up at r_-
            if (doCauchy && side > 0.0) {
                float drM = rk - rMinus;
                const float lc2 = 0.002304; // lc = 0.048 regularized Kruskal cutoff
                float denomC = drM * drM + lc2;
                if (denomC < 0.025) {
                    float winC = 1.0 - denomC * 40.0; // C^1 smooth vanish at |r-r_-| ~ 0.15
                    float kruskalProf = (lc2 / denomC) * (winC * winC);
                    float p2Lat = 0.5 * (3.0 * ly * ly - 1.0); // l=2, m=0 spheroidal sign change (~54.7 deg)
                    float sinTh = sqrt(max(1.0 - ly * ly, 0.0));
                    float qTwist = (drM * 0.048 / denomC) * (sinTh * ly);
                    vec2 circC = pos.xz * inversesqrt(max(pos.x * pos.x + pos.z * pos.z, 1.0e-6));
                    float cT = uInteriorDyn.z * (uQuantum.z * 0.66667); // beat freq dOmega = Omega_- - Omega_+
                    float streamIn = vnoise(circC * 2.3 + vec2(-cT * 0.90 + qTwist * 2.0, pos.y * 4.6 + cT * 1.35));
                    float streamOut = vnoise(circC * 3.8 + vec2(cT * 1.30 - qTwist * 2.0, pos.y * 7.0 - cT * 1.85));
                    float shock = 0.45 + 1.05 * streamIn * streamOut;
                    float bsProxy = clamp(abs(S) - abs(Econst), 0.0, 4.0);
                    float dTauC = min(dt, 0.18) * 14.0;
                    float dFlux = kruskalProf * (0.042 + 0.054 * bsProxy) * shock * cauchyVis * trans * dTauC;
                    cauchyDwell += dFlux;
                    cauchyFlux += dFlux * p2Lat;
                    cauchyTwist += dFlux * abs(qTwist);
                    cauchyPeak = max(cauchyPeak, pNorm);
                    trans *= exp(-dFlux * 0.52);
                    if (trans < 0.04) break;
                }
            }

            // Symplectic Euler covector advance preserving the Poincare 2-form dp ^ dx & monotone horizon pileup
            vec3 nextPv = pv + dt * g;
            float nextPN2 = dot(nextPv, nextPv);
            float nextPN = sqrt(max(nextPN2, 1.0e-8));
            if (nextPN > 32.0) {
                float scClamp = 32.0 / nextPN;
                nextPv *= scClamp;
                Econst *= scClamp;
                nextPN = 32.0;
            }
            bendAcc += gMag * dt / max(pNorm, 0.35);

            float Sn = Econst + dot(nextPv, lVec);
            vec3 nextU = -(nextPv - (2.0 * Hks * Sn) * lVec);
            lastU = nextU;
            vec3 nextPos = pos + dt * nextU;

            // Equatorial accretion disk + inner plunging filaments + Ringularity aperture crossing
            if ((pos.y > 0.0 && nextPos.y <= 0.0) || (pos.y < 0.0 && nextPos.y >= 0.0)) {
                float tc = abs(pos.y) / max(abs(pos.y) + abs(nextPos.y), 1.0e-5);
                vec3 hit = mix(pos, nextPos, tc);
                float hr = length(hit.xz);

                if (side > 0.0 && hr >= 1.08) {
                    if (hr <= uDiskROut && crossCount < 2) {
                        vec3 hitDir = normalize(nextU);
                        vec4 ds = sampleDisk(hit, hitDir, crossCount, connImpactXZ, connAct, plungeMix, bendAcc, farBlend);
                        if (ds.a > 0.001) {
                            float innerAtten = mix(smoothstep(1.14, 1.54, hr), smoothstep(1.42, 1.62, hr), farBlend);
                            float bsShift = clamp((nextPN - 1.08) * 0.42, 0.0, 0.62) * (1.0 - extRingFade);
                            // Consistent observer Killing-to-tetrad blueshift g_GR on the disk inside the horizon
                            float gDisk = clamp(invSc0 / max(abs(Econst), 0.12), 0.65, mix(1.0, 2.35, deepSing));
                            float diskBlue = clamp((gDisk - 1.0) / 1.15, 0.0, 1.0) * deepSing * (1.0 - extRingFade);
                            vec3 dBase = mix(ds.rgb, ds.rgb * vec3(0.76, 0.92, 1.24) * 1.18, bsShift);
                            vec3 dCol = mix(dBase, dBase * vec3(0.74, 0.92, 1.48) * (1.05 + 0.42 * diskBlue), diskBlue * 0.85);
                            diskAcc += trans * dCol * innerAtten;
                            trans *= (1.0 - ds.a * innerAtten);
                            if (trans < 0.03) {
                                pos = nextPos;
                                pv = nextPv;
                                break;
                            }
                        }
                    }
                    crossCount++;
                } else if (plungeVis > 0.01 && side > 0.0 && hr >= 0.48 && hr < 1.16 && crossCount < 2) {
                    float angP = atan(hit.z, hit.x);
                    float spVal = 0.5 + 0.5 * sin(angP * 3.0 + log(max(hr, 0.30)) * 6.5 - tFlow * 2.8);
                    float fil = pow(spVal, 2.2) * smoothstep(0.48, 0.86, hr) * smoothstep(1.16, 0.92, hr);
                    float dP = fil * 0.22 * plungeVis;
                    vec3 pCol = mix(blackbodyPlanck(0.55 + 0.35 * spVal), vec3(0.72, 0.90, 1.22), clamp((nextPN - 1.0) * 0.45, 0.0, 0.65));
                    diskAcc += trans * pCol * (dP * w);
                    trans *= (1.0 - dP * 0.40);
                }

                if (hr < aKS * 0.98) {
                    side = -side;
                }
                if (doRing) {
                    float dCross = abs(hr - aKS);
                    if (dCross < 0.16) {
                        float rCore = exp(-(dCross * dCross) * 4400.0);
                        float rHalo = exp(-(dCross * dCross) * 420.0);
                        float angX = atan(hit.z, hit.x);
                        float xCaustic = 0.72 + 0.38 * sin(angX * 7.0 - tFlow * 4.8) * cos(angX * 4.0 + uInteriorDyn.z * 2.0);
                        float beamR = clamp(1.0 + 0.66 * ((hit.z * k4.y - hit.x * k4.w) / max(hr, 1.0e-3)), 0.36, 2.02);
                        vec3 rcTint = mix(vec3(0.42, 0.84, 1.32), vec3(1.00, 0.88, 0.62), clamp(beamR - 0.48, 0.0, 1.0));
                        vec3 rcCol = vec3(1.08, 1.04, 1.14) * (rCore * 1.18 * beamR * xCaustic)
                                   + rcTint * (rHalo * 0.44 * beamR * xCaustic);
                        diskAcc += trans * rcCol * (ringVis * w);
                        trans *= (1.0 - clamp((rCore * 0.44 + rHalo * 0.14) * ringVis, 0.0, 0.58));
                    }
                }
            }

            float nR2 = dot(nextPos, nextPos);
            if (nR2 > rExit2 && dot(nextPos, nextU) > 0.0) {
                pos = nextPos;
                pv = nextPv;
                if (camSide > 0.0 && camDist > rSim) {
                    float nR = sqrt(max(nR2, 1.0));
                    vec3 uHat = normalize(nextU);
                    vec3 bV = pos - uHat * dot(pos, uHat);
                    float b2 = max(dot(bV, bV), 1.0);
                    float bLen = sqrt(b2);
                    float tail = (2.0 * mKS / b2) * max(1.0 - dot(pos, uHat) / nR, 0.0);
                    lastU = normalize(uHat - (bV / bLen) * tail);
                }
                escaped = true;
                break;
            }

            pos = nextPos;
            pv = nextPv;
        }

        // Only genuinely unbound rays (clearing photon sphere / antiverse aperture cleanly) reach sky;
        // captured horizon-pileup rays (R ~ 0.80..1.15, |p| blowing up) remain pure obsidian black!
        float endR = length(pos);
        if (!escaped && !hitHorizon && trans > 0.02) {
            float dirDot = dot(pos, lastU) / max(endR * length(lastU), 1.0e-4);
            if (camSide < 0.0) {
                escaped = true;
            } else if (side < 0.0 && endR > 1.20) {
                float outGate = smoothstep(-0.15, 0.25, dirDot);
                if (outGate > 0.01) {
                    escaped = true;
                    escSoftFade = smoothstep(1.20, 2.35, endR) * outGate;
                }
            } else if (side > 0.0 && endR > 1.35 && lastPNorm < 6.5) {
                float minEsc = (camRk0 < 0.48) ? 1.35 : 1.85;
                float outGate = smoothstep(-0.12, 0.28, dirDot);
                float escW = smoothstep(minEsc, minEsc + 1.65, endR) * smoothstep(6.5, 3.0, lastPNorm) * outGate;
                if (escW > 0.01) {
                    escaped = true;
                    escSoftFade = escW;
                }
            }
        }

        // Exterior Nolan n=1 photon ring glow strictly outside shadow limb
        if (extRingFade > 0.005 && escaped && !hitHorizon) {
            float phCenter = 1.50 + 0.14 * spinProj + mix(0.0, 0.065, farBlend);
            float shadowGate = smoothstep(critR - 0.04, critR + 0.05, minR);
            float extRingW = (1.0 - smoothstep(4.2, 1.8, camDist)) * extRingFade;
            float ringSharp = 1.0 / (1.0 + max(effZoom - 2.0, 0.0) * 0.14);
            float phDist = (minR - phCenter) / max(mix(0.042, 0.036, farBlend) * ringSharp, 0.0020);
            float phExt = exp(-phDist * phDist) * extRingW * shadowGate;
            float ein2Ext = exp(-pow((minR - (phCenter - mix(0.068, 0.045, farBlend) * max(ringSharp, 0.08))) / max(mix(0.018, 0.020, farBlend) * ringSharp, 0.0015), 2.0)) * extRingW * shadowGate * mix(0.56, 0.34, farBlend);

            float bendSharp = mix(0.42, 0.28, plungeMix);
            float bendCaustic = exp(-pow((minR - (1.50 + 0.12 * spinProj)) / max(0.045 / (1.0 + 0.08 * optZoom), 0.0025), 2.0)) * exp(-pow(max(3.6 - bendAcc, 0.0) / bendSharp, 2.0)) * shadowGate * mix(0.32, 1.15, plungeMix) * extRingFade;
            float bendSub2 = exp(-pow((minR - (1.43 + 0.12 * spinProj)) / max(0.022 / (1.0 + 0.08 * optZoom), 0.0015), 2.0)) * shadowGate * 0.55 * plungeMix * extRingFade;

            float ringAng = atan(rotPx.y, rotPx.x);
            float ringCaustic = 0.84 + 0.16 * sin(ringAng * 5.0 - mod(uTime * 0.68, 6.2831853))
                                       * cos(ringAng * 3.0 - mod(uTime * 1.12, 6.2831853));
            float ringSide = 0.80 + 0.36 * smoothstep(0.55, -0.55, rotPx.x / max(minDim * 0.16, 1.0));
            vec3 phColWarm = mix(vec3(1.00, 0.82, 0.54), vec3(1.00, 0.96, 0.88), smoothstep(0.85, 1.15, ringSide));
            vec3 phCol = mix(phColWarm, vec3(0.92, 0.96, 1.00), deepSing * 0.42);
            float ghostVis = smoothstep(0.06, 0.30, trans);
            float phFarEase = mix(0.70, 1.0, smoothstep(0.8, 2.6, effZoom));
            float phTotal = (phExt * 1.32 + bendCaustic) * (1.0 + 0.85 * horizonDive) + (ein2Ext + bendSub2) * (1.0 + 0.55 * horizonDive) * ghostVis;
            diskAcc += trans * phCol * (phTotal * phFarEase * ringSide * ringCaustic * w);

            float coronaProximity = closePlunge * smoothstep(3.2, 1.45, minR) * shadowGate * extRingFade;
            float coronaMask = exp(-max(minR - critR, 0.0) * 0.82);
            diskAcc += trans * mix(vec3(0.14, 0.12, 0.14), vec3(0.96, 0.82, 0.60), exp(-max(minR - critR, 0.0) * 1.4)) * (coronaMask * coronaProximity * 0.22 * w);
        }
    } else {
        minR = sqrt(max(h2, 1.0));
        vec3 bVec = camPos - rdEye * dot(camPos, rdEye);
        lastU = normalize(rdEye - bVec * (2.0 * gravStrength / max(h2, 1.0)));
        escaped = true;
    }

    vec3 skyDir = normalize(lastU);
    vec3 dSkyX = dFdx(skyDir);
    vec3 dSkyY = dFdy(skyDir);

    vec3 bgCol = vec3(0.0);
    float sky3DBlend = uSky3DBlend;
    if (escaped && !hitHorizon && trans > 0.02 && escSoftFade > 0.002) {
        vec3 defl = skyDir - rdEye;
        float deflLen = length(defl);
        vec3 deflSoft = defl / (1.0 + deflLen * 0.85);
        vec2 deflCam = vec2(dot(deflSoft, camRight), -dot(deflSoft, camUp));
        float scLen = length(sc);
        float lensEnv = exp(-pow(scLen / 1.15, 2.0));
        vec2 deflRot = vec2(deflCam.x * ct + deflCam.y * st, -deflCam.x * st + deflCam.y * ct);

        if (uDesktopDiveFade > 0.001) {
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
            bgCol = warpedDesktop * (1.0 - dim) * mix(0.04, 1.0, voidDark) * uDesktopDiveFade;
        }

        if (sky3DBlend < 0.999) {
            vec2 rdCam = vec2(dot(rdEye, camRight), -dot(rdEye, camUp)) / max(0.50, dot(rdEye, forward));
            vec2 skyDefl = rdCam + deflCam * (0.72 * lensEnv);
            float galWeight = 0.0;
            vec4 voidField = sampleCosmicVoid(skyDefl, minR, scLen, galWeight);
            float voidProxFade = mix(0.35, 1.0, smoothstep(0.20, 0.72, effZoom));
            vec3 col2D = voidField.rgb * voidProxFade;

            float ein2DFade = uEin2DFade;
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

            float starPxScale = uStarPxScale;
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
            // Exact Kerr-Schild Killing-to-tetrad frequency shift: g_GR = omega_obs / omega_inf = invSc0 / |E_const|
            float gExact = clamp(invSc0 / max(abs(Econst), 0.10), 0.45, mix(1.45, 2.75, deepSing));
            float deepFac = (camSide < 0.0) ? 0.92 : max(plungeMix * 0.52, smoothstep(1.90, 0.75, camRk0) * 0.92);
            float bendMetric = bendAcc + max(lastPNorm - 1.25, 0.0) * 1.25;
            float causticFade = 1.0 - smoothstep(2.6, 6.2, bendMetric);
            float midStarFade = 1.0 - smoothstep(1.3, 3.0, bendMetric);
            float causticRing = smoothstep(1.4, 3.4, bendMetric) * (1.0 - smoothstep(4.5, 8.5, bendMetric));
            vec3 sky3D = evalSky3DField(skyDir, dSkyX, dSkyY, trans, gExact, deepFac, side < 0.0, causticFade, midStarFade, causticRing);
            bgCol += sky3D * (sky3DBlend * escSoftFade * w);
        }
    }

    vec3 linearOut = bgCol * trans + diskAcc * (1.0 + 0.22 * deepSing * extRingFade) * w;

    // Signed Zilberman-Ori / Hollands et al. Cauchy flux with HDR roll-off (no flat lavender saturation)
    float fluxSign = clamp(cauchyFlux / max(cauchyDwell, 1.0e-4), -1.0, 1.0);
    vec3 negFluxCol = vec3(0.28, 0.32, 0.96);
    vec3 posFluxCol = mix(vec3(0.32, 0.82, 1.38), vec3(0.92, 0.98, 1.28), clamp((cauchyPeak - 1.2) * 0.45, 0.0, 0.85));
    vec3 sheetCol = mix(negFluxCol, posFluxCol, 0.5 + 0.5 * fluxSign);
    float twistBoost = 1.0 + clamp(cauchyTwist * 3.2, 0.0, 0.45);
    float cHdr = 1.0 - exp(-cauchyDwell * 0.68 * twistBoost);
    linearOut += sheetCol * (cHdr * 1.18 * cauchyVis * w);

    // Physical mass-inflation Cherenkov blue-sheet crossing flash right across r_- = 0.20 (Poisson-Israel 1990;
    // Zilberman-Casals-Ori 2022) — smooth Cartesian turbulence (zero polar pinch) veils caustic fold artifacts
    if (camSide > 0.0 && w > 0.01) {
        float cCross = exp(-pow((camRk0 - rMinus) / 0.082, 2.0));
        if (cCross > 0.005) {
            float rScr2 = dot(scNorm, scNorm);
            float rScr = sqrt(max(rScr2, 1.0e-6));
            float cT = uInteriorDyn.z * (uQuantum.z * 0.66667);
            float p2View = 0.5 * (3.0 * (scNorm.y * scNorm.y) / max(rScr2 + 0.22, 0.22) - 1.0);
            float tA = vnoise(scNorm * 2.3 + vec2(-cT * 0.52, cT * 0.34));
            float tB = vnoise(scNorm * 4.1 + vec2(cT * 0.72, -cT * 0.44) + vec2(tA - 0.5) * 1.15);
            float waveBS = 0.42 + 0.96 * tA * tB;
            float coreVeil = smoothstep(1.38, 0.10, rScr);
            vec3 bsCol = mix(vec3(0.14, 0.28, 0.92), vec3(0.68, 0.92, 1.48), smoothstep(-0.35, 0.72, p2View * 0.55 + coreVeil * 0.85));
            float veilAmt = cCross * cCross * (0.34 + 0.60 * coreVeil);
            linearOut = mix(linearOut, bsCol * (0.48 + 0.78 * waveBS), clamp(veilAmt, 0.0, 0.90));
            linearOut += bsCol * (cCross * coreVeil * waveBS * 0.34 * w);
        }
    }

    if (connAct > 0.001 && px.x >= uWispBBox.x && px.x <= uWispBBox.z && px.y >= uWispBBox.y && px.y <= uWispBBox.w) {
        vec3 wisp = evalTidalWisp(px, uConnPos, uWispP1, uWispP2, uWispP3, clamp(effZoom, 0.15, 5.0), uConnRange);
        float shadowBlock = hitHorizon ? 0.15 : 1.0;
        linearOut += wisp * shadowBlock * connAct;
    }

    vec3 hdrPacked = packHdr(linearOut);
    if (w < 0.08) {
        vec3 desktopRaw = texture(uTex, sampUv(vTexCoord)).rgb;
        fragColor = vec4(mix(desktopRaw, hdrPacked, smoothstep(0.0, 0.08, w)), 1.0);
    } else {
        fragColor = vec4(hdrPacked, 1.0);
    }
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
        std::fprintf(stderr, "[bin-idris] Shader compile error (%s): %s\n", label, log);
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
        std::fprintf(stderr, "[bin-idris] Shader link error (%s): %s\n", label, log);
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
        std::fprintf(stderr, "[bin-idris] eglGetDisplay failed\n");
        return false;
    }
    if (!eglInitialize(eglDisplay_, nullptr, nullptr)) {
        std::fprintf(stderr, "[bin-idris] eglInitialize failed\n");
        return false;
    }
    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        std::fprintf(stderr, "[bin-idris] eglBindAPI failed\n");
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
        std::fprintf(stderr, "[bin-idris] eglChooseConfig failed\n");
        return false;
    }

    const EGLint ctxAttribs[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    eglContext_ = eglCreateContext(eglDisplay_, cfg, EGL_NO_CONTEXT, ctxAttribs);
    if (eglContext_ == EGL_NO_CONTEXT) {
        std::fprintf(stderr, "[bin-idris] eglCreateContext failed\n");
        return false;
    }

    eglWin_ = wl_egl_window_create(surface, physW_, physH_);
    if (!eglWin_) {
        std::fprintf(stderr, "[bin-idris] wl_egl_window_create failed\n");
        return false;
    }

    eglSurface_ = eglCreateWindowSurface(eglDisplay_, cfg, reinterpret_cast<EGLNativeWindowType>(eglWin_), nullptr);
    if (eglSurface_ == EGL_NO_SURFACE) {
        std::fprintf(stderr, "[bin-idris] eglCreateWindowSurface failed\n");
        return false;
    }

    if (!eglMakeCurrent(eglDisplay_, eglSurface_, eglSurface_, eglContext_)) {
        std::fprintf(stderr, "[bin-idris] eglMakeCurrent failed\n");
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
    geoFlipY_ = glGetUniformLocation(progGeo_, "uFlipY");
    geoConnPos_ = glGetUniformLocation(progGeo_, "uConnPos");
    geoConnRange_ = glGetUniformLocation(progGeo_, "uConnRange");

    geoInvHalfMinDim_ = glGetUniformLocation(progGeo_, "uInvHalfMinDim");
    geoEffZoom_ = glGetUniformLocation(progGeo_, "uEffZoom");
    geoFarBlend_ = glGetUniformLocation(progGeo_, "uFarBlend");
    geoCamDist_ = glGetUniformLocation(progGeo_, "uCamDist");
    geoTiltCS_ = glGetUniformLocation(progGeo_, "uTiltCS");
    geoCamPos_ = glGetUniformLocation(progGeo_, "uCamPos");
    geoForward_ = glGetUniformLocation(progGeo_, "uForward");
    geoCamRight_ = glGetUniformLocation(progGeo_, "uCamRight");
    geoCamUp_ = glGetUniformLocation(progGeo_, "uCamUp");
    geoViewHalfAngle_ = glGetUniformLocation(progGeo_, "uViewHalfAngle");
    geoOptZoom_ = glGetUniformLocation(progGeo_, "uOptZoom");
    geoGravStrength_ = glGetUniformLocation(progGeo_, "uGravStrength");
    geoClosePlunge_ = glGetUniformLocation(progGeo_, "uClosePlunge");
    geoHorizonDive_ = glGetUniformLocation(progGeo_, "uHorizonDive");
    geoPlungeMix_ = glGetUniformLocation(progGeo_, "uPlungeMix");
    geoDeepSing_ = glGetUniformLocation(progGeo_, "uDeepSing");
    geoRExit_ = glGetUniformLocation(progGeo_, "uRExit");
    geoDiskROut_ = glGetUniformLocation(progGeo_, "uDiskROut");
    geoSky3DBlend_ = glGetUniformLocation(progGeo_, "uSky3DBlend");
    geoDesktopDiveFade_ = glGetUniformLocation(progGeo_, "uDesktopDiveFade");
    geoEin2DFade_ = glGetUniformLocation(progGeo_, "uEin2DFade");
    geoStarPxScale_ = glGetUniformLocation(progGeo_, "uStarPxScale");
    geoConnAct_ = glGetUniformLocation(progGeo_, "uConnAct");
    geoConnImpactXZ_ = glGetUniformLocation(progGeo_, "uConnImpactXZ");
    geoWispP1_ = glGetUniformLocation(progGeo_, "uWispP1");
    geoWispP2_ = glGetUniformLocation(progGeo_, "uWispP2");
    geoWispP3_ = glGetUniformLocation(progGeo_, "uWispP3");
    geoWispBBox_ = glGetUniformLocation(progGeo_, "uWispBBox");
    geoKsE0_ = glGetUniformLocation(progGeo_, "uKsE0");
    geoKsE1_ = glGetUniformLocation(progGeo_, "uKsE1");
    geoKsE2_ = glGetUniformLocation(progGeo_, "uKsE2");
    geoKsE3_ = glGetUniformLocation(progGeo_, "uKsE3");
    geoKsInfo_ = glGetUniformLocation(progGeo_, "uKsInfo");
    geoKsLcH_ = glGetUniformLocation(progGeo_, "uKsLcH");
    geoKsRadii_ = glGetUniformLocation(progGeo_, "uKsRadii");
    geoInteriorDyn_ = glGetUniformLocation(progGeo_, "uInteriorDyn");
    geoQuantum_ = glGetUniformLocation(progGeo_, "uQuantum");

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
    compSceneTexel_ = glGetUniformLocation(progComposite_, "uSceneTexel");
    compSharpen_ = glGetUniformLocation(progComposite_, "uSharpen");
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
    desktopStaticBaked_ = false;
}

void Renderer::ensureHdrFbos(int sceneW, int sceneH) {
    sceneW = std::max(16, sceneW);
    sceneH = std::max(16, sceneH);
    int tw0 = std::max(4, sceneW >> 2);
    int th0 = std::max(4, sceneH >> 2);
    if (sceneFbo_ && sceneTex_ && sceneW_ == sceneW && sceneH_ == sceneH && bloomW_[0] == tw0 && bloomH_[0] == th0) return;

    sceneW_ = sceneW;
    sceneH_ = sceneH;
    if (!sceneTex_) sceneTex_ = makeTexture();
    glBindTexture(GL_TEXTURE_2D, sceneTex_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, sceneW_, sceneH_, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    if (!sceneFbo_) glGenFramebuffers(1, &sceneFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sceneTex_, 0);

    for (int i = 0; i < kBloomLevels; i++) {
        bloomW_[i] = std::max(4, sceneW_ >> (i + 2));
        bloomH_[i] = std::max(4, sceneH_ >> (i + 2));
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
    if (eglWin_) {
        wl_egl_window_resize(eglWin_, physW_, physH_, 0, 0);
    }
    ensureDesktopFbo(physW_, physH_);
    // HDR scene/bloom FBOs resize lazily inside renderHdrComposite() using params.renderScale
    tetherCache_.valid = false;
}

void Renderer::renderHdrComposite(const RenderParams& params, float cx, float cy, GLuint targetFbo) {
    float rScale = std::max(0.35f, std::min(1.0f, params.renderScale));
    int targetSceneW = std::max(16, static_cast<int>(std::llround(physW_ * rScale)));
    int targetSceneH = std::max(16, static_cast<int>(std::llround(physH_ * rScale)));
    ensureHdrFbos(targetSceneW, targetSceneH);

    auto clampF = [](float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); };
    auto smoothstepF = [&](float e0, float e1, float x) -> float {
        float t = clampF((x - e0) / (e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };
    auto mixF = [](float a, float b, float t) { return a + (b - a) * t; };
    struct V3 { float x, y, z; };
    auto dot3 = [](V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    auto cross3 = [](V3 a, V3 b) -> V3 {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };
    auto norm3 = [&](V3 a) -> V3 {
        float l = std::max(std::sqrt(dot3(a, a)), 1e-8f);
        return {a.x / l, a.y / l, a.z / l};
    };

    float w = clampF(params.warpProgress, 0.0f, 1.0f);
    float resX = std::max(static_cast<float>(params.logicalW), 1.0f);
    float resY = std::max(static_cast<float>(params.logicalH), 1.0f);
    float minDim = std::min(resX, resY);
    float invHalfMinDim = 2.0f / minDim;

    float rawZoom = std::max(params.bhZoom, 0.015f);
    float effZoom = clampF(rawZoom, 0.015f, 1.0e8f);
    float farSpan = 1.0f - smoothstepF(1.65f, 3.80f, effZoom);
    float farBlend = 0.36f * (1.0f - smoothstepF(2.20f, 4.10f, effZoom));

    float zClose = std::log(std::max(effZoom, 1.0f));
    float camDistExt = (effZoom <= 1.0f)
        ? clampF(24.5f * std::pow(effZoom, -0.45f), 24.5f, 52.0f)
        : 1.26f + 23.24f * std::exp(-zClose * 0.68f) / (1.0f + 0.08f * zClose);
    float diveEase = smoothstepF(2.60f, 4.80f, zClose);
    float uDive = std::max(zClose - 2.60f, 0.0f);
    float diveAdvance = (effZoom > 1.0f) ? (0.140f * uDive + 0.042f * std::pow(std::max(uDive - 7.5f, 0.0f), 1.30f)) * diveEase : 0.0f;
    float camDistSigned = camDistExt - diveAdvance;
    float camDist = std::max(std::abs(camDistSigned), 0.14f);
    float outBlend = smoothstepF(1.0f, 0.22f, effZoom);
    float closePlunge = (effZoom > 1.0f) ? smoothstepF(7.8f, 2.6f, camDistExt) : 0.0f;
    float horizonDive = (effZoom > 1.0f) ? smoothstepF(2.85f, 1.35f, camDistSigned) : 0.0f;
    float plungeMix = smoothstepF(4.2f, 1.55f, camDistSigned);
    float deepSing = smoothstepF(1.85f, 0.40f, camDistSigned);

    float tiltProg = (effZoom > 1.0f) ? smoothstepF(1.25f, -0.85f, camDistSigned) : 0.0f;
    float camSide = 1.0f;
    float tiltAng = params.bhTilt + 0.175f * (1.0f - 0.76f * closePlunge) * (1.0f - 0.65f * tiltProg);
    float ct = std::cos(tiltAng);
    float st = std::sin(tiltAng);

    float camPitch = mixF(mixF(0.094f, 0.115f, outBlend), 0.118f, closePlunge);

    // Single continuous Kerr-Schild trajectory: exterior approach -> photon sphere -> Region II ->
    // Cauchy r- -> symmetric ~55 deg polar plunge through 3D Ringularity eye -> r<0 Antiverse
    V3 camPosExt = {0.0f, std::sin(camPitch) * camDistExt, std::cos(camPitch) * camDistExt};
    float dSigned = camDistSigned;
    float thBlend = (effZoom > 1.0f) ? smoothstepF(3.40f, 1.15f, dSigned) : 0.0f;
    float antiOut = std::max(-0.08f - dSigned, 0.0f);
    float steep = smoothstepF(1.60f, 0.25f, dSigned);
    float cyW = 0.50f + 0.30f * steep;
    float czW = std::sqrt(std::max(1.0f - cyW * cyW, 0.16f));
    float rhoMin = 0.030f * std::exp(-(dSigned / 0.36f) * (dSigned / 0.36f));
    float baseY = cyW * dSigned - 0.62f * antiOut;
    float baseZ = czW * dSigned - 0.78f * antiOut;
    V3 camPosThroat = {rhoMin, baseY, baseZ};
    V3 camPos = {
        mixF(camPosExt.x, camPosThroat.x, thBlend),
        mixF(camPosExt.y, camPosThroat.y, thBlend),
        mixF(camPosExt.z, camPosThroat.z, thBlend)
    };
    float camR = std::sqrt(dot3(camPos, camPos));
    camDist = std::max(camR, 0.14f);
    if (thBlend > 0.05f) {
        camSide = (camPos.y >= 0.0f) ? 1.0f : -1.0f;
    }

    V3 rHatExt = norm3(camPosExt);
    V3 phiHatExt = norm3({camPosExt.z, 0.0f, -camPosExt.x});
    V3 rHat = norm3(camPos);

    float rimGl = (effZoom > 1.0f) ? smoothstepF(3.40f, 1.40f, dSigned) * (1.0f - smoothstepF(1.10f, 0.35f, dSigned)) : 0.0f;
    float domeLook = (effZoom > 1.0f) ? smoothstepF(2.80f, 1.05f, dSigned) * (1.0f - smoothstepF(0.62f, 0.16f, dSigned)) : 0.0f;
    float camAz = (closePlunge * 0.28f) * (1.0f - 0.65f * thBlend) + 0.14f * rimGl;
    float cAz = std::cos(camAz), sAz = std::sin(camAz);
    V3 worldUp = {0.0f, 1.0f, 0.0f};
    V3 forwardExt = norm3({
        -rHatExt.x * cAz + phiHatExt.x * sAz,
        -rHatExt.y * cAz + phiHatExt.y * sAz + 0.30f * domeLook,
        -rHatExt.z * cAz + phiHatExt.z * sAz
    });

    V3 lookRing = norm3({-camPos.x, -camPos.y, -camPos.z});
    float inPortal = smoothstepF(0.24f, 0.03f, dSigned) * (1.0f - smoothstepF(-0.03f, -0.30f, dSigned));
    float antiW = smoothstepF(-0.03f, -0.30f, dSigned);
    V3 plungeFwd = norm3({0.0f, -0.78f, -0.62f});
    V3 baseDir = {
        mixF(lookRing.x, plungeFwd.x, 0.85f * inPortal),
        mixF(lookRing.y, plungeFwd.y, 0.85f * inPortal),
        mixF(lookRing.z, plungeFwd.z, 0.85f * inPortal)
    };
    V3 tgtDir = norm3({
        mixF(baseDir.x, lookRing.x, antiW) + phiHatExt.x * (0.12f * rimGl),
        mixF(baseDir.y, lookRing.y, antiW) + 0.48f * domeLook,
        mixF(baseDir.z, lookRing.z, antiW) + phiHatExt.z * (0.12f * rimGl)
    });
    V3 forward = norm3({
        mixF(forwardExt.x, tgtDir.x, thBlend),
        mixF(forwardExt.y, tgtDir.y, thBlend),
        mixF(forwardExt.z, tgtDir.z, thBlend)
    });
    V3 camRight = norm3(cross3(forward, worldUp));
    V3 camUp = norm3(cross3(camRight, forward));

    float optZoom = clampF(effZoom / 52.0f, 1.0f, 1.55f);
    float fovFadeClose = 0.67f / (1.0f + 0.07f * std::log(std::max(effZoom / 35.0f, 1.0f)));
    float fovPlunge = 1.18f + 0.28f * smoothstepF(5.0f, 10.6f, zClose) - 0.58f * smoothstepF(11.8f, 16.5f, zClose);
    float viewHalfAngle = (effZoom <= 1.0f)
        ? (24.5f * 0.67f) / (camDistExt * effZoom)
        : mixF(fovFadeClose, fovPlunge, smoothstepF(2.40f, 5.20f, zClose));

    float gravStrength = mixF(0.18f, 1.0f, w);
    double mKS = 0.50 * static_cast<double>(gravStrength);
    double aKS = 0.40 * static_cast<double>(gravStrength);
    double aK = -aKS;
    double a2K = std::max(aKS * aKS, 1.0e-5);
    double cxD = camPos.x, cyD = camPos.y, czD = camPos.z;
    double rSqC = cxD * cxD + cyD * cyD + czD * czD;
    double qC = rSqC - a2K;
    double discC = std::sqrt(qC * qC + 4.0 * a2K * cyD * cyD + 1.0e-6);
    double r2C = (qC < 0.0)
        ? (2.0 * a2K * cyD * cyD) / std::max(discC - qC, 1.0e-7)
        : 0.5 * (qC + discC);
    double rAbsC = std::sqrt(std::max(r2C, 0.0));
    double rC = static_cast<double>(camSide) * rAbsC;
    // Quantum-corrected Asymptotic Safety / Hayward-type mass m_eff(r) = M * r^4 / (r^4 + l_q^4)
    double lq = 0.032 * static_cast<double>(gravStrength);
    double q4 = lq * lq * lq * lq;
    double r2SqC = r2C * r2C;
    double mEffC = mKS * (r2SqC / (r2SqC + q4));
    double denomSC = r2SqC + a2K * cyD * cyD + 1.0e-6;
    double Hc = mEffC * (r2C * rC) / denomSC;
    double syC = (cyD * static_cast<double>(camSide) >= 0.0) ? 1.0 : -1.0;
    double lyC = syC * std::sqrt(std::max((discC - qC) / (2.0 * a2K), 0.0));
    double lcD[3] = {
        (rC * cxD + aK * czD) / (r2C + a2K),
        lyC,
        (rC * czD - aK * cxD) / (r2C + a2K)
    };
    double camRk0 = rC;

    // 4D Kerr-Schild Orthonormal Tetrad (Gram-Schmidt wrt g_{mu nu} = eta_{mu nu} + 2 H_c l_mu l_nu)
    double alphaMax = (2.0 * std::max(Hc, 0.0)) / (1.0 + 2.0 * std::max(Hc, 0.0));
    double fallW = (camSide > 0.0f && Hc > 0.0) ? static_cast<double>(smoothstepF(4.2f, 1.35f, static_cast<float>(rC))) : 0.0;
    double alp = fallW * alphaMax;
    double vObs[4] = {1.0, -alp * lcD[0], -alp * lcD[1], -alp * lcD[2]};

    auto g4Dot = [&](const double u4[4], const double w4[4]) -> double {
        double lu = u4[0] + u4[1] * lcD[0] + u4[2] * lcD[1] + u4[3] * lcD[2];
        double lw = w4[0] + w4[1] * lcD[0] + w4[2] * lcD[1] + w4[3] * lcD[2];
        double eta = -u4[0] * w4[0] + u4[1] * w4[1] + u4[2] * w4[2] + u4[3] * w4[3];
        return eta + 2.0 * Hc * lu * lw;
    };

    double e0[4], e1[4], e2[4], e3[4];
    double n0 = std::sqrt(std::max(-g4Dot(vObs, vObs), 1.0e-8));
    for (int k = 0; k < 4; ++k) e0[k] = vObs[k] / n0;

    auto orthSpatial = [&](const V3& dir, const double* prev0, const double* prev1, double out[4]) {
        double w4[4] = {0.0, dir.x, dir.y, dir.z};
        double c0 = g4Dot(e0, w4);
        for (int k = 0; k < 4; ++k) w4[k] += c0 * e0[k];
        if (prev0) {
            double c1 = g4Dot(prev0, w4);
            for (int k = 0; k < 4; ++k) w4[k] -= c1 * prev0[k];
        }
        if (prev1) {
            double c2 = g4Dot(prev1, w4);
            for (int k = 0; k < 4; ++k) w4[k] -= c2 * prev1[k];
        }
        double ns = std::sqrt(std::max(g4Dot(w4, w4), 1.0e-8));
        for (int k = 0; k < 4; ++k) out[k] = w4[k] / ns;
    };
    orthSpatial(forward, nullptr, nullptr, e3);
    orthSpatial(camRight, e3, nullptr, e1);
    orthSpatial(camUp, e3, e1, e2);

    // Exact complex Weyl scalar Psi_2 = -m_eff(r) / (r - i a cos theta)^3 (electric tidal Re, magnetic frame-drag Im)
    double zRe = rC, zIm = -aKS * lyC;
    double sigC = std::max(zRe * zRe + zIm * zIm, 1.0e-6);
    double izRe = zRe / sigC, izIm = -zIm / sigC;
    double iz2Re = izRe * izRe - izIm * izIm, iz2Im = 2.0 * izRe * izIm;
    double iz3Re = iz2Re * izRe - iz2Im * izIm, iz3Im = iz2Re * izIm + iz2Im * izRe;
    double psi2Re = -mEffC * iz3Re;
    double psi2Im = -mEffC * iz3Im;

    // Exact Kerr frame-dragging angular speed omega(r, theta) = 2 m_eff a r / ((r^2+a^2)^2 - a^2 Delta sin^2 theta)
    double sin2Th = (cxD * cxD + czD * czD) / std::max(rSqC, 1.0e-5);
    double deltaC = r2C - 2.0 * mEffC * rAbsC + a2K;
    double omegaDen = (r2C + a2K) * (r2C + a2K) - a2K * std::max(deltaC, 0.0) * sin2Th;
    double omegaRaw = (2.0 * mEffC * aKS * rAbsC) / std::max(omegaDen, 0.08);
    double magWeyl = std::min(1.5, 0.14 * std::log1p(std::abs(psi2Im)));
    double interiorMix = (camSide < 0.0f) ? 1.0 : static_cast<double>(smoothstepF(3.2f, 0.9f, camDist));
    double cauchyProx = static_cast<double>(smoothstepF(1.30f, 0.25f, static_cast<float>(rAbsC)));
    double fdRate = std::min(0.38, 0.05 + 0.42 * omegaRaw + 0.08 * magWeyl) * static_cast<double>(smoothstepF(4.2f, 1.0f, static_cast<float>(rAbsC)));
    double infallRate = (camSide < 0.0f ? -0.58 : 0.42) * (0.45 + 0.55 * cauchyProx);
    double cauchyRate = 0.85 + 2.40 * cauchyProx;
    if (lastDynTime_ < 0.0f || params.bhTime < lastDynTime_) {
        fdPhase_ = std::fmod(static_cast<double>(params.bhTime) * fdRate, 6.283185307179586);
        infallPhase_ = std::fmod(static_cast<double>(params.bhTime) * infallRate, 128.0);
        cauchyPhase_ = std::fmod(static_cast<double>(params.bhTime) * cauchyRate, 628.31853);
    } else {
        double dtDyn = clampF(params.bhTime - lastDynTime_, 0.0f, 0.1f);
        fdPhase_ = std::fmod(fdPhase_ + dtDyn * fdRate, 6.283185307179586);
        infallPhase_ = std::fmod(infallPhase_ + dtDyn * infallRate, 128.0);
        cauchyPhase_ = std::fmod(cauchyPhase_ + dtDyn * cauchyRate, 628.31853);
    }
    lastDynTime_ = params.bhTime;

    // Gentle dynamic tidal breathing weighted by exact electric Weyl curvature |Re(Psi_2)|
    if (interiorMix > 0.01) {
        float tidalW = static_cast<float>(std::min(0.020, 0.008 + 0.0038 * std::log1p(std::abs(psi2Re))));
        float sway = static_cast<float>(tidalW * interiorMix);
        float swayR = sway * static_cast<float>(std::sin(cauchyPhase_ * 0.62));
        float swayU = sway * static_cast<float>(std::cos(cauchyPhase_ * 0.47)) * 0.72f;
        forward = norm3({
            forward.x + camRight.x * swayR + camUp.x * swayU,
            forward.y + camRight.y * swayR + camUp.y * swayU,
            forward.z + camRight.z * swayR + camUp.z * swayU
        });
        camRight = norm3(cross3(forward, worldUp));
        camUp = norm3(cross3(camRight, forward));
        orthSpatial(forward, nullptr, nullptr, e3);
        orthSpatial(camRight, e3, nullptr, e1);
        orthSpatial(camUp, e3, e1, e2);
    }

    float diskROut = mixF(11.80f, 15.20f, clampF(farBlend * 2.8f, 0.0f, 1.0f));
    float rsExtHit = mixF(0.35f, 1.02f, w);
    float rExit = std::max(diskROut + 2.5f, (camDistExt <= 26.0f) ? camDistExt * 1.06f : camDistExt * 1.05f);
    float lapse0 = std::sqrt(std::max(1.0f - gravStrength / std::max(camDist, 1.02f), 0.04f));
    float spinY = -mixF(0.28f, 0.42f, farSpan) * gravStrength * gravStrength;
    double rPlusD = mKS + std::sqrt(std::max(mKS * mKS - aKS * aKS, 0.0));
    double rMinusD = mKS - std::sqrt(std::max(mKS * mKS - aKS * aKS, 0.0));
    double omPlusD = aKS / std::max(rPlusD * rPlusD + a2K, 1.0e-6);
    double omMinusD = aKS / std::max(rMinusD * rMinusD + a2K, 1.0e-6);
    double dOmegaD = omMinusD - omPlusD;
    // Exact Bardeen-Press-Teukolsky (1972) prograde ISCO radius for dimensionless spin a* = a/M
    double aStarD = aKS / std::max(mKS, 1.0e-6);
    double oneMinusA2 = std::max(1.0 - aStarD * aStarD, 0.0);
    double Z1 = 1.0 + std::cbrt(oneMinusA2) * (std::cbrt(1.0 + aStarD) + std::cbrt(1.0 - aStarD));
    double Z2 = std::sqrt(3.0 * aStarD * aStarD + Z1 * Z1);
    double rIscoD = mKS * (3.0 + Z2 - std::sqrt(std::max((3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2), 0.0)));
    float tFlow = std::fmod(params.bhTime * 0.55f, 62.831853f);

    float sky3DBlend = smoothstepF(5.50f, 2.80f, camDistSigned);
    float desktopDiveFade = 1.0f - smoothstepF(1.10f, 2.40f, effZoom);
    float ein2DFade = 1.0f - smoothstepF(1.00f, 1.45f, effZoom);
    float starPxScale = std::pow(clampF(effZoom, 0.05f, 18.0f), -0.58f);

    bool rangeVisible = (params.connEnd > params.connStart) && (params.connEnd >= -0.02f) && (params.connStart <= 1.02f);
    float connAct = (params.connActive && rangeVisible && params.connStrength > 0.01f && w > 0.02f)
        ? params.connStrength * w * smoothstepF(3.20f, 5.50f, camDistExt)
        : 0.0f;
    float connImpX = 0.0f, connImpZ = 0.0f;
    float wispP1X = cx, wispP1Y = cy, wispP2X = cx, wispP2Y = cy, wispP3X = cx, wispP3Y = cy;
    float bboxMinX = 0.0f, bboxMinY = 0.0f, bboxMaxX = -1.0f, bboxMaxY = -1.0f;
    if (connAct > 0.001f) {
        bool cacheHit = tetherCache_.valid
            && std::fabs(tetherCache_.connX - params.connX) < 0.1f
            && std::fabs(tetherCache_.connY - params.connY) < 0.1f
            && std::fabs(tetherCache_.cx - cx) < 0.1f
            && std::fabs(tetherCache_.cy - cy) < 0.1f
            && std::fabs(tetherCache_.zoom - effZoom) < 1e-4f * std::max(1.0f, effZoom)
            && std::fabs(tetherCache_.tilt - params.bhTilt) < 1e-4f
            && std::fabs(tetherCache_.warp - w) < 1e-4f
            && std::fabs(tetherCache_.logW - resX) < 0.5f
            && std::fabs(tetherCache_.logH - resY) < 0.5f;
        if (cacheHit) {
            connImpX = tetherCache_.impX;
            connImpZ = tetherCache_.impZ;
            wispP1X = tetherCache_.p1x;
            wispP1Y = tetherCache_.p1y;
            wispP2X = tetherCache_.p2x;
            wispP2Y = tetherCache_.p2y;
            wispP3X = tetherCache_.p3x;
            wispP3Y = tetherCache_.p3y;
            bboxMinX = tetherCache_.bbMinX;
            bboxMinY = tetherCache_.bbMinY;
            bboxMaxX = tetherCache_.bbMaxX;
            bboxMaxY = tetherCache_.bbMaxY;
        } else {
        auto evalKerrCpu = [&](V3 p, V3 v, float r2, float r) -> V3 {
            V3 L = cross3(p, v);
            float invR2 = 1.0f / std::max(r2, 1e-4f);
            float invR3 = invR2 / std::max(r, 1e-3f);
            float l2 = dot3(L, L);
            float schw = -1.5f * gravStrength * l2 * invR3 * invR2;
            float s3 = 3.0f * spinY * p.y * invR2;
            V3 Bg = {-s3 * p.x * invR3, (spinY - s3 * p.y) * invR3, -s3 * p.z * invR3};
            V3 aLT = cross3(v, Bg);
            return {p.x * schw + aLT.x, p.y * schw + aLT.y, p.z * schw + aLT.z};
        };

        auto traceDepthPlane = [&](float scx, float scy, float targetFwdDist, V3& outPos) -> bool {
            V3 rdEye = norm3({
                forward.x + (camRight.x * scx - camUp.x * scy) * viewHalfAngle,
                forward.y + (camRight.y * scx - camUp.y * scy) * viewHalfAngle,
                forward.z + (camRight.z * scx - camUp.z * scy) * viewHalfAngle
            });
            float drh = dot3(rdEye, rHat);
            float invL0 = 1.0f / lapse0;
            V3 pos = camPos;
            V3 vel = {
                rHat.x * drh + (rdEye.x - rHat.x * drh) * invL0,
                rHat.y * drh + (rdEye.y - rHat.y * drh) * invL0,
                rHat.z * drh + (rdEye.z - rHat.z * drh) * invL0
            };
            float r2 = dot3(pos, pos);
            float r = std::sqrt(std::max(r2, 1e-4f));
            V3 a0 = evalKerrCpu(pos, vel, r2, r);
            float d0 = (pos.x - camPos.x) * forward.x + (pos.y - camPos.y) * forward.y + (pos.z - camPos.z) * forward.z;
            for (int i = 0; i < 60; i++) {
                float vLen = std::max(std::sqrt(dot3(vel, vel)), 1.0f);
                float stepK = (r > 5.0f) ? mixF(0.14f, 0.22f, smoothstepF(5.0f, 14.0f, r)) : 0.14f;
                float stepDt = clampF(stepK * r / vLen, 0.002f, 3.20f);
                V3 nextPos = {
                    pos.x + vel.x * stepDt + 0.5f * stepDt * stepDt * a0.x,
                    pos.y + vel.y * stepDt + 0.5f * stepDt * stepDt * a0.y,
                    pos.z + vel.z * stepDt + 0.5f * stepDt * stepDt * a0.z
                };
                float nr2 = dot3(nextPos, nextPos);
                float nr = std::sqrt(std::max(nr2, 1e-4f));
                V3 vHalf = {vel.x + a0.x * stepDt, vel.y + a0.y * stepDt, vel.z + a0.z * stepDt};
                V3 a1 = evalKerrCpu(nextPos, vHalf, nr2, nr);
                V3 nextVel = {
                    vel.x + 0.5f * stepDt * (a0.x + a1.x),
                    vel.y + 0.5f * stepDt * (a0.y + a1.y),
                    vel.z + 0.5f * stepDt * (a0.z + a1.z)
                };
                float d1 = (nextPos.x - camPos.x) * forward.x + (nextPos.y - camPos.y) * forward.y + (nextPos.z - camPos.z) * forward.z;
                if (d0 <= targetFwdDist && targetFwdDist <= d1) {
                    float tc = (targetFwdDist - d0) / std::max(d1 - d0, 1e-6f);
                    float quad = 0.25f * stepDt * stepDt * tc * (1.0f - tc);
                    outPos = {
                        mixF(pos.x, nextPos.x, tc) - (a0.x + a1.x) * quad,
                        mixF(pos.y, nextPos.y, tc) - (a0.y + a1.y) * quad,
                        mixF(pos.z, nextPos.z, tc) - (a0.z + a1.z) * quad
                    };
                    return true;
                }
                if (nr < rsExtHit) return false;
                pos = nextPos;
                vel = nextVel;
                r2 = nr2;
                r = nr;
                a0 = a1;
                d0 = d1;
            }
            return false;
        };

        auto projectGeodesic = [&](V3 pt3D, float& outPxX, float& outPxY) {
            V3 v = {pt3D.x - camPos.x, pt3D.y - camPos.y, pt3D.z - camPos.z};
            float tgtD = std::max(dot3(v, forward), 0.2f);
            float scx = dot3(v, camRight) / (tgtD * viewHalfAngle);
            float scy = -dot3(v, camUp) / (tgtD * viewHalfAngle);
            const float eps = 0.005f;
            for (int it = 0; it < 5; it++) {
                V3 h{};
                if (!traceDepthPlane(scx, scy, tgtD, h)) break;
                V3 diff = {pt3D.x - h.x, pt3D.y - h.y, pt3D.z - h.z};
                float ex = dot3(diff, camRight);
                float ey = dot3(diff, camUp);
                if (ex * ex + ey * ey < 1e-6f) break;
                V3 hx{}, hy{};
                if (!traceDepthPlane(scx + eps, scy, tgtD, hx)) break;
                if (!traceDepthPlane(scx, scy + eps, tgtD, hy)) break;
                V3 dhx = {hx.x - h.x, hx.y - h.y, hx.z - h.z};
                V3 dhy = {hy.x - h.x, hy.y - h.y, hy.z - h.z};
                float j00 = dot3(dhx, camRight) / eps, j10 = dot3(dhx, camUp) / eps;
                float j01 = dot3(dhy, camRight) / eps, j11 = dot3(dhy, camUp) / eps;
                float det = j00 * j11 - j01 * j10;
                if (std::fabs(det) < 1e-7f) break;
                float dscx = (j11 * ex - j01 * ey) / det;
                float dscy = (-j10 * ex + j00 * ey) / det;
                float stepLen = std::hypot(dscx, dscy);
                if (stepLen > 0.25f) {
                    dscx *= 0.25f / stepLen;
                    dscy *= 0.25f / stepLen;
                }
                scx += dscx;
                scy += dscy;
            }
            float rotX = scx * (minDim * 0.5f);
            float rotY = scy * (minDim * 0.5f);
            outPxX = cx + (rotX * ct + rotY * st);
            outPxY = cy + (-rotX * st + rotY * ct);
        };

        float relSX = params.connX - cx;
        float relSY = params.connY - cy;
        float rotSX = relSX * ct - relSY * st;
        float rotSY = relSX * st + relSY * ct;
        float scStarX = rotSX * invHalfMinDim;
        float scStarY = rotSY * invHalfMinDim;

        float dCenter = std::max(-dot3(camPos, forward), 0.5f);
        float zDepthShift = clampF(scStarY * viewHalfAngle * dCenter * 0.22f, -2.5f, 2.5f);
        float tgtDStar = std::max(2.0f, dCenter - zDepthShift);
        V3 star3D{};
        if (!traceDepthPlane(scStarX, scStarY, tgtDStar, star3D)) {
            V3 rdStar = norm3({
                forward.x + (camRight.x * scStarX - camUp.x * scStarY) * viewHalfAngle,
                forward.y + (camRight.y * scStarX - camUp.y * scStarY) * viewHalfAngle,
                forward.z + (camRight.z * scStarX - camUp.z * scStarY) * viewHalfAngle
            });
            star3D = {camPos.x + rdStar.x * tgtDStar, camPos.y + rdStar.y * tgtDStar, camPos.z + rdStar.z * tgtDStar};
        }

        float r0 = std::hypot(star3D.x, star3D.z);
        float y0 = star3D.y;
        float phi0 = std::atan2(star3D.z, star3D.x);
        float rEnd = std::min(mixF(3.5f, 3.8f, farSpan), std::max(1.8f, r0 * 0.56f));
        float kR = std::log(std::max(r0 / rEnd, 1.05f));
        float sweepTot = mixF(0.36f, 0.44f, farSpan);

        // Single C^inf Keplerian angular-momentum inspiral (dphi/dt ~ (r0/r)^1.40) without piecewise elbow kinks
        constexpr int kSteps = 12;
        float cumPhi[kSteps + 1]{};
        for (int i = 1; i <= kSteps; i++) {
            float tMid = (static_cast<float>(i) - 0.5f) / static_cast<float>(kSteps);
            float fMid = 0.72f * tMid + 0.28f * tMid * tMid;
            float rMid = r0 * std::exp(-kR * fMid);
            float omegaRel = std::pow(std::max(r0 / std::max(rMid, 0.5f), 1.0f), 1.40f);
            cumPhi[i] = cumPhi[i - 1] + omegaRel;
        }
        float normPhi = std::max(cumPhi[kSteps], 1e-5f);

        auto sampleRoche3D = [&](float t) -> V3 {
            float tc = clampF(t, 0.0f, 1.0f);
            float f = 0.72f * tc + 0.28f * tc * tc;
            float r = r0 * std::exp(-kR * f);
            float y = y0 * std::pow(std::max(0.0f, 1.0f - tc / 0.94f), 1.35f);
            float scaled = tc * static_cast<float>(kSteps);
            int idx = std::min(kSteps - 1, static_cast<int>(scaled));
            float frac = scaled - static_cast<float>(idx);
            float phiFrac = mixF(cumPhi[idx], cumPhi[idx + 1], frac) / normPhi;
            float phi = phi0 + sweepTot * phiFrac;
            return {std::cos(phi) * r, y, std::sin(phi) * r};
        };

        V3 impPt = sampleRoche3D(0.76f);
        connImpX = impPt.x;
        connImpZ = impPt.z;

        float q1x = params.connX, q1y = params.connY;
        float q2x = params.connX, q2y = params.connY;
        float q3x = cx, q3y = cy;
        projectGeodesic(sampleRoche3D(1.0f / 3.0f), q1x, q1y);
        projectGeodesic(sampleRoche3D(2.0f / 3.0f), q2x, q2y);
        projectGeodesic(sampleRoche3D(1.0f), q3x, q3y);

        wispP1X = (-5.0f * params.connX + 18.0f * q1x - 9.0f * q2x + 2.0f * q3x) / 6.0f;
        wispP1Y = (-5.0f * params.connY + 18.0f * q1y - 9.0f * q2y + 2.0f * q3y) / 6.0f;
        wispP2X = ( 2.0f * params.connX -  9.0f * q1x + 18.0f * q2x - 5.0f * q3x) / 6.0f;
        wispP2Y = ( 2.0f * params.connY -  9.0f * q1y + 18.0f * q2y - 5.0f * q3y) / 6.0f;
        wispP3X = q3x;
        wispP3Y = q3y;

        float pad = 56.0f * clampF(effZoom, 0.15f, 5.0f);
        bboxMinX = std::min({params.connX, wispP1X, wispP2X, wispP3X}) - pad;
        bboxMinY = std::min({params.connY, wispP1Y, wispP2Y, wispP3Y}) - pad;
        bboxMaxX = std::max({params.connX, wispP1X, wispP2X, wispP3X}) + pad;
        bboxMaxY = std::max({params.connY, wispP1Y, wispP2Y, wispP3Y}) + pad;

        tetherCache_ = {
            true,
            params.connX, params.connY, cx, cy,
            effZoom, params.bhTilt, w,
            resX, resY,
            connImpX, connImpZ,
            wispP1X, wispP1Y, wispP2X, wispP2Y, wispP3X, wispP3Y,
            bboxMinX, bboxMinY, bboxMaxX, bboxMaxY
        };
        }
    }

    glDisable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo_);
    glViewport(0, 0, sceneW_, sceneH_);
    glUseProgram(progGeo_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, desktopTex_);
    glUniform1i(geoTex_, 0);
    glUniform2f(geoItemSize_, static_cast<float>(params.logicalW), static_cast<float>(params.logicalH));
    glUniform2f(geoCenter_, cx, cy);
    glUniform1f(geoTime_, params.bhTime);
    glUniform1f(geoWarp_, params.warpProgress);
    glUniform1f(geoTilt_, params.bhTilt);
    glUniform1i(geoFlipY_, 1);
    glUniform2f(geoConnPos_, params.connX, params.connY);
    glUniform2f(geoConnRange_, params.connStart, params.connEnd);

    glUniform1f(geoInvHalfMinDim_, invHalfMinDim);
    glUniform1f(geoEffZoom_, effZoom);
    glUniform1f(geoFarBlend_, farBlend);
    glUniform1f(geoCamDist_, camDist);
    glUniform2f(geoTiltCS_, ct, st);
    glUniform3f(geoCamPos_, camPos.x, camPos.y, camPos.z);
    glUniform3f(geoForward_, forward.x, forward.y, forward.z);
    glUniform3f(geoCamRight_, camRight.x, camRight.y, camRight.z);
    glUniform3f(geoCamUp_, camUp.x, camUp.y, camUp.z);
    glUniform1f(geoViewHalfAngle_, viewHalfAngle);
    glUniform1f(geoOptZoom_, optZoom);
    glUniform1f(geoGravStrength_, gravStrength);
    glUniform1f(geoClosePlunge_, closePlunge);
    glUniform1f(geoHorizonDive_, horizonDive);
    glUniform1f(geoPlungeMix_, plungeMix);
    glUniform1f(geoDeepSing_, deepSing);
    glUniform1f(geoRExit_, rExit);
    glUniform1f(geoDiskROut_, diskROut);
    glUniform1f(geoSky3DBlend_, sky3DBlend);
    glUniform1f(geoDesktopDiveFade_, desktopDiveFade);
    glUniform1f(geoEin2DFade_, ein2DFade);
    glUniform1f(geoStarPxScale_, starPxScale);
    glUniform1f(geoConnAct_, connAct);
    glUniform2f(geoConnImpactXZ_, connImpX, connImpZ);
    glUniform2f(geoWispP1_, wispP1X, wispP1Y);
    glUniform2f(geoWispP2_, wispP2X, wispP2Y);
    glUniform2f(geoWispP3_, wispP3X, wispP3Y);
    glUniform4f(geoWispBBox_, bboxMinX, bboxMinY, bboxMaxX, bboxMaxY);
    glUniform4f(geoKsE0_, static_cast<float>(e0[0]), static_cast<float>(e0[1]), static_cast<float>(e0[2]), static_cast<float>(e0[3]));
    glUniform4f(geoKsE1_, static_cast<float>(e1[0]), static_cast<float>(e1[1]), static_cast<float>(e1[2]), static_cast<float>(e1[3]));
    glUniform4f(geoKsE2_, static_cast<float>(e2[0]), static_cast<float>(e2[1]), static_cast<float>(e2[2]), static_cast<float>(e2[3]));
    glUniform4f(geoKsE3_, static_cast<float>(e3[0]), static_cast<float>(e3[1]), static_cast<float>(e3[2]), static_cast<float>(e3[3]));
    glUniform4f(geoKsInfo_, camSide, static_cast<float>(camRk0), static_cast<float>(mKS), static_cast<float>(aKS));
    glUniform4f(geoKsLcH_, static_cast<float>(lcD[0]), static_cast<float>(lcD[1]), static_cast<float>(lcD[2]), static_cast<float>(Hc));
    glUniform4f(geoKsRadii_, static_cast<float>(rPlusD), static_cast<float>(rMinusD), static_cast<float>(rPlusD * 0.99), tFlow);
    glUniform4f(geoInteriorDyn_, static_cast<float>(fdPhase_), static_cast<float>(infallPhase_), static_cast<float>(cauchyPhase_), static_cast<float>(interiorMix));
    glUniform4f(geoQuantum_, static_cast<float>(lq), static_cast<float>(q4), static_cast<float>(dOmegaD), static_cast<float>(rIscoD));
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
            int sw = (i == 0) ? sceneW_ : bloomW_[i - 1];
            int sh = (i == 0) ? sceneH_ : bloomH_[i - 1];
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
    glUniform2f(compSceneTexel_, 1.0f / static_cast<float>(sceneW_), 1.0f / static_cast<float>(sceneH_));
    float sharpenAmt = (rScale < 0.99f) ? clampF((1.0f - rScale) * 1.15f, 0.0f, 0.65f) : 0.0f;
    glUniform1f(compSharpen_, sharpenAmt);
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
    desktopStaticBaked_ = false;
    g_object_unref(rgba);
    return true;
}

void Renderer::uploadUiSurface(const uint8_t* data, int w, int h, int rx, int ry, int rw, int rh) {
    if (!ready_ || !data || w <= 0 || h <= 0) return;
    if (!uiTex_) uiTex_ = makeTexture();
    glBindTexture(GL_TEXTURE_2D, uiTex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    if (uiTexW_ != w || uiTexH_ != h) {
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
        uiTexW_ = w;
        uiTexH_ = h;
    } else if (rw > 0 && rh > 0 && rx >= 0 && ry >= 0 && rx + rw <= w && ry + rh <= h) {
        glPixelStorei(GL_UNPACK_ROW_LENGTH, w);
        const uint8_t* subPtr = data + (static_cast<size_t>(ry) * w + rx) * 4;
        glTexSubImage2D(GL_TEXTURE_2D, 0, rx, ry, rw, rh, GL_RGBA, GL_UNSIGNED_BYTE, subPtr);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    } else {
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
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
            desktopStaticBaked_ = false;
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
    if (!winTextures_.empty()) {
        for (const auto& wi : wins) {
            if (winTextures_.count(wi.bareAddr)) liveReadyCount++;
        }
    }
    const bool canLens = (progGeo_ != 0) && (params.snapReady || hasWallpaper || hasOutput || liveReadyCount > 0 || params.warpProgress > 0.001f);

    if (canLens) {
        bool useSnapBase = hasOutput && (!hasWallpaper || (!params.hasPanned && liveReadyCount == 0));
        bool bgChanged = (bakedBgCol_.a < 0.0f)
            || std::fabs(bakedBgCol_.r - params.bgCol.r) > 1e-4f
            || std::fabs(bakedBgCol_.g - params.bgCol.g) > 1e-4f
            || std::fabs(bakedBgCol_.b - params.bgCol.b) > 1e-4f;
        bool canCacheStaticDesktop = !params.hasPanned && liveReadyCount == 0 && (useSnapBase || !hasOutput);
        if (!canCacheStaticDesktop || !desktopStaticBaked_ || bgChanged) {
            glBindFramebuffer(GL_FRAMEBUFFER, desktopFbo_);
            glViewport(0, 0, physW_, physH_);
            glDisable(GL_BLEND);
            glClearColor(params.bgCol.r, params.bgCol.g, params.bgCol.b, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);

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

            if (liveReadyCount > 0) {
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
            }

            // Top 30px Waybar strip preserved above panning windows (skip when outputTex_ was just blitted full-screen)
            if (hasOutput && !useSnapBase && !params.hasFullscreenWin) {
                float LH = static_cast<float>(std::max(1.0, params.logicalH));
                float barH = 30.0f;
                float vEnd = clampVal(barH / LH, 0.0f, 1.0f);
                float yBot = 1.0f - 2.0f * (barH / LH);
                drawBlit(outputTex_, -1.0f, 1.0f, 1.0f, yBot, 0.0f, 0.0f, 1.0f, vEnd, outIsBgra_, !outHasAlpha_, 1.0f);
            }

            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            desktopStaticBaked_ = canCacheStaticDesktop;
            bakedBgCol_ = params.bgCol;
        }
    }

    if (!params.snapReady && params.warpProgress <= 0.001f) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, physW_, physH_);
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        eglSwapBuffers(eglDisplay_, eglSurface_);
        return;
    }

    float cx = static_cast<float>(params.logicalW) * 0.5f + params.surfOffsetX;
    float cy = static_cast<float>(params.logicalH) * 0.5f - 12.0f + params.surfOffsetY;

    if (canLens) {
        renderHdrComposite(params, cx, cy, 0);
    } else {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, physW_, physH_);
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        glClear(GL_COLOR_BUFFER_BIT);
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
    desktopStaticBaked_ = false;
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
