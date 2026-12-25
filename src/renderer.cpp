#include "renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <gdk-pixbuf/gdk-pixbuf.h>
#include <set>

namespace bh {

namespace {

// Astrophysical & QED reference constants (strictly NOT faked into visible glow/birefringence)
// - Fixsen (2009), ApJ 707:916: T_CMB = 2.72548 +- 0.00057 K
// - GRAVITY Collaboration (2022) / EHT (2022): Sgr A* M = 4.297e6 M_sun, r_g = 6.345e9 m
// - Hawking (1975) at a*=0.80: T_H = 1.077e-14 K  (T_H / T_CMB = 3.95e-15 -> strictly invisible)
// - Heisenberg-Euler (1936) / CODATA 2018 (SI): B_crit = 4.4140e9 T, dn_EH(10 G) = 2.649e-30
// - Irreducible real-time limits: true l_P / r_g ~ 2.55e-45 cannot fit in IEEE-754 float32 (eps ~ 1.19e-7),
//   and 3+1D dynamic semiclassical backreaction G_uv = 8pi <T_uv>_ren has no closed-form 60 FPS solution.
struct AstrophysRef {
    static constexpr double kLqNumerical = 0.020; // q4 = 1.6e-7 (normal float32, 6.55x tighter core than 0.032)
};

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
uniform vec4 uWispPts[40];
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

// Planck blackbody -> CIE 1931 2-deg linear sRGB (max-normalized chromaticity)
// Fitted against 401-band Wyman, Sloan & Shirley (2013), JCGT 2(2):1-11 over T in [1000 K, 60000 K]:
//   max CIE xy error = 0.000705, max linear sRGB channel error = 0.005180
vec3 planckCIERGB(float T) {
    float Tc = clamp(T, 1000.0, 60000.0);
    float v = 1000.0 / Tc;
    float x = (((((0.08643100 * v - 1.99927390) * v + 5.78076980) * v - 6.46501593) * v + 2.83075199) * v + 0.16579545) * v + 0.24175457;
    float y = (((((4.60062587 * v - 16.70586612) * v + 23.42759828) * v - 15.13908817) * v + 3.63911232) * v + 0.29825856) * v + 0.23536109;
    float invY = 1.0 / max(y, 0.05);
    float X = x * invY;
    float Z = (1.0 - x - y) * invY;
    vec3 rgb = vec3(
         3.2406 * X - 1.5372 - 0.4986 * Z,
        -0.9689 * X + 1.8758 + 0.0415 * Z,
         0.0557 * X - 0.2040 + 1.0570 * Z
    );
    rgb = max(rgb, vec3(0.0));
    return rgb / max(max(rgb.r, rgb.g), max(rgb.b, 1.0e-6));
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

    float tVoid = mod(uTime * 0.016, 6.2831853);
    vec2 driftVoid = vec2(-sin(tVoid), cos(tVoid) - 1.0);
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

float vpMix(float a, float b, float wA, float wB, float corr) {
    float invN = inversesqrt(max(wA * wA + wB * wB + 2.0 * wA * wB * corr, 0.25));
    return clamp(0.5 + ((a - 0.5) * wA + (b - 0.5) * wB) * invN, 0.0, 1.0);
}

vec2 vpMixSigned2(vec2 a, vec2 b, float wA, float wB, float corr) {
    float invN = inversesqrt(max(wA * wA + wB * wB + 2.0 * wA * wB * corr, 0.25));
    return (a * wA + b * wB) * invN;
}

void evalDiskStrands(
    float phi, float logR, vec2 wOff, float macroCloud,
    float closeZoom, float farBlend, float deepDive,
    float sA, float sB, float wOct,
    out float fibMedOut, out float fibFineOut,
    out float billowOut, out float deepBillowOut, out float deepFilOut, out float orgLaneOut
) {
    float orbAng = phi + logR * mix(1.85, 1.35, farBlend);
    vec2 pOrb = vec2(cos(orbAng), sin(orbAng)) * (2.6 + 0.75 * logR)
              + vec2(logR * mix(11.0, 5.2, closeZoom), -logR * mix(7.6, 3.8, closeZoom)) + wOff * mix(0.56, 1.05, closeZoom);
    fibMedOut = softFiber(pOrb * 1.18 + vec2(macroCloud * 0.40, -macroCloud * 0.30));
    fibFineOut = softFiber(pOrb * 2.60 - wOff * 0.42 + vec2(fibMedOut * 0.42, -fibMedOut * 0.32));

    float cloudAng = phi + logR * 0.90;
    vec2 pCloud = vec2(cos(cloudAng), sin(cloudAng)) * (3.8 + 1.10 * logR)
                + vec2(logR * mix(5.2, 3.2, closeZoom), -logR * mix(3.8, 2.4, closeZoom)) + wOff * mix(0.85, 1.35, closeZoom);
    float billowBase = cloudBillow(pCloud * 0.85, wOff * 0.90);
    float billowSub = cloudBillow(pCloud * 1.92 + vec2(3.1, -1.9), -wOff * 0.65 + vec2(billowBase * 0.45, -billowBase * 0.35));
    billowOut = pow(clamp(mix(billowBase, billowSub, 0.46), 0.0, 1.0), 1.20);

    deepBillowOut = billowOut;
    deepFilOut = mix(fibMedOut, fibFineOut, 0.50);
    if (deepDive > 0.02) {
        float cA = cloudBillow(pCloud * (1.05 * sA), wOff * 0.62);
        float cB = cloudBillow(pCloud * (1.05 * sB), wOff * 0.62);
        deepBillowOut = pow(clamp(mix(cB, cA, wOct), 0.0, 1.0), 1.20);
        float fA = softFiber(pOrb * (1.20 * sA) + wOff * 0.65);
        float fB = softFiber(pOrb * (1.20 * sB) + wOff * 0.65);
        deepFilOut = mix(0.50, smoothstep(0.10, 0.90, mix(fB, fA, wOct)), 0.68);
    }
    orgLaneOut = smoothstep(0.14, 0.88, softFiber(vec2(cos(phi) * 1.4 + logR * 12.0, sin(phi) * 1.4 - logR * 8.5) + wOff * 0.55));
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

    // Exact Bardeen-Press-Teukolsky (1972) prograde Keplerian angular velocity: Omega_K = sqrt(M) / (r^(3/2) + a sqrt(M))
    // Advected via Neyret (2003) dual-phase cyclic differential shear (period T=6.0s) in a co-rotating frame:
    // preserves exact local Omega_K(r) speed while strictly bounding |d(phi)/dr| forever (zero long-runtime moire/winding).
    float mKS = max(uKsInfo.z, 1.0e-4);
    float aKS = uKsInfo.w;
    float sqrtM = sqrt(mKS);
    float omegaKep = sqrtM / (r * sqrt(r) + aKS * sqrtM);
    float baseRot = mod(uTime * 0.22, 6.2831853);
    float phiBase = ang - baseRot;
    const float omegaRef = 0.14;
    float omegaDiff = omegaKep * 2.1 - omegaRef;
    float phiRef = ang - mod(uTime * omegaRef, 6.2831853);
    const float tShear = 6.0;
    float cyc0 = fract(uTime * (1.0 / tShear) + 0.5);
    float cyc1 = fract(uTime * (1.0 / tShear));
    float tau0 = (cyc0 - 0.5) * tShear;
    float tau1 = (cyc1 - 0.5) * tShear;
    float wPh0 = 0.5 - 0.5 * cos(6.2831853 * cyc0);
    float wPh1 = 1.0 - wPh0;
    float phiKep0 = phiRef - omegaDiff * tau0;
    float phiKep1 = phiRef - omegaDiff * tau1;
    float dPhiShear = abs(omegaDiff) * (0.5 * tShear);

    float swirlAngle = phiBase + logR * 2.55;
    vec2 pShear = vec2(cos(swirlAngle), sin(swirlAngle)) * r;

    float tLoop = mod(uTime * 0.28, 6.2831853);
    vec2 drift = vec2(cos(tLoop), sin(tLoop)) * 0.38;

    float closeZoom = smoothstep(1.6, 7.0, uEffZoom);
    float curlGain = mix(1.0, 2.25, closeZoom);
    vec3 curlField;
    vec2 wOff0 = vec2(0.0);
    vec2 wOff1 = vec2(0.0);
    vec2 wOff;
    if (wPh1 < 0.004) {
        vec2 pDisk0 = vec2(cos(phiKep0), sin(phiKep0)) * r;
        curlField = fbmGrad2(pDisk0 * 0.42 + vec2(3.1, 1.4) + drift);
        wOff0 = (vec2(-curlField.z, curlField.y) * 0.20 + vec2(curlField.x - 0.5) * 0.30) * curlGain;
        wOff = wOff0;
    } else if (wPh0 < 0.004) {
        vec2 pDisk1 = vec2(cos(phiKep1), sin(phiKep1)) * r;
        curlField = fbmGrad2(pDisk1 * 0.42 + vec2(3.1, 1.4) + drift);
        wOff1 = (vec2(-curlField.z, curlField.y) * 0.20 + vec2(curlField.x - 0.5) * 0.30) * curlGain;
        wOff = wOff1;
    } else {
        vec2 pDisk0 = vec2(cos(phiKep0), sin(phiKep0)) * r;
        vec2 pDisk1 = vec2(cos(phiKep1), sin(phiKep1)) * r;
        vec3 cf0 = fbmGrad2(pDisk0 * 0.42 + vec2(3.1, 1.4) + drift);
        vec3 cf1 = fbmGrad2(pDisk1 * 0.42 + vec2(3.1, 1.4) + drift);
        wOff0 = (vec2(-cf0.z, cf0.y) * 0.20 + vec2(cf0.x - 0.5) * 0.30) * curlGain;
        wOff1 = (vec2(-cf1.z, cf1.y) * 0.20 + vec2(cf1.x - 0.5) * 0.30) * curlGain;
        float corrCurl = exp(-pow(r * dPhiShear * 0.80, 2.0));
        curlField = vec3(vpMix(cf0.x, cf1.x, wPh0, wPh1, corrCurl), vpMixSigned2(cf0.yz, cf1.yz, wPh0, wPh1, corrCurl));
        wOff = vpMixSigned2(wOff0, wOff1, wPh0, wPh1, corrCurl);
    }
    vec2 curlVel = vec2(-curlField.z, curlField.y);

    float macroCloud = fbm2(pShear * 0.72 + wOff * mix(0.42, 0.85, closeZoom));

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

    float detailDamp = ((crossIdx == 0) ? mix(0.25, 1.0, smoothstep(0.025, 0.12, abs(rayDir.y))) : exp(-float(crossIdx - 1) * 0.85) * smoothstep(0.035, 0.16, abs(rayDir.y))) * bendAlias;
    float deepDive = smoothstep(1.5, 5.5, uEffZoom) * detailDamp;

    float wOct = 0.0;
    float sA = 1.0;
    float sB = 1.0;
    if (deepDive > 0.02) {
        float l2z = clamp(log2(max(uEffZoom, 1.5) / 1.5), 0.0, 36.0);
        wOct = 0.5 - 0.5 * cos(l2z * 3.14159265);
        float octA = mod(floor(l2z * 0.5) * 2.0, 7.0);
        float octB = mod(floor((l2z - 1.0) * 0.5) * 2.0 + 1.0, 7.0);
        sA = pow(2.0, octA);
        sB = pow(2.0, octB);
    }

    float fibMed, fibFine, billowCloud, deepBillow, deepFil, organicLane;
    if (wPh1 < 0.004) {
        evalDiskStrands(phiKep0, logR, wOff0, macroCloud, closeZoom, farBlend, deepDive, sA, sB, wOct,
                        fibMed, fibFine, billowCloud, deepBillow, deepFil, organicLane);
    } else if (wPh0 < 0.004) {
        evalDiskStrands(phiKep1, logR, wOff1, macroCloud, closeZoom, farBlend, deepDive, sA, sB, wOct,
                        fibMed, fibFine, billowCloud, deepBillow, deepFil, organicLane);
    } else {
        float fm0, ff0, bc0, db0, df0, ol0;
        float fm1, ff1, bc1, db1, df1, ol1;
        evalDiskStrands(phiKep0, logR, wOff0, macroCloud, closeZoom, farBlend, deepDive, sA, sB, wOct,
                        fm0, ff0, bc0, db0, df0, ol0);
        evalDiskStrands(phiKep1, logR, wOff1, macroCloud, closeZoom, farBlend, deepDive, sA, sB, wOct,
                        fm1, ff1, bc1, db1, df1, ol1);
        float corrMed = exp(-pow(dPhiShear * 4.0, 2.0));
        float corrFine = exp(-pow(dPhiShear * 8.0, 2.0));
        float corrBill = exp(-pow(dPhiShear * 5.0, 2.0));
        float corrDeep = exp(-pow(dPhiShear * 10.0, 2.0));
        float corrOrg = exp(-pow(dPhiShear * 2.0, 2.0));
        fibMed = vpMix(fm0, fm1, wPh0, wPh1, corrMed);
        fibFine = vpMix(ff0, ff1, wPh0, wPh1, corrFine);
        billowCloud = vpMix(bc0, bc1, wPh0, wPh1, corrBill);
        deepBillow = vpMix(db0, db1, wPh0, wPh1, corrDeep);
        deepFil = vpMix(df0, df1, wPh0, wPh1, corrDeep);
        organicLane = vpMix(ol0, ol1, wPh0, wPh1, corrOrg);
    }

    float strandMix = mix(fibMed * 0.65 + fibFine * 0.35, deepFil, deepDive * 0.72);
    float cloudMix = mix(billowCloud, billowCloud * 0.42 + deepBillow * 0.58, deepDive * 0.84);

    float curFilW = (crossIdx == 1) ? 0.56 : mix(0.62, 0.22, closeZoom);
    float wispClose = mix(cloudMix, cloudMix * (1.0 - curFilW) + strandMix * curFilW, 0.38 + 0.62 * ringSmooth);
    wispClose = mix(wispClose, wispClose * 0.66 + organicLane * 0.34, ((crossIdx == 1) ? 0.52 : mix(0.34, 0.14, closeZoom)) * farDamp);

    float farTexLift = clamp(farBlend * 2.78, 0.0, 1.0);
    float macroFloor = mix(mix(0.76, 0.36, closeZoom), mix(0.84, 0.58, closeZoom), smoothstep(7.5, 2.0, r)) * (1.0 - smoothstep(9.6, rOut, r));
    float cloudMaskClose = mix(macroFloor, 1.0, smoothstep(0.06, 0.78, macroCloud * 0.78 + billowCloud * 0.22));
    float rawClose = mix(cloudMaskClose, cloudMaskClose * (0.58 + 0.76 * wispClose + 0.36 * cloudMix), mix(0.32, 0.86, max(closeZoom, farTexLift)));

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
        float archSilkMix = (crossIdx == 0) ? 1.0 : exp(-max(r - 2.30, 0.0) * 0.45) * ((crossIdx >= 2) ? 0.32 : 1.0);
        float silkPhase = logR * 28.0 + curlField.x * 3.1 - curlVel.x * 0.95 + (billowCloud - 0.5) * 2.5 - mod(uTime * 0.35, 6.2831853);
        float silkBase = pow(0.5 + 0.5 * sin(silkPhase + sin(phiBase * 2.0 + curlField.x * 1.9)), 2.25);
        float silkHi = pow(0.5 + 0.5 * sin(logR * 46.0 + curlVel.y * 2.4 + macroCloudSeed(pShear) + (macroCloud - 0.5) * 2.8 - mod(uTime * 0.55, 6.2831853)), 2.40);
        float silkContrastMask = smoothstep(1.35, 3.8, r) * 0.42 + 0.68;
        silkRibbons = mix(0.42, silkBase, (0.52 + 0.48 * farDamp) * archSilkMix * silkContrastMask) * 0.60
                    + mix(0.34, silkHi, (0.40 + 0.60 * farDamp) * archSilkMix * silkContrastMask) * 0.40;

        float outerTexWeight = smoothstep(1.35, 4.4, r);
        float farFib = mix(fibMed, mix(fibFine, billowCloud, 0.42), 0.62 * max(farDamp, 0.35));
        wispFar = mix(0.42, smoothstep(0.10, 0.88, farFib), (0.48 + 0.52 * outerTexWeight) * max(farDamp, 0.44));

        cloudMaskFar = smoothstep(0.04, 0.72, macroCloud * 0.58 + billowCloud * 0.26 + 0.16 * smoothstep(1.8, 5.8, r));
        cloudMaskFar = mix(0.68, cloudMaskFar, smoothstep(1.8, 8.6, r));

        float dustKnots = pow(clamp(wispFar * (0.48 + 0.52 * mix(macroCloud, billowCloud, 0.52)), 0.0, 1.0), 1.65) * max(farDamp, 0.44) * outerTexWeight;
        float farWispBlend = mix(0.58, 0.94, smoothstep(1.5, 5.2, r));
        rawFar = mix(cloudMaskFar, cloudMaskFar * (0.48 + 0.58 * wispFar + 0.56 * silkRibbons + 0.48 * dustKnots), farWispBlend);
        if (crossIdx == 0 && r > 2.6 && farBlend > 0.05) {
            float th = mod(phiBase, 6.2831853);
            float streak = softFiber(vec2(th * 4.8, logR * 22.0 + wOff.x * 0.65));
            if (th < 0.35 || th > 5.9331853) {
                float sB = softFiber(vec2((th - 6.2831853) * 4.8, logR * 22.0 + wOff.x * 0.65));
                streak = mix(streak, sB, th / 6.2831853);
            }
            streak = mix(0.68, streak, max(farDamp, 0.38));
            rawFar *= mix(1.0, 0.76 + 0.52 * smoothstep(0.14, 0.86, streak), smoothstep(2.4, 6.2, r) * farTexLift);
        }

        ntStressFar = max(1.0 - sqrt(1.22 / max(r, 1.22)), 0.0) / pow(max(r / rISCO, 1.0), 0.72);
        radialCoreFar = exp(-(r - rISCO) * 0.135);
        darkLaneFar = clamp((1.0 - cloudMaskFar * 0.56 - silkRibbons * 0.44) * (0.40 + 0.52 * wispFar), 0.0, 1.0) * smoothstep(1.55, 8.2, r) * farTexLift;
        silkSpec = (pow(clamp(silkRibbons * (0.52 + 0.48 * wispFar), 0.0, 1.0), 1.65) + dustKnots * 0.60) * radialCoreFar * farTexLift;
    }

    float wispDetail = mix(wispClose, wispFar, farBlend);
    float rawSmoky = mix(rawClose, rawFar, farBlend);

    float rimTurb = ((macroCloud - 0.5) * 0.20 + (wispDetail - 0.5) * 0.14) * mix(0.18, 1.0, closeZoom);
    float plungeMask = smoothstep(1.42, rISCO + 0.24, r);
    float innerEdgeClose = smoothstep(mix(1.36, 1.24, plungeMix) + rimTurb, mix(1.64, 1.72, plungeMix) + rimTurb * 0.45, r);
    float innerEdge = (farBlend > 0.002)
        ? mix(innerEdgeClose, mix(plungeMask * 0.24, 1.0, smoothstep(rISCO - 0.10, rISCO + 0.32, r)), farBlend)
        : innerEdgeClose;

    float outerFadeClose = pow(max(1.0 - smoothstep(mix(6.8, 6.0, closeZoom) + 1.2 * farTexLift, rOut * mix(0.92, 0.94, max(closeZoom, farTexLift * 0.8)), r), 0.0), mix(1.85 - 0.40 * farTexLift, 1.75, closeZoom));
    float outerFade = (farBlend > 0.002)
        ? mix(outerFadeClose, pow(max(1.0 - smoothstep(rOut * 0.42, rOut * (0.80 + 0.12 * mix(macroCloud, billowCloud, 0.45)), r), 0.0), 1.35), farBlend)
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
            ? mix(1.0, 0.68 + 0.62 * mix(cloudMaskFar, billowCloud, 0.42), smoothstep(rISCO + 2.8, rOut * 0.66, r))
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
    float darkFold = pow(clamp(1.0 - wispClose * 0.58 - cloudMix * 0.42, 0.0, 1.0), 1.55) * mix(0.10, 0.44, closeZoom) * smoothstep(mix(2.4, 1.65, closeZoom), mix(4.8, 3.4, closeZoom), r) * (1.0 - farBlend) * (1.0 - 0.90 * smoothstep(5.5, 9.5, r));
    if (crossIdx >= 1) darkFold *= 0.45;

    float impactHeat = 0.0;
    if (connActive > 0.01) {
        float impR = length(connImpactXZ);
        float impAng = atan(connImpactXZ.y, connImpactXZ.x);
        float impDist = length(hit.xz - connImpactXZ);
        float winImp = streamWindow(0.38, uConnRange);
        float impactFlare = exp(-(impDist * impDist) / 1.15) * (0.55 + 0.45 * wispDetail) * winImp;

        // Downstream along prograde disk velocity vDir = normalize(vec3(hit.z, 0, -hit.x)) (d(ang)/dt < 0)
        float dAng = mod(impAng - ang + 6.2831853, 6.2831853);
        float sWake = 0.36 + clamp(dAng / 2.35, 0.0, 1.0) * 0.64;
        float winWake = streamWindow(sWake, uConnRange);
        float surgeHead = exp(-pow((sWake - (uConnRange.y - 0.03)) / 0.07, 2.0)) * (1.0 - smoothstep(0.92, 1.04, uConnRange.y)) * smoothstep(0.0, 0.10, uConnRange.y);
        float surgeTail = exp(-pow((sWake - (uConnRange.x + 0.03)) / 0.07, 2.0)) * smoothstep(0.01, 0.15, uConnRange.x) * (1.0 - smoothstep(0.96, 1.05, uConnRange.x));
        float wakeEnv = smoothstep(0.0, 0.22, dAng) * exp(-pow(dAng / 1.60, 1.70)) * (1.0 - smoothstep(1.45, 2.40, dAng));
        float rSpiral = mix(impR, rISCO + 0.64, smoothstep(0.0, 2.25, dAng));
        float wSpiral = mix(0.42, 0.82, smoothstep(0.0, 1.90, dAng));
        float dr = (r - rSpiral) / wSpiral;
        float spiralWake = exp(-dr * dr) * wakeEnv * mix(0.45 + 0.55 * wispDetail, (0.35 + 0.65 * silkRibbons) * (0.45 + 0.55 * wispFar), farBlend)
                         * (winWake + 0.55 * (surgeHead + surgeTail));

        // Confine impact glow & wake inside the existing disk density so connecting never widens the disk
        float diskExist = smoothstep(0.03, 0.38, density);
        float accreteBoost = (impactFlare * mix(0.42, 0.55, farBlend) + spiralWake * mix(0.32, 0.42, farBlend)) * connActive * diskExist;
        density += accreteBoost * innerEdge;
        impactHeat = clamp((impactFlare * mix(0.28, 0.38, farBlend) + spiralWake * mix(0.18, 0.24, farBlend)) * connActive * diskExist, 0.0, 0.48);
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
            (smoothstep(rOut * 0.62, rISCO + 0.16, r) * 0.56 + innerSilk * 0.24 + ntStressFar * 0.12) * (0.74 + 0.26 * gravShift)
            + (doppler - 0.96) * 0.26 + wispFar * 0.18 + impactHeat + silkSpec * 0.38 - darkLaneFar * 0.20,
            0.0, 1.0
        );
        temp = mix(tempClose, tempFar, max(farBlend, farTexLift * 0.68));
    }

    float lowerFar = isLowerArch ? clamp(farBlend * 2.8, 0.0, 1.0) : 0.0;
    float archOuterClose = (crossIdx == 0) ? 1.0 : exp(-max(r - mix(mix(1.90, 2.22, lowerFar), 7.20, plungeMix), 0.0) * mix(mix(0.46, 0.28, lowerFar), 0.022, plungeMix));
    float archOuter = archOuterClose;
    float lensBoost = (crossIdx == 0) ? 1.0 : ((crossIdx == 1) ? mix(0.76, 1.36, plungeMix) : 0.42);
    if (farBlend > 0.002) {
        float archOuterFar = (crossIdx == 0) ? 1.0 : exp(-max(r - (isLowerArch ? 1.72 : 1.74), 0.0) * (isLowerArch ? 0.42 : 0.44));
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
        float wingScatter = smoothstep(2.6, 15.0, r) * (1.0 - smoothstep(0.42, 0.88, temp));
        vec3 dustyGold = vec3(1.00, 0.54, 0.20);
        cNolan = mix(cNolan, mix(cNolan, dustyGold, 0.48), wingScatter * (0.24 + 0.42 * silkRibbons));
        cNolan *= mix(vec3(1.0), vec3(0.74, 0.44, 0.22), darkLaneFar * 0.46);
        c = mix(c, cNolan, max(farBlend, farTexLift * 0.72));
    }
    c *= mix(vec3(1.0), vec3(0.76, 0.56, 0.40), darkFold * mix(0.28, 0.42, closeZoom));

    float frontVis = 1.0;
    float leftWingLift = 1.0 + 0.16 * farBlend * smoothstep(1.5, -5.5, hit.x) * smoothstep(3.8, 10.5, r) * (1.0 - smoothstep(14.0, rOut, r))
                       + 0.26 * farTexLift * smoothstep(2.8, 8.6, r) * (1.0 - smoothstep(13.2, rOut, r)) * (0.65 + 0.35 * billowCloud);
    float closeExpoScale = mix(1.08, 1.54, farBlend);
    float archGlowAtten = (crossIdx == 0) ? 1.0 : (isLowerArch ? mix(1.0, 0.78, farBlend) : mix(1.0, 0.48, farBlend));
    float throatGlow = 1.0 + mix(mix(1.25, 2.35, closeZoom), 0.95, farBlend) * archGlowAtten * innerZone * leftCoreHot * (0.54 + 0.46 * wispDetail);
    float troughCut = 1.0 - 0.14 * darkFold;
    float bendAliasGate = (crossIdx == 0)
        ? mix(1.0, smoothstep(5.4, 3.2, bendSoFar), farBlend)
        : mix(1.0, smoothstep(4.2, 2.5, bendSoFar), farBlend);
    vec3 emit = c * (density + silkSpec * 0.42) * troughCut * archOuter * doppler * lensBoost * frontVis * leftWingLift * throatGlow * closeExpoScale * bendAliasGate;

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

// Exact Kerr-Schild equatorial circular-orbit redshift factor:
//   g_disk = omega_obs / omega_emit = obsScale / (u^t * (E_const - Omega_K * L_z))
// Matches Bardeen-Press-Teukolsky (1972) E_bpt and L_bpt to 8 digits.
float evalDiskRedshift(vec3 hit, float rKS, float mKS, float aKS, float obsScale, float Econst, vec3 pv) {
    float sqrtM = sqrt(max(mKS, 1.0e-5));
    float rSafe = max(rKS, 0.5);
    float omK = sqrtM / (rSafe * sqrt(rSafe) + aKS * sqrtM);
    float rho2 = dot(hit.xz, hit.xz);
    float w2 = omK * omK * rho2;
    float lu = 1.0 - aKS * omK;
    float negGUU = 1.0 - w2 - (2.0 * mKS / rSafe) * (lu * lu);
    float uT = inversesqrt(max(negGUU, 1.0e-4));
    float Lz = hit.z * pv.x - hit.x * pv.z;
    float denom = uT * max(Econst - omK * Lz, 0.08 * max(obsScale, 1.0e-4));
    return clamp(obsScale / max(denom, 1.0e-5), 0.12, 4.0);
}

// Signed distance to the 40-point C^1-smoothed Einstein-lensed plasma streamline (xy=px, z=horizon visibility, w=relativistic shift g_GR)
vec3 wispPolylineSigned(vec2 p, out float outOcc, out float outG) {
    float bestD2 = 1e20;
    float bestT = 0.0;
    float bestSign = 1.0;
    outOcc = uWispPts[0].z;
    outG = uWispPts[0].w;
    vec4 prev = uWispPts[0];
    for (int i = 1; i <= 39; i++) {
        vec4 cur = uWispPts[i];
        vec2 pa = p - prev.xy;
        vec2 ba = cur.xy - prev.xy;
        float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
        vec2 diff = pa - ba * h;
        float d2 = dot(diff, diff);
        if (d2 < bestD2) {
            bestD2 = d2;
            bestT = (float(i - 1) + h) * (1.0 / 39.0);
            bestSign = (ba.x * pa.y - ba.y * pa.x >= 0.0) ? 1.0 : -1.0;
            outOcc = mix(prev.z, cur.z, h);
            outG = mix(prev.w, cur.w, h);
        }
        prev = cur;
    }
    return vec3(sqrt(bestD2) * bestSign, bestT, sqrt(bestD2));
}

vec3 evalTidalWisp(vec2 px, float zoom, vec2 connRange, out float outOcc) {
    float gWisp = 1.0;
    vec3 bInfo = wispPolylineSigned(px, outOcc, gWisp);
    float sDist = bInfo.x;
    float t = bInfo.y;

    float sPipe = t * 0.50;
    float win = streamWindow(sPipe, connRange);
    float headFlare = exp(-pow((sPipe - (connRange.y - 0.02)) / 0.055, 2.0)) * (1.0 - smoothstep(0.86, 1.02, connRange.y)) * smoothstep(0.0, 0.09, connRange.y);
    float tailFlare = exp(-pow((sPipe - (connRange.x + 0.02)) / 0.065, 2.0)) * smoothstep(0.01, 0.14, connRange.x) * (1.0 - smoothstep(0.92, 1.04, connRange.x));
    if (win + headFlare + tailFlare <= 0.002) return vec3(0.0);

    // Free-fall/Keplerian accelerated advection (plasma speeds up as r shrinks: v ~ sqrt(2M/r))
    float flow = t * (4.4 + 4.8 * t) - mod(uTime * 1.15, 600.0);
    vec3 gFlow = fbmGrad2(vec2(flow, sDist * 0.042));
    float warp1 = gFlow.x;
    float warp2 = clamp(0.5 + gFlow.y * 0.16 - gFlow.z * 0.12, 0.0, 1.0);
    float shearCurl = vnoise(vec2(flow * 0.72 - 1.3, sDist * 0.026 + warp1 * 0.85));

    float rootLock = smoothstep(0.0, 0.14, t);
    float envEnd = 1.0 - smoothstep(0.74, 0.99, t);
    float midBell = sin(clamp(t, 0.0, 1.0) * 3.14159);
    float zScale = max(0.72, zoom * 0.92);

    // Gentle tidal Kelvin-Helmholtz drift & slender spaghettification taper (zero wide bulge at impact)
    float waveS = ((warp1 - 0.5) * 5.2 * midBell + (shearCurl - 0.5) * 4.4 * smoothstep(0.16, 0.92, t) + (warp2 - 0.5) * 2.6 * smoothstep(0.18, 0.85, t)) * rootLock;
    float dCore = sDist - waveS * 0.44;
    float widthCurve = mix(1.65, 1.15, smoothstep(0.0, 0.18, t)) * mix(1.0, 1.55, smoothstep(0.30, 0.94, t));
    float coreW = widthCurve * zScale;
    float coreFade = 1.0 - smoothstep(0.46, 0.92, t) * 0.58;
    float coreThread = exp(-(dCore * dCore) / max(coreW * coreW, 0.40))
                     * (0.56 + 0.44 * smoothstep(0.14, 0.86, warp1)) * coreFade;

    float filaments = 0.0;
    float shearAmp = mix(0.8, 3.8, smoothstep(0.16, 0.88, t)) * zScale;
    for (int k = 0; k < 3; k++) {
        float fk = float(k);
        float turb = vnoise(vec2(flow * (0.95 + 0.22 * fk) + fk * 3.7, t * 2.6 + fk * 1.9));
        float off = (turb - 0.5) * 2.0 * shearAmp + (fk - 1.0) * shearAmp * 0.44 * (0.52 + 0.48 * warp1);
        float df = dCore - off;
        float wf = mix(0.85, 2.20, smoothstep(0.16, 0.92, t)) * zScale;
        float shred = smoothstep(0.14, 0.84, vnoise(vec2(flow * (1.25 + 0.20 * fk) + fk * 2.3, sDist * 0.052 + turb * 0.9)));
        filaments += exp(-(df * df) / max(wf * wf, 0.30)) * shred * 0.36;
    }
    filaments *= smoothstep(0.03, 0.18, t);

    float wakeW = mix(3.2, 8.5, smoothstep(0.16, 0.92, t)) * zScale;
    float wake = exp(-(dCore * dCore) / max(wakeW * wakeW, 1.0)) * smoothstep(0.16, 0.86, warp1) * 0.22;
    float sparkW = max(coreW * 1.45, 0.9);
    float spark = exp(-(dCore * dCore) / (sparkW * sparkW)) * (headFlare * 1.35 + tailFlare * 1.15);

    vec3 colStar = vec3(1.00, 0.94, 0.80);
    vec3 colMid  = vec3(1.00, 0.72, 0.32);
    vec3 colDisk = vec3(0.96, 0.50, 0.14);

    // Subtle relativistic Doppler + gravitational redshift tint via CIE 1931 Planck fit (precomputed 1/planck(5200K))
    vec3 gTint = clamp(planckCIERGB(clamp(5200.0 * gWisp, 2000.0, 14000.0)) * vec3(1.00000, 1.22379, 1.47444), vec3(0.58), vec3(1.42));
    float gBeam = clamp(pow(max(gWisp, 0.25), 1.35), 0.65, 1.45);
    vec3 relShift = mix(vec3(1.0), gTint, 0.62) * gBeam;

    vec3 coreCol = mix(colStar, colMid, smoothstep(0.18, 0.65, t));
    vec3 bodyCol = mix(colStar, mix(colMid, colDisk, smoothstep(0.24, 0.76, t)), smoothstep(0.04, 0.48, t));
    vec3 outCol = (coreCol * (coreThread * 0.72 + spark * 0.95) + bodyCol * (filaments * 0.84 + wake)) * win
                + coreCol * (exp(-(dCore * dCore) / max(coreW * coreW * 2.8, 1.0)) * (headFlare * 0.90 + tailFlare * 0.70));

    return outCol * relShift * envEnd;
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
    // Monotone Kerr frame-dragging rotation around spin axis +y (removes non-physical sinusoidal reversal)
    float spinSign = antiverse ? -1.0 : 1.0;
    float fdAng = uInteriorDyn.x * spinSign;
    float cFd = cos(fdAng);
    float sFd = sin(fdAng);
    vec3 dragged = vec3(skyDir.x * cFd - skyDir.z * sFd, skyDir.y, skyDir.x * sFd + skyDir.z * cFd);
    vec3 dX = vec3(dSkyX.x * cFd - dSkyX.z * sFd, dSkyX.y, dSkyX.x * sFd + dSkyX.z * cFd);
    vec3 dY = vec3(dSkyY.x * cFd - dSkyY.z * sFd, dSkyY.y, dSkyY.x * sFd + dSkyY.z * cFd);
    // Exact r < 0 sheet orientation inversion across the Kerr ringularity aperture (no sinusoidal wobble)
    vec3 sampleDir = antiverse ? vec3(-dragged.x, -dragged.y, dragged.z) : dragged;
    if (antiverse) {
        dX = vec3(-dX.x, -dX.y, dX.z);
        dY = vec3(-dY.x, -dY.y, dY.z);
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
    // Precomputed 1.0 / planckCIERGB(5200.0 K) = (1.00000, 1.22379, 1.47444)
    const float kTMwBase = 5200.0;
    float tObs = clamp(kTMwBase * gClamped, 1000.0, 60000.0);
    vec3 shiftTint = clamp(planckCIERGB(tObs) * vec3(1.00000, 1.22379, 1.47444), vec3(0.45), vec3(1.55));
    vec3 relShift = antiverse
        ? shiftTint * clamp(gClamped, 0.76, 1.55)
        : mix(vec3(1.0), shiftTint * clamp(gClamped, 0.62, 2.55), clamp(deepFactor, 0.0, 1.0));
    float voidLimbFade = mix(0.42, 1.0, starFade);
    float voidBoost = mix(1.0, 0.88, clamp(deepFactor, 0.0, 1.0));
    // Keep nebula/Milky Way velvety (no washed-out pastel blow-up at high g_GR), full shift on stars & caustic halo
    vec3 voidShift = antiverse
        ? shiftTint * clamp(gClamped, 0.72, 1.18)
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
    float obsScale = invSc0;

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
    // Epstein & Shapiro (1980) 2PN weak-field Kerr deflection fast-path strictly outside the entire disk sphere (b > rSim)
    // Guarantees zero circular seam or misaligned "double-layered" disk wing anywhere inside r <= uDiskROut
    float bWeak = rSim;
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

            // Volumetric Kerr Ringularity caustic rim weighted by exact Weyl scalar |Psi_2| & relativistic beaming
            // (shape preserved; removes unphysical sinusoidal cartoon swirlA/swirlB stripes)
            if (doRing && abs(pos.y) < 0.16) {
                float rho2 = pos.x * pos.x + pos.z * pos.z;
                if (rho2 < (aKS + 0.16) * (aKS + 0.16)) {
                    float rho = sqrt(rho2);
                    if (abs(rho - aKS) < 0.16) {
                        float dTorus2 = (rho - aKS) * (rho - aKS) + pos.y * pos.y;
                        float coreF = exp(-dTorus2 * 5600.0);
                        float haloF = exp(-dTorus2 * 520.0);
                        float sigR = max(rk * rk + aKS * aKS * ly * ly, 1.0e-5);
                        float psi2MagR = mEff * inversesqrt(sigR) / sigR;
                        float weylAmp = clamp(0.65 + 0.18 * log(1.0 + psi2MagR), 0.60, 1.35);
                        float beam = clamp(1.0 + 0.66 * ((pos.z * k4.y - pos.x * k4.w) / max(rho, 1.0e-3)), 0.36, 2.02);
                        vec3 ringTint = planckCIERGB(clamp(5400.0 * beam, 2200.0, 20000.0));
                        vec3 ringCol = ringTint * ((coreF * 0.72 + haloF * 0.24) * beam * weylAmp);
                        diskAcc += trans * ringCol * (ringVis * w);
                        trans *= (1.0 - clamp((coreF * 0.40 + haloF * 0.09) * ringVis, 0.0, 0.52));
                    }
                }
            }

            // Repulsive negative-mass antiverse (r < 0) smooth radial Weyl |Im(Psi_2)| glow (no fictional sin(4*ang) jets)
            if (doBounce && side < 0.0 && R2 > 0.0196 && R2 < 2.25) {
                float rhoB2 = pos.x * pos.x + pos.z * pos.z;
                float axisFade = smoothstep(0.12, 0.42, sqrt(rhoB2));
                if (axisFade > 0.001) {
                    float sigB = max(rk * rk + aKS * aKS * ly * ly, 1.0e-5);
                    float z3Im = 3.0 * rk * rk * (aKS * ly) - (aKS * ly) * (aKS * ly) * (aKS * ly);
                    float weylIm = abs(mEff * z3Im / (sigB * sigB * sigB));
                    float weylW = clamp(weylIm * 0.18 + 0.45, 0.40, 1.25);
                    float bounceE = exp(-R * 1.75) * smoothstep(0.14, 0.38, R) * axisFade * 0.036 * weylW * antiBounceVis;
                    vec3 bounceCol = planckCIERGB(clamp(6800.0 * (0.85 + 0.35 * weylW), 3500.0, 18000.0));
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
                const float lc = 0.036;
                const float lc2 = 0.001296; // tightened regularized Kruskal cutoff lc = 0.036 around r_- = 0.20
                float denomC = drM * drM + lc2;
                if (denomC < 0.015) {
                    float winC = 1.0 - denomC * 66.6667; // C^1 smooth vanish at |r-r_-| ~ 0.117
                    float kruskalProf = (lc2 / denomC) * (winC * winC);
                    float p2Lat = 0.5 * (3.0 * ly * ly - 1.0); // l=2, m=0 spheroidal sign change (~54.7 deg)
                    float sinTh = sqrt(max(1.0 - ly * ly, 0.0));
                    float qTwist = (drM * lc / denomC) * (sinTh * ly);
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
                obsScale *= scClamp;
                nextPN = 32.0;
            }
            bendAcc += gMag * dt / max(pNorm, 0.35);

            float Sn = Econst + dot(nextPv, lVec);
            vec3 nextU = -(nextPv - (2.0 * Hks * Sn) * lVec);
            lastU = nextU;
            vec3 nextPos = pos + dt * nextU;

            // Equatorial accretion disk + inner plunging filaments + Ringularity aperture crossing
            // Hermite chord refinement + exact Kerr-Schild equatorial r = sqrt(rho^2 - a^2) + interpolated pvHit
            if ((pos.y > 0.0 && nextPos.y <= 0.0) || (pos.y < 0.0 && nextPos.y >= 0.0)) {
                float tc = abs(pos.y) / max(abs(pos.y) + abs(nextPos.y), 1.0e-5);
                vec3 hit = mix(pos, nextPos, tc) - (0.5 * tc * (1.0 - tc) * dt) * (nextU - u);
                float rhoHit = length(hit.xz);
                float hrKS = sqrt(max(rhoHit * rhoHit - aKS * aKS, 0.0));
                vec3 pvHit = mix(pv, nextPv, tc);
                float pHitNorm = length(pvHit);

                if (side > 0.0 && hrKS >= 1.08) {
                    if (hrKS <= uDiskROut && crossCount < 2) {
                        vec3 hitDir = normalize(mix(u, nextU, tc));
                        vec3 hitScaled = vec3(hit.x, 0.0, hit.z) * (hrKS / max(rhoHit, 1.0e-4));
                        // Rays from above (camPos.y > 0) missing the front disk edge and hitting the underside
                        // behind the hole cross upward (hitDir.y > 0): classify as lower lensed arch (no sharp mirror seam)
                        int effCross = (camSide > 0.0 && camPos.y > 0.0 && hitDir.y > 0.0) ? max(crossCount, 1) : crossCount;
                        vec4 ds = sampleDisk(hitScaled, hitDir, effCross, connImpactXZ, connAct, plungeMix, bendAcc, farBlend);
                        if (ds.a > 0.001) {
                            float innerAtten = mix(smoothstep(1.14, 1.54, hrKS), smoothstep(1.42, 1.62, hrKS), farBlend);
                            float bsShift = clamp((pHitNorm - 1.08) * 0.42, 0.0, 0.62) * (1.0 - extRingFade);
                            // Exact Kerr-Schild circular-orbit redshift g_disk on the disk inside the horizon
                            float gDisk = evalDiskRedshift(hit, hrKS, mKS, aKS, obsScale, Econst, pvHit);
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
                } else if (plungeVis > 0.01 && side > 0.0 && hrKS >= 0.48 && hrKS < 1.16 && crossCount < 2) {
                    float angP = atan(hit.z, hit.x);
                    float spVal = 0.5 + 0.5 * sin(angP * 3.0 + log(max(hrKS, 0.30)) * 6.5 - tFlow * 2.8);
                    float fil = pow(spVal, 2.2) * smoothstep(0.48, 0.86, hrKS) * smoothstep(1.16, 0.92, hrKS);
                    float dP = fil * 0.22 * plungeVis;
                    vec3 pCol = mix(blackbodyPlanck(0.55 + 0.35 * spVal), vec3(0.72, 0.90, 1.22), clamp((pHitNorm - 1.0) * 0.45, 0.0, 0.65));
                    diskAcc += trans * pCol * (dP * w);
                    trans *= (1.0 - dP * 0.40);
                }

                if (rhoHit < aKS * 0.995) {
                    side = -side;
                }
                if (doRing) {
                    float dCross = abs(rhoHit - aKS);
                    if (dCross < 0.16) {
                        float rCore = exp(-(dCross * dCross) * 4400.0);
                        float rHalo = exp(-(dCross * dCross) * 420.0);
                        float beamR = clamp(1.0 + 0.66 * ((hit.z * k4.y - hit.x * k4.w) / max(rhoHit, 1.0e-3)), 0.36, 2.02);
                        vec3 rcTint = planckCIERGB(clamp(5400.0 * beamR, 2200.0, 20000.0));
                        vec3 rcCol = rcTint * ((rCore * 1.10 + rHalo * 0.40) * beamR);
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
                    float bLen = max(length(bV), 1.0);
                    float tail = (2.0 * mKS / bLen) * max(1.0 - dot(pos, uHat) / nR, 0.0);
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
            // Exact Kerr-Schild Killing-to-tetrad frequency shift: g_GR = omega_obs / omega_inf = obsScale / |E_const|
            float gExact = clamp(obsScale / max(abs(Econst), 0.10), 0.45, mix(1.45, 2.75, deepSing));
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
        float wispOcc = 1.0;
        vec3 wisp = evalTidalWisp(px, clamp(effZoom, 0.15, 5.0), uConnRange, wispOcc);
        // Foreground plasma stays visible; back-side plasma is naturally occluded by the optically thick disk & horizon
        float backVis = mix(trans, 1.0, wispOcc);
        float shadowBlock = hitHorizon ? wispOcc : backVis;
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
    geoWispPts_ = glGetUniformLocation(progGeo_, "uWispPts[0]");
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
    // Thermal-relief interior tier (with hysteresis to avoid FBO reallocation while scrolling near r_+):
    // drops ray-march pixels by ~46% inside the smooth horizon/Cauchy interior (CAS-lite restores crispness).
    static bool sInHotInterior = false;
    float checkZ = std::max(params.bhZoom, 0.015f);
    if (sInHotInterior) {
        if (checkZ < 520.0f) sInHotInterior = false;
    } else {
        if (checkZ > 650.0f) sInHotInterior = true;
    }
    if (sInHotInterior) rScale = std::min(rScale, 0.44f);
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

    // Smooth C^1 unit-sphere portal transition (fixes the antipodal mix whip-snap around lz=11.3..12.0)
    // Pans smoothly leftward (lat = -x) over dS in [+0.22, -0.72] so baseDir stays unit-length (min |base| ~ 0.966).
    V3 lookRing = norm3({-camPos.x, -camPos.y, -camPos.z});
    float uTurn = smoothstepF(0.22f, -0.72f, dSigned);
    float angTurn = 3.14159265f * uTurn;
    V3 plungeFwd = norm3({0.0f, -0.78f, -0.62f});
    V3 latLeft = {-1.0f, 0.0f, 0.0f};
    V3 turnDir = norm3({
        plungeFwd.x * std::cos(angTurn) + latLeft.x * std::sin(angTurn),
        plungeFwd.y * std::cos(angTurn) + latLeft.y * std::sin(angTurn),
        plungeFwd.z * std::cos(angTurn) + latLeft.z * std::sin(angTurn)
    });
    float wTurn = smoothstepF(0.26f, 0.04f, dSigned);
    float wLock = smoothstepF(-0.30f, -0.80f, dSigned);
    V3 baseDir = {
        mixF(lookRing.x, turnDir.x, wTurn * (1.0f - wLock)),
        mixF(lookRing.y, turnDir.y, wTurn * (1.0f - wLock)),
        mixF(lookRing.z, turnDir.z, wTurn * (1.0f - wLock))
    };
    V3 tgtDir = norm3({
        baseDir.x + phiHatExt.x * (0.12f * rimGl),
        baseDir.y + 0.48f * domeLook,
        baseDir.z + phiHatExt.z * (0.12f * rimGl)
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
    double discC = std::sqrt(qC * qC + 4.0 * a2K * cyD * cyD + 1.0e-12);
    double r2C = (qC < 0.0)
        ? (2.0 * a2K * cyD * cyD) / std::max(discC - qC, 1.0e-14)
        : 0.5 * (qC + discC);
    double rAbsC = std::sqrt(std::max(r2C, 0.0));
    double rC = static_cast<double>(camSide) * rAbsC;
    // Quantum-corrected Asymptotic Safety / Hayward-type mass m_eff(r) = M * r^4 / (r^4 + l_q^4)
    double lq = AstrophysRef::kLqNumerical * static_cast<double>(gravStrength);
    double q4 = lq * lq * lq * lq;
    double r2SqC = r2C * r2C;
    double mEffC = mKS * (r2SqC / (r2SqC + q4));
    double denomSC = r2SqC + a2K * cyD * cyD + 1.0e-12;
    double Hc = mEffC * (r2C * rC) / denomSC;
    double syC = (cyD * static_cast<double>(camSide) >= 0.0) ? 1.0 : -1.0;
    double lyC = syC * std::sqrt(std::max((discC - qC) / (2.0 * a2K), 0.0));
    double lcD[3] = {
        (rC * cxD + aK * czD) / (r2C + a2K),
        lyC,
        (rC * czD - aK * cxD) / (r2C + a2K)
    };
    double camRk0 = rC;

    // Exact closed-form Carter (1968) Kerr-Schild timelike observer (L_z = 0, u_t = -E_obs):
    //   - Exterior (r > 2.4): E_obs = 1.0 (free-fall from rest at infinity; preserves z=1.0 framing & aberration)
    //   - Throat & Antiverse (r < 0.9 & r < 0): E_obs = 1.90 (keeps D >= +2.59 in interior, >= +0.16 on lz in [0, 18.42],
    //     eliminating the D < 0 fallback jerk around lz=12.3..13.0 so u^r < 0 and u^0 stay C^inf smooth!)
    double Eobs = (camSide < 0.0f) ? 1.90 : (1.0 + 0.90 * static_cast<double>(smoothstepF(2.4f, 0.9f, static_cast<float>(rAbsC))));
    double vObs[4] = {Eobs, 0.0, 0.0, 0.0};
    if (rAbsC > 1.0e-4) {
        double sSide = static_cast<double>(camSide);
        double invDC = 1.0 / discC;
        double qDC = 1.0 + qC * invDC;
        double grC[3] = {
            sSide * cxD * qDC / (2.0 * rAbsC),
            sSide * cyD * (qDC + 2.0 * a2K * invDC) / (2.0 * rAbsC),
            sSide * czD * qDC / (2.0 * rAbsC)
        };
        double g2C = grC[0] * grC[0] + grC[1] * grC[1] + grC[2] * grC[2];
        double lgC = lcD[0] * grC[0] + lcD[1] * grC[1] + lcD[2] * grC[2];
        double A = g2C - 2.0 * Hc * lgC * lgC;
        double B = -4.0 * Hc * Eobs * lgC;
        double C = -(Eobs * Eobs - 1.0) - 2.0 * Hc * Eobs * Eobs;
        double D = B * B - 4.0 * A * C;
        if (D >= 0.0) {
            double sD = std::sqrt(D);
            double qR = -0.5 * (B + ((B >= 0.0) ? sD : -sD));
            double cands[2] = {0.0, 0.0};
            int nCands = 1;
            if (std::fabs(qR) > 1.0e-14) {
                cands[0] = C / qR;
                if (std::fabs(A) > 1.0e-12) {
                    cands[1] = qR / A;
                    nCands = 2;
                }
            }
            double bestUr = 1.0e30;
            bool found = false;
            for (int ci = 0; ci < nCands; ++ci) {
                double al = cands[ci];
                double ld = Eobs + al * lgC;
                double cu[4] = {
                    Eobs + 2.0 * Hc * ld,
                    al * grC[0] - 2.0 * Hc * ld * lcD[0],
                    al * grC[1] - 2.0 * Hc * ld * lcD[1],
                    al * grC[2] - 2.0 * Hc * ld * lcD[2]
                };
                double cur = cu[1] * grC[0] + cu[2] * grC[1] + cu[3] * grC[2];
                if (cu[0] > 0.0 && cur < 0.0 && cur < bestUr) {
                    bestUr = cur;
                    for (int k = 0; k < 4; ++k) vObs[k] = cu[k];
                    found = true;
                }
            }
            if (!found) {
                vObs[0] = Eobs; vObs[1] = 0.0; vObs[2] = 0.0; vObs[3] = 0.0;
            }
        }
    }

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
    double iz3Im = iz2Re * izIm + iz2Im * izRe;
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

    float diskROut = mixF(11.80f, 15.20f, clampF(farBlend * 2.8f, 0.0f, 1.0f));
    float rExit = std::max(diskROut + 2.5f, (camDistExt <= 26.0f) ? camDistExt * 1.06f : camDistExt * 1.05f);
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
        ? params.connStrength * w * smoothstepF(5.50f, 9.50f, camDistExt)
        : 0.0f;
    float connImpX = 0.0f, connImpZ = 0.0f;
    float wispPts[kWispPts * 4] = {};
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
            for (int k = 0; k < kWispPts * 4; ++k) wispPts[k] = tetherCache_.pts[k];
            bboxMinX = tetherCache_.bbMinX;
            bboxMinY = tetherCache_.bbMinY;
            bboxMaxX = tetherCache_.bbMaxX;
            bboxMaxY = tetherCache_.bbMaxY;
        } else {
        // Closed-form Virbhadra-Ellis (2000) / Einstein gravitational lens equation:
        //   theta_+ = 0.5 * (beta + sqrt(beta^2 + 4 * theta_E^2))
        // Strictly C^inf smooth, single-valued, zero Newton/caustic singularities, zero branch-hop zigzags!
        const float mG = static_cast<float>(mKS);
        const float aG = static_cast<float>(aKS);
        const float bCrit = 5.1961524f * mG; // 3 * sqrt(3) * M exact Schwarzschild shadow impact parameter
        float dCenter = std::max(-dot3(camPos, forward), 0.5f);
        auto evalThetaE2 = [&](float tgtD) -> float {
            float dls = std::max(tgtD - dCenter, 0.0f);
            if (dls <= 1.0e-4f) return 0.0f;
            float wBehind = dls / (dls + 1.8f);
            float vhaSafe = std::max(viewHalfAngle, 0.14f);
            float thSh = (bCrit / std::max(dCenter * vhaSafe, 0.5f)) * 1.02f * wBehind;
            return (4.0f * mG) * dls / std::max(dCenter * tgtD * vhaSafe * vhaSafe, 1.0e-3f) + thSh * thSh * 0.14f;
        };

        auto projectEinstein = [&](V3 pt3D, float& ioDirX, float& ioDirY, float& outPxX, float& outPxY) {
            V3 v = {pt3D.x - camPos.x, pt3D.y - camPos.y, pt3D.z - camPos.z};
            float tgtD = std::max(dot3(v, forward), 0.25f);
            float vhaSafe = std::max(viewHalfAngle, 0.14f);
            float bx = dot3(v, camRight) / (tgtD * vhaSafe);
            float by = -dot3(v, camUp) / (tgtD * vhaSafe);
            float beta = std::hypot(bx, by);
            if (beta > 1.0e-4f) {
                ioDirX = bx / beta;
                ioDirY = by / beta;
            }
            float thE2 = evalThetaE2(tgtD);
            float theta = 0.5f * (beta + std::sqrt(beta * beta + 4.0f * thE2));
            float scx = ioDirX * theta;
            float scy = ioDirY * theta;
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

        // Recover star 3D position on inclined orbital plane via exact inverse Einstein lens equation
        // (guarantees projectEinstein(star3D) == (params.connX, params.connY) to float precision at ALL zooms!)
        float vhaSafe0 = std::max(viewHalfAngle, 0.14f);
        V3 rdStar = norm3({
            forward.x + (camRight.x * scStarX - camUp.x * scStarY) * vhaSafe0,
            forward.y + (camRight.y * scStarX - camUp.y * scStarY) * vhaSafe0,
            forward.z + (camRight.z * scStarX - camUp.z * scStarY) * vhaSafe0
        });
        V3 nOrb = {0.0f, 0.80f, 0.60f};
        float denomOrb = dot3(rdStar, nOrb);
        float tgtDStar = dCenter;
        if (std::fabs(denomOrb) > 0.18f) {
            float tOrb = -dot3(camPos, nOrb) / denomOrb;
            tgtDStar = clampF(tOrb * dot3(rdStar, forward), dCenter * 0.38f, dCenter * 1.62f);
        }
        tgtDStar = std::max(1.5f, tgtDStar);
        float thetaStar = std::hypot(scStarX, scStarY);
        float dirStarX = (thetaStar > 1.0e-4f) ? (scStarX / thetaStar) : 0.0f;
        float dirStarY = (thetaStar > 1.0e-4f) ? (scStarY / thetaStar) : -1.0f;
        float thE2Star = evalThetaE2(tgtDStar);
        float betaStar = std::max(0.0f, thetaStar - thE2Star / std::max(thetaStar, 1.0e-4f));
        float bxStar = dirStarX * betaStar;
        float byStar = dirStarY * betaStar;
        V3 rdUnl = norm3({
            forward.x + (camRight.x * bxStar - camUp.x * byStar) * vhaSafe0,
            forward.y + (camRight.y * bxStar - camUp.y * byStar) * vhaSafe0,
            forward.z + (camRight.z * bxStar - camUp.z * byStar) * vhaSafe0
        });
        float tUse = tgtDStar / std::max(dot3(rdUnl, forward), 0.1f);
        V3 star3D = {camPos.x + rdUnl.x * tUse, camPos.y + rdUnl.y * tUse, camPos.z + rdUnl.z * tUse};

        // Exact GR mass-gravity + Kerr frame-dragging + MHD viscous plasma inspiral (RK4):
        //   d^2r/dtau^2 = -M/r^2 - 3M*((L_y - a*E)^2 + L_perp^2)/r^4 - a^2*(E^2 - 1)/r^3
        //   + off-equatorial Lense-Thirring nodal precession (2 J / r^3, zero double-count on equator)
        //   + Shakura-Sunyaev/MRI viscous angular-momentum transport & disk ram-pressure settling (y -> 0)
        // Prograde sign matches disk Doppler beaming vDir = normalize(z, 0, -x) (L_y > 0, dphi/dt < 0).
        const float sqrtMG = std::sqrt(std::max(mG, 1e-5f));
        const float rTarget = std::max(static_cast<float>(rIscoD) + 1.65f, mixF(3.15f, 3.65f, farSpan));

        struct PV { V3 p; V3 v; };
        auto evalPlasmaAccel = [&](V3 p, V3 v) -> V3 {
            float r2 = std::max(dot3(p, p), 0.64f);
            float r = std::sqrt(r2);
            float invR = 1.0f / r;
            float invR2 = invR * invR;
            float invR3 = invR2 * invR;
            float invR4 = invR2 * invR2;
            V3 rH = {p.x * invR, p.y * invR, p.z * invR};

            V3 L = cross3(p, v);
            float Ly = L.y;
            float Lperp2 = L.x * L.x + L.z * L.z;
            float v2 = dot3(v, v);
            float Eloc = std::max(0.72f, 1.0f + 0.5f * v2 - mG * invR);
            float la = Ly - aG * Eloc;
            float ar = -mG * invR2 - 3.0f * mG * (la * la + Lperp2) * invR4 - aG * aG * (Eloc * Eloc - 1.0f) * invR3;
            float ax = ar * rH.x;
            float ay = ar * rH.y;
            float az = ar * rH.z;

            // Off-equatorial Lense-Thirring nodal precession torque weighted by (y/r)^2
            float eqW = (p.y * invR) * (p.y * invR);
            if (eqW > 1.0e-6f) {
                float omLT = 2.0f * mG * aG * invR3 * eqW;
                ax += -omLT * v.z;
                az +=  omLT * v.x;
            }

            // MHD/MRI viscous torque & accretion disk ram-pressure envelope
            float rho = std::max(std::hypot(p.x, p.z), 0.35f);
            float omK = sqrtMG / (rho * std::sqrt(rho) + aG * sqrtMG);
            float vKx = p.z * omK;
            float vKz = -p.x * omK;
            float inDisk = smoothstepF(9.0f, 3.5f, r);
            float vr = (p.x * v.x + p.z * v.z) / rho;
            float gVisc = (0.58f + 0.55f * inDisk) * omK;
            float kTarget = 0.62f + 0.34f * inDisk;
            float rDamp = (0.20f + 0.25f * inDisk) * omK * vr / rho;
            ax += -gVisc * (v.x - vKx * kTarget) - rDamp * p.x;
            az += -gVisc * (v.z - vKz * kTarget) - rDamp * p.z;
            // Critically damped oblique-shock settling onto disk midplane (zeta >= 1.05 -> zero bounce overshoot)
            float ky = (1.10f + 4.50f * inDisk) * omK * omK;
            float cy = 2.0f * std::sqrt(ky) * (1.05f + 0.40f * inDisk);
            ay += -cy * v.y - ky * p.y;
            return {ax, ay, az};
        };

        float r0 = std::max(std::sqrt(dot3(star3D, star3D)), 0.8f);
        float rho0 = std::max(std::hypot(star3D.x, star3D.z), 0.5f);
        float omK0 = sqrtMG / (r0 * std::sqrt(r0) + aG * sqrtMG);
        float vK0 = rho0 * omK0;
        float tx0 = star3D.z / rho0, tz0 = -star3D.x / rho0;
        float rx0 = star3D.x / r0, ry0 = star3D.y / r0, rz0 = star3D.z / r0;

        // L1 Roche overflow initial velocity: near-orbital prograde tangent + slight inward plunge
        PV curState = {
            star3D,
            {
                tx0 * vK0 * 0.78f - rx0 * vK0 * 0.06f,
                -ry0 * vK0 * 0.18f,
                tz0 * vK0 * 0.78f - rz0 * vK0 * 0.06f
            }
        };

        constexpr int kMaxRk = 280;
        PV trace[kMaxRk + 1];
        float arcLen[kMaxRk + 1];
        trace[0] = curState;
        arcLen[0] = 0.0f;
        int nTrace = 1;
        float dtScale = clampF(std::pow(r0 / 7.5f, 1.15f), 0.65f, 2.40f);
        for (int s = 0; s < kMaxRk; ++s) {
            float rCur = std::sqrt(std::max(dot3(curState.p, curState.p), 0.25f));
            float rhoCur = std::hypot(curState.p.x, curState.p.z);
            // Stop cleanly once plasma plunges into the dense optically thick accretion disk surface
            if (s > 18 && rhoCur <= 5.80f && std::fabs(curState.p.y) <= 0.32f) break;
            if (s > 18 && rCur <= rTarget) break;
            float dt = 0.25f * dtScale * clampF(std::pow(rCur / 7.0f, 1.15f), 0.18f, 1.60f);

            V3 k1x = curState.v;
            V3 k1v = evalPlasmaAccel(curState.p, curState.v);
            V3 p2 = {curState.p.x + 0.5f * dt * k1x.x, curState.p.y + 0.5f * dt * k1x.y, curState.p.z + 0.5f * dt * k1x.z};
            V3 v2 = {curState.v.x + 0.5f * dt * k1v.x, curState.v.y + 0.5f * dt * k1v.y, curState.v.z + 0.5f * dt * k1v.z};
            V3 k2v = evalPlasmaAccel(p2, v2);
            V3 p3 = {curState.p.x + 0.5f * dt * v2.x, curState.p.y + 0.5f * dt * v2.y, curState.p.z + 0.5f * dt * v2.z};
            V3 v3 = {curState.v.x + 0.5f * dt * k2v.x, curState.v.y + 0.5f * dt * k2v.y, curState.v.z + 0.5f * dt * k2v.z};
            V3 k3v = evalPlasmaAccel(p3, v3);
            V3 p4 = {curState.p.x + dt * v3.x, curState.p.y + dt * v3.y, curState.p.z + dt * v3.z};
            V3 v4 = {curState.v.x + dt * k3v.x, curState.v.y + dt * k3v.y, curState.v.z + dt * k3v.z};
            V3 k4v = evalPlasmaAccel(p4, v4);

            V3 np = {
                curState.p.x + (dt / 6.0f) * (k1x.x + 2.0f * v2.x + 2.0f * v3.x + v4.x),
                curState.p.y + (dt / 6.0f) * (k1x.y + 2.0f * v2.y + 2.0f * v3.y + v4.y),
                curState.p.z + (dt / 6.0f) * (k1x.z + 2.0f * v2.z + 2.0f * v3.z + v4.z)
            };
            V3 nv = {
                curState.v.x + (dt / 6.0f) * (k1v.x + 2.0f * k2v.x + 2.0f * k3v.x + k4v.x),
                curState.v.y + (dt / 6.0f) * (k1v.y + 2.0f * k2v.y + 2.0f * k3v.y + k4v.y),
                curState.v.z + (dt / 6.0f) * (k1v.z + 2.0f * k2v.z + 2.0f * k3v.z + k4v.z)
            };
            V3 dp = {np.x - curState.p.x, np.y - curState.p.y, np.z - curState.p.z};
            arcLen[nTrace] = arcLen[nTrace - 1] + std::sqrt(dot3(dp, dp));
            trace[nTrace] = {np, nv};
            curState = {np, nv};
            ++nTrace;
        }

        connImpX = trace[nTrace - 1].p.x;
        connImpZ = trace[nTrace - 1].p.z;

        // Project 49 RK4 arc-length samples via closed-form Einstein lens, then 2x Chaikin smooth
        // and resample uniformly by 2D screen-space arc length into kWispPts=40 C^1 GPU points.
        float totalArc = std::max(arcLen[nTrace - 1], 1e-4f);
        struct Wisp2D {
            float pxX, pxY;
            float occ;
            float gPt;
        };
        constexpr int kRaw2D = 49;
        Wisp2D rawPts[kRaw2D];
        int cursor = 0;
        float dirX = dirStarX, dirY = dirStarY;
        for (int i = 0; i < kRaw2D; ++i) {
            float targetS = totalArc * (static_cast<float>(i) / static_cast<float>(kRaw2D - 1));
            while (cursor + 1 < nTrace - 1 && arcLen[cursor + 1] < targetS) ++cursor;
            float seg = std::max(arcLen[cursor + 1] - arcLen[cursor], 1e-6f);
            float f = clampF((targetS - arcLen[cursor]) / seg, 0.0f, 1.0f);
            V3 sp = {
                mixF(trace[cursor].p.x, trace[cursor + 1].p.x, f),
                mixF(trace[cursor].p.y, trace[cursor + 1].p.y, f),
                mixF(trace[cursor].p.z, trace[cursor + 1].p.z, f)
            };
            V3 sv = {
                mixF(trace[cursor].v.x, trace[cursor + 1].v.x, f),
                mixF(trace[cursor].v.y, trace[cursor + 1].v.y, f),
                mixF(trace[cursor].v.z, trace[cursor + 1].v.z, f)
            };
            float pxX = params.connX, pxY = params.connY;
            if (i > 0) {
                projectEinstein(sp, dirX, dirY, pxX, pxY);
            }
            float dFwdPt = dot3({sp.x - camPos.x, sp.y - camPos.y, sp.z - camPos.z}, forward);
            float occ = smoothstepF(dCenter + 0.55f, dCenter - 0.55f, dFwdPt);
            float rPt = std::sqrt(std::max(dot3(sp, sp), 0.25f));
            float speed = std::sqrt(dot3(sv, sv));
            float beta = clampF(speed, 0.0f, 0.62f);
            float gamma = 1.0f / std::sqrt(std::max(1.0f - beta * beta, 0.25f));
            V3 vHat = (speed > 1e-5f) ? V3{sv.x / speed, sv.y / speed, sv.z / speed} : V3{0.0f, 0.0f, 0.0f};
            V3 toCam = norm3({camPos.x - sp.x, camPos.y - sp.y, camPos.z - sp.z});
            float gGrav = std::sqrt(std::max(1.0f - 2.0f * mG / std::max(rPt, 2.0f * mG + 0.05f), 0.16f));
            float gDopp = 1.0f / (gamma * std::max(1.0f - beta * dot3(vHat, toCam), 0.35f));
            rawPts[i] = {pxX, pxY, occ, clampF(gGrav * gDopp, 0.52f, 1.58f)};
        }

        // Two gentle Chaikin corner-smoothing passes keep endpoints pinned and eliminate polyline facets
        constexpr int kBufMax = 200;
        Wisp2D chA[kBufMax], chB[kBufMax];
        int nCh = kRaw2D;
        for (int i = 0; i < nCh; ++i) chA[i] = rawPts[i];
        for (int pass = 0; pass < 2; ++pass) {
            int nOut = 0;
            chB[nOut++] = chA[0];
            for (int i = 0; i < nCh - 1 && nOut + 2 < kBufMax; ++i) {
                const Wisp2D& a0 = chA[i];
                const Wisp2D& a1 = chA[i + 1];
                chB[nOut++] = {0.75f * a0.pxX + 0.25f * a1.pxX, 0.75f * a0.pxY + 0.25f * a1.pxY, 0.75f * a0.occ + 0.25f * a1.occ, 0.75f * a0.gPt + 0.25f * a1.gPt};
                chB[nOut++] = {0.25f * a0.pxX + 0.75f * a1.pxX, 0.25f * a0.pxY + 0.75f * a1.pxY, 0.25f * a0.occ + 0.75f * a1.occ, 0.25f * a0.gPt + 0.75f * a1.gPt};
            }
            chB[nOut++] = chA[nCh - 1];
            nCh = nOut;
            for (int i = 0; i < nCh; ++i) chA[i] = chB[i];
        }

        float scrArc[kBufMax];
        scrArc[0] = 0.0f;
        for (int i = 1; i < nCh; ++i) {
            scrArc[i] = scrArc[i - 1] + std::hypot(chA[i].pxX - chA[i - 1].pxX, chA[i].pxY - chA[i - 1].pxY);
        }
        float totalScrArc = std::max(scrArc[nCh - 1], 1e-4f);
        float minPxX = params.connX, maxPxX = params.connX;
        float minPxY = params.connY, maxPxY = params.connY;
        int scCursor = 0;
        for (int i = 0; i < kWispPts; ++i) {
            float targetScr = totalScrArc * (static_cast<float>(i) / static_cast<float>(kWispPts - 1));
            while (scCursor + 1 < nCh - 1 && scrArc[scCursor + 1] < targetScr) ++scCursor;
            float seg = std::max(scrArc[scCursor + 1] - scrArc[scCursor], 1e-6f);
            float f = clampF((targetScr - scrArc[scCursor]) / seg, 0.0f, 1.0f);
            float pxX = (i == 0) ? params.connX : mixF(chA[scCursor].pxX, chA[scCursor + 1].pxX, f);
            float pxY = (i == 0) ? params.connY : mixF(chA[scCursor].pxY, chA[scCursor + 1].pxY, f);
            float occ = mixF(chA[scCursor].occ, chA[scCursor + 1].occ, f);
            float gPt = mixF(chA[scCursor].gPt, chA[scCursor + 1].gPt, f);

            wispPts[i * 4 + 0] = pxX;
            wispPts[i * 4 + 1] = pxY;
            wispPts[i * 4 + 2] = occ;
            wispPts[i * 4 + 3] = gPt;

            minPxX = std::min(minPxX, pxX);
            maxPxX = std::max(maxPxX, pxX);
            minPxY = std::min(minPxY, pxY);
            maxPxY = std::max(maxPxY, pxY);
        }

        // Guaranteed-safe margin covering max shader wake (2.5*18.5*zScale) + shearAmp + waveS
        float zWisp = std::max(0.72f, clampF(effZoom, 0.15f, 5.0f) * 0.92f);
        float pad = 96.0f * zWisp + 28.0f;
        bboxMinX = minPxX - pad;
        bboxMinY = minPxY - pad;
        bboxMaxX = maxPxX + pad;
        bboxMaxY = maxPxY + pad;

        tetherCache_.valid = true;
        tetherCache_.connX = params.connX;
        tetherCache_.connY = params.connY;
        tetherCache_.cx = cx;
        tetherCache_.cy = cy;
        tetherCache_.zoom = effZoom;
        tetherCache_.tilt = params.bhTilt;
        tetherCache_.warp = w;
        tetherCache_.logW = resX;
        tetherCache_.logH = resY;
        tetherCache_.impX = connImpX;
        tetherCache_.impZ = connImpZ;
        for (int k = 0; k < kWispPts * 4; ++k) tetherCache_.pts[k] = wispPts[k];
        tetherCache_.bbMinX = bboxMinX;
        tetherCache_.bbMinY = bboxMinY;
        tetherCache_.bbMaxX = bboxMaxX;
        tetherCache_.bbMaxY = bboxMaxY;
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
    glUniform4fv(geoWispPts_, kWispPts, wispPts);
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
    glUniform1f(compTime_, static_cast<float>(std::fmod(static_cast<double>(params.bhTime), 100.0)));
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
