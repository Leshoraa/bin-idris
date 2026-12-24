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
    vec3 cSoot    = vec3(0.14, 0.09, 0.08);
    vec3 cCopper  = vec3(0.65, 0.40, 0.27);
    vec3 cAmber   = vec3(0.96, 0.72, 0.42);
    vec3 cGold    = vec3(1.00, 0.86, 0.59);
    vec3 cPlanckW = vec3(1.00, 0.94, 0.84);
    vec3 c = mix(cSoot, cCopper, smoothstep(0.02, 0.22, x));
    c = mix(c, cAmber, smoothstep(0.20, 0.50, x));
    c = mix(c, cGold, smoothstep(0.48, 0.80, x));
    return mix(c, cPlanckW, smoothstep(0.78, 1.00, x));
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
    float warmProx = exp(-pow(max(scLen - 0.24, 0.0) / 0.36, 1.8));
    vec3 ringScatter = vec3(0.068, 0.048, 0.032) * warmProx * exp(-pow(scLen / 0.82, 2.0));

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

    return vec4((ringScatter * 0.60 + webCirrus) * innerFade, dustExt);
}

// 360-degree Spherical Milky Way Belt, Barnard Dark Rifts & Cosmic Web (seam-free for gravitational wraps & horizon closure)
vec4 sampleCosmicVoid3D(vec3 skyDir, out float galWeight) {
    // Tilt Milky Way plane consistently with exterior cosmic view (oblique bright core ribbon)
    vec3 gDir = vec3(
        skyDir.x * 0.84 - skyDir.y * 0.54,
        skyDir.x * 0.54 + skyDir.y * 0.84,
        skyDir.z
    );
    float galPlane = exp(-pow((gDir.y - 0.03) / 0.25, 2.0));
    // Core bulge amplitude facing outward/left quadrant so closed sky oval shows luminous galactic dust band
    float galCore = 0.58 + 0.42 * smoothstep(-0.7, 0.85, gDir.x * 0.65 - gDir.z * 0.76);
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

    // Barnard dark dust rifts bisecting the Milky Way equatorial lane
    float laneMask = exp(-pow((gDir.y - 0.03) / 0.11, 2.0));
    float dustRift = smoothstep(0.32, 0.78, fg.x * 0.52 + nBranch * 0.34 + nFine * 0.14) * (0.28 + 0.72 * laneMask);
    float dustExt = clamp(dustRift * galPlane * 1.15, 0.0, 0.90);

    vec3 dustWarm = vec3(0.34, 0.22, 0.13);
    vec3 dustCool = vec3(0.08, 0.11, 0.18);
    vec3 starCloud = vec3(0.46, 0.38, 0.28) * pow(clamp(galPlane * (1.0 - dustRift * 0.85) * (0.45 + 0.55 * nBranch), 0.0, 1.0), 1.35);
    vec3 bandCol = mix(dustCool, dustWarm, smoothstep(0.25, 0.85, galWeight))
                 * (0.22 + 1.15 * dendrite) * galPlane * (1.0 - 0.78 * dustRift) * (0.65 + 0.65 * galCore);
    vec3 ambCosmic = vec3(0.012, 0.015, 0.024) * (0.4 + 0.6 * ridge2);
    return vec4(bandCol * 0.95 + starCloud * 0.75 + ambCosmic, dustExt);
}

// Cube-projected 3D Pinpoint Salpeter Starfield (tracks 360-degree Einstein wraps & compressed horizon sky window cleanly)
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

    // Pad slightly away from cube seams so star kernels never clip across faces
    vec2 edgeMargin = 1.0 - smoothstep(freq * 0.94, freq * 0.995, abs(id + 0.5));
    float seamSafe = min(edgeMargin.x, edgeMargin.y);
    if (seamSafe <= 0.01) return vec3(0.0);

    float h = hash12(id + vec2(faceId * 37.3 + seed * 11.1, seed * 29.7 + faceId * 13.7));
    if (h < thresh) return vec3(0.0);

    float jx = 0.20 + 0.60 * hash12(id * 1.37 + vec2(faceId, seed));
    float jy = 0.20 + 0.60 * hash12(id * 2.41 + vec2(seed, faceId));
    vec2 dVec = f - vec2(jx, jy);

    float pxCell = clamp(length(skyDeriv) * freq, 0.025, 0.24);
    float mag = clamp((h - thresh) / max(1.0 - thresh, 1e-4), 0.0, 1.0);
    float lum = pow(mag, 2.2) * (0.28 + 3.4 * step(0.85, mag));

    float coreSig = pxCell * (0.48 + 0.35 * mag);
    float d2 = dot(dVec, dVec);
    float core = exp(-d2 / max(coreSig * coreSig, 1e-4)) * lum * 1.95;
    float halo = exp(-d2 / max((coreSig * 3.0) * (coreSig * 3.0), 1e-3)) * lum * 0.26;

    float tempSeed = hash12(id * 3.19 + vec2(faceId, seed));
    float scint = 0.88 + 0.12 * sin(uTime * (0.9 + fract(tempSeed * 11.3) * 1.6) + h * 73.1);
    vec3 col = starBlackbody(tempSeed) * ((core + halo) * scint) * seamSafe;
    float absorb = clamp(dustExt * 0.72, 0.0, 0.82);
    return col * mix(vec3(1.0), vec3(1.0, 0.76, 0.56), absorb) * (1.0 - absorb);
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

float macroCloudSeed(vec2 p) {
    return (vnoise(p * vec2(0.18, 0.18) + vec2(9.1, 2.7)) - 0.5) * 3.0;
}

// Pulverized Stellar-Debris Accretion Disk:
// Differential Keplerian shear + curl eddies + Novikov-Thorne temperature + dark silicate dust lanes + relativistic beaming
vec4 sampleDisk(vec3 hit, vec3 rayDir, int crossIdx, vec3 tintMul, vec2 connImpactXZ, float connActive, float plungeMix, float bendSoFar) {
    const float rISCO = 1.54;
    float rPlunge = mix(1.18, 1.44, plungeMix);
    const float rOut = 21.80;
    float r = length(hit.xz);
    if (r < rPlunge || r > rOut) return vec4(0.0);

    float ang = atan(hit.z, hit.x);
    float logR = log(max(r, 0.5));

    // Real Keplerian differential angular velocity Omega(r) = 1 / (r^1.35 + a*) clearly animating in live view
    float omegaKep = 1.0 / (pow(max(r, 0.8), 1.35) + 0.86);
    float baseRot = mod(uTime * 0.22, 6.2831853);
    float phiBase = ang - baseRot;
    // Differential Keplerian orbital flow wrapped cleanly inside trig functions
    float phiKep = ang - uTime * (0.14 + 0.44 * omegaKep);

    vec2 pDisk = vec2(cos(phiKep), sin(phiKep)) * r;
    float swirlAngle = phiBase + logR * 2.55;
    vec2 pShear = vec2(cos(swirlAngle), sin(swirlAngle)) * r;

    float tLoop = mod(uTime * 0.28, 6.2831853);
    vec2 drift = vec2(cos(tLoop), sin(tLoop)) * 0.38;

    vec3 curlField = fbmGrad2(pDisk * 0.42 + vec2(3.1, 1.4) + drift);
    vec2 curlVel = vec2(-curlField.z, curlField.y);
    vec2 wOff = curlVel * 0.18 + vec2(curlField.x - 0.5) * 0.30;

    vec3 macroGrad = fbmGrad2(pShear * 0.72 + wOff * 0.42);
    float macroCloud = macroGrad.x;

    // Azimuthally sheared orbital frame for fine MRI plasma fibers with 360-degree continuity
    vec2 pFib = vec2(cos(phiKep + logR * 1.35), sin(phiKep + logR * 1.35)) * (1.8 + 0.55 * logR)
              + vec2(logR * 11.5, -logR * 7.8) + wOff * 0.48;
    float fibMed = ridged2(pFib * 1.25 + vec2(macroCloud * 0.35, -macroCloud * 0.25));
    float fibFine = ridged2(pFib * 2.85 - wOff * 0.42 + vec2(fibMed * 0.40, -fibMed * 0.30));

    float grazing = smoothstep(0.035, 0.17, abs(rayDir.y));
    float farDampExt = (crossIdx == 0)
        ? smoothstep(-16.0, 2.5, hit.z) * grazing
        : exp(-max(r - 2.5, 0.0) * 0.38) * smoothstep(0.11, 0.36, abs(rayDir.y));
    float farDampPlunge = (crossIdx == 0)
        ? grazing
        : exp(-max(r - 5.5, 0.0) * 0.20) * smoothstep(0.06, 0.22, abs(rayDir.y));
    float farDamp = mix(farDampExt, farDampPlunge, plungeMix);
    // Keep foreground disk textures sharp across all close approach angles; only smooth compressed outer Einstein loops
    float bendAlias = smoothstep(5.0, 3.6, bendSoFar);
    float ringSmooth = ((crossIdx <= 1) ? farDamp : farDamp * exp(-float(crossIdx - 1) * 1.65)) * bendAlias;

    float strandGrain = mix(fibMed, fibMed * 0.58 + fibFine * 0.42, ringSmooth);
    float shearWisps = ridged2(pShear * 1.65 + wOff * 0.55 + vec2(macroCloud * 0.65, -macroCloud * 0.50));
    float microWisps = mix(shearWisps, strandGrain, mix(0.45, 0.80, smoothstep(8.5, 1.8, r)));

    float archSilkMix = (crossIdx == 0) ? 1.0 : exp(-max(r - 2.30, 0.0) * 0.58) * ((crossIdx >= 2) ? 0.15 : 1.0);
    float silkPhase = logR * 23.0 + curlField.x * 2.2 - curlVel.x * 0.55 - mod(uTime * 0.35, 6.2831853);
    float silkBase = pow(0.5 + 0.5 * sin(silkPhase + sin(phiBase * 2.0 + curlField.x * 1.1)), 2.2);
    float silkHi = pow(0.5 + 0.5 * sin(logR * 40.0 + curlVel.y * 1.4 + curlField.x * 2.4 - mod(uTime * 0.55, 6.2831853)), 2.5);
    float silkRibbons = mix(0.48, silkBase, (0.16 + 0.84 * ringSmooth) * archSilkMix) * 0.62
                      + mix(0.38, silkHi, ringSmooth * archSilkMix) * 0.38;

    // Dense optically-thick inner plasma floor prevents circular holes while keeping hairline dust lanes
    float cloudFloor = mix(0.08, 0.66, smoothstep(8.5, 2.0, r)) * (1.0 - smoothstep(11.5, rOut, r));
    float cloudMask = mix(cloudFloor, 1.0, smoothstep(0.08, 0.78, macroCloud));
    float wispDetail = mix(0.48, smoothstep(0.06, 0.92, microWisps), (0.24 + 0.76 * ringSmooth) * ((crossIdx >= 2) ? 0.25 : 1.0));

    float dustKnots = pow(clamp(microWisps * (0.48 + 0.52 * macroCloud), 0.0, 1.0), 2.2) * ringSmooth;
    float finePowder = pow(clamp(abs(curlVel.x * 0.45 + curlVel.y * 0.45) * microWisps, 0.0, 1.0), 1.5) * ringSmooth;

    float wispBlend = mix(0.48, 0.84, smoothstep(1.6, 5.0, r));
    float rawSmoky = mix(cloudMask, cloudMask * (0.50 + 0.44 * wispDetail + 0.54 * silkRibbons + 0.28 * dustKnots + 0.18 * finePowder), wispBlend);

    if (crossIdx == 0 && r > 3.0) {
        float th = mod(phiBase, 6.2831853);
        float sA = ridged2(vec2(th * 4.2, logR * 18.5 + wOff.x * 0.42));
        float sB = ridged2(vec2((th - 6.2831853) * 4.2, logR * 18.5 + wOff.x * 0.42));
        float streak = mix(0.55, mix(sA, sB, th / 6.2831853), farDamp);
        rawSmoky *= mix(1.0, 0.78 + 0.46 * smoothstep(0.18, 0.88, streak), smoothstep(3.0, 6.5, r));
    }

    float plungeMask = smoothstep(rPlunge, rISCO + 0.16, r);
    float innerEdge = mix(plungeMask * mix(0.24, 0.0, plungeMix), 1.0, smoothstep(rISCO - 0.10, rISCO + 0.26, r));
    float rEdge = rOut * (0.76 + 0.22 * macroCloud);
    float outerFade = pow(max(1.0 - smoothstep(rOut * 0.28, rEdge, r), 0.0), 1.65);

    float detailDamp = ((crossIdx == 0) ? mix(1.0, smoothstep(0.04, 0.20, abs(rayDir.y)), plungeMix) : exp(-float(crossIdx) * 1.65)) * bendAlias;
    float deepDive = smoothstep(1.8, 6.0, uZoom) * detailDamp;
    float deepDetail = 0.5;
    if (crossIdx == 0 && deepDive > 0.02) {
        float l2z = clamp(log2(uZoom / 1.8), 0.0, 42.0);
        float wA = 0.5 - 0.5 * cos(l2z * 3.14159265);
        float octA = mod(floor(l2z * 0.5) * 2.0, 8.0);
        float octB = mod(floor((l2z - 1.0) * 0.5) * 2.0 + 1.0, 8.0);
        float sA = pow(2.0, octA);
        float sB = pow(2.0, octB);
        float dA = ridged2(pFib * (0.95 * sA) + wOff * 0.35);
        float dB = ridged2(pFib * (0.95 * sB) + wOff * 0.35);
        deepDetail = smoothstep(0.08, 0.90, mix(dB, dA, wA));
        rawSmoky = mix(rawSmoky, rawSmoky * (0.58 + 0.88 * deepDetail), 0.72 * deepDive);
        silkRibbons = mix(silkRibbons, deepDetail, 0.60 * deepDive);
        wispDetail = mix(wispDetail, deepDetail, 0.64 * deepDive);
    }

    float veilPow = mix(1.42, 1.14, smoothstep(7.5, 2.0, r));
    float dustVeil = mix(0.08, 1.94, pow(max(rawSmoky, 0.0), veilPow));

    float ntStress = max(1.0 - sqrt(1.22 / max(r, 1.22)), 0.0) / pow(max(r / rISCO, 1.0), 0.72);
    float radialCore = exp(-(r - rISCO) * 0.155);
    float radialTail = exp(-(r - rISCO) * 0.115) * 0.46;
    float radialFall = mix(radialCore, max(radialCore, radialTail), smoothstep(7.2, 12.0, r));
    float outerFeather = mix(1.0, 0.22 + 0.94 * cloudMask, smoothstep(rISCO + 2.2, rOut * 0.56, r));

    float iscoBoost = (ntStress * 0.92 + exp(-pow((r - (rISCO + 0.28)) / 0.68, 2.0)) * 0.18);
    float iscoMod = mix(0.55 + 0.45 * cloudMask, 0.46 + 0.84 * deepDetail, deepDive);
    float density = innerEdge * outerFade * outerFeather * (radialFall * dustVeil * 1.32 + iscoBoost * iscoMod);

    // Thin dark dust filaments along troughs rather than blobby holes
    float darkLane = pow(1.0 - wispDetail, 2.0) * (1.0 - cloudMask * 0.65) * smoothstep(2.0, 9.5, r);
    darkLane = mix(darkLane, (1.0 - smoothstep(0.14, 0.64, deepDetail)) * 0.46, deepDive);

    // 3D Circularization Shock & Relativistic Self-Intersection Wake from collapsing star
    float impactHeat = 0.0;
    if (connActive > 0.01) {
        float impR = length(connImpactXZ);
        float impAng = atan(connImpactXZ.y, connImpactXZ.x);
        float impDist = length(hit.xz - connImpactXZ);
        float impactFlare = exp(-(impDist * impDist) / 2.2) * (0.45 + 0.55 * wispDetail);

        float dAng = mod(ang - impAng + 6.2831853, 6.2831853);
        float wakeEnv = exp(-pow(dAng / 1.48, 1.8)) * smoothstep(2.45, 0.08, dAng);
        float rSpiral = mix(impR, rISCO + 0.62, smoothstep(0.0, 2.15, dAng));
        float wSpiral = mix(0.92, 2.15, smoothstep(0.0, 1.85, dAng));
        float dr = (r - rSpiral) / wSpiral;
        float spiralWake = exp(-dr * dr) * wakeEnv * (0.35 + 0.65 * silkRibbons) * (0.45 + 0.55 * wispDetail);

        float accreteBoost = (impactFlare * 1.24 + spiralWake * 0.92) * connActive;
        density += accreteBoost * innerEdge;
        impactHeat = clamp((impactFlare * 0.74 + spiralWake * 0.46) * connActive, 0.0, 0.84);
    }

    // Specular silk & pulverized dust glint
    float silkSpec = (pow(clamp(silkRibbons * wispDetail, 0.0, 1.0), 2.3) + dustKnots * 0.42) * radialCore * outerFade;

    // Exact Relativistic g-factor = sqrt(1 - r_s/r) / [gamma * (1 - beta.n)]
    // Unifies gravitational redshift near the horizon + kinetic Doppler beaming on approaching limb
    vec3 vDir = normalize(vec3(hit.z, 0.0, -hit.x));
    float gravShift = sqrt(max(1.0 - 1.05 / max(r, 1.06), 0.04));
    float beta = clamp(sqrt(0.46 / max(r, 1.05)), 0.0, 0.52);
    float gammaInv = sqrt(max(1.0 - beta * beta, 0.25));
    float mu = dot(vDir, -rayDir);
    float g = clamp((gravShift * gammaInv) / max(1.0 - mu * beta * 0.68, 0.36), 0.42, 1.65);
    float doppler = clamp(pow(g, 1.32), 0.62, 1.56);

    float temp = clamp(
        (smoothstep(rOut * 0.44, rISCO + 0.14, r) * 0.56 + ntStress * 0.16) * (0.68 + 0.32 * gravShift)
        + (doppler - 0.92) * 0.28 + wispDetail * 0.18 + impactHeat + silkSpec * 0.30 - darkLane * 0.24,
        0.0, 1.0
    );

    float archOuter = (crossIdx == 0) ? 1.0 : exp(-max(r - 3.35, 0.0) * mix(0.085, 0.038, plungeMix));
    float lensBoost = (crossIdx == 0) ? 1.12 : ((crossIdx == 1) ? 0.90 : 0.74);

    vec3 c = blackbodyPlanck(temp);

    // Subtle thin silicate-dust scatter tint along coolest outer wispy wings (natural champagne-bronze/pearl)
    float wingScatter = smoothstep(7.2, 18.5, r) * (1.0 - smoothstep(0.40, 0.76, temp));
    vec3 prismCol = spectralSilk(curlField.x * 0.62 + logR * 0.28 + silkRibbons * 0.18);
    c = mix(c, c * 0.78 + prismCol * 0.22, wingScatter * (0.10 + 0.16 * silkRibbons));
    c *= mix(vec3(1.0), vec3(0.45, 0.34, 0.28), darkLane * 0.45);
    c *= tintMul;

    float alphaFront = clamp(1.0 - exp(-(density + darkLane * 0.28) * 1.68), 0.0, mix(0.93, 0.90, plungeMix));
    float alphaBack = clamp(density * archOuter * mix(0.34, 0.46, plungeMix), 0.0, mix(0.68, 0.74, plungeMix)) * smoothstep(0.04, 0.20, abs(rayDir.y));
    float alpha = (crossIdx == 0) ? alphaFront : alphaBack;
    float frontVis = (crossIdx == 0) ? mix(1.06, 1.30, smoothstep(-1.5, 1.8, hit.z)) : 1.0;
    float leftWingLift = 1.0 + 0.08 * smoothstep(1.5, -6.0, hit.x) * smoothstep(6.0, 11.5, r) * (1.0 - smoothstep(16.0, rOut, r));
    vec3 emit = c * (density + silkSpec * 0.30) * archOuter * doppler * lensBoost * frontVis * leftWingLift * mix(1.66, 1.48, plungeMix);
    return vec4(emit, alpha);
}

// Signed closest point distance & tangent parameter along a quadratic Bezier
vec3 quadBezierSigned(vec2 p, vec2 a, vec2 b, vec2 c) {
    float bestD2 = 1e20;
    float bestT = 0.0;
    float bestSign = 1.0;
    const int N = 12;
    vec2 prev = a;
    for (int i = 1; i <= N; i++) {
        float t = float(i) / float(N);
        float u = 1.0 - t;
        vec2 cur = u * u * a + 2.0 * u * t * b + t * t * c;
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

// Real Tidal Disruption Event (TDE) stream:
// Roche-lobe L1 elongation & sonic constriction -> Kelvin-Helmholtz curl + dendritic Murray-law filaments -> disk shock
vec3 evalTidalWisp(vec2 px, vec2 centerPx, vec2 starPx, vec2 diskEdge, vec2 diskVel, float zoom, vec3 tintMul) {
    float chordLen = length(diskEdge - starPx);
    vec2 ctrl = mix(starPx, diskEdge, 0.48) - diskVel * clamp(chordLen * 0.26, 22.0 * zoom, 80.0 * zoom);

    vec2 mn = min(min(starPx, ctrl), diskEdge) - vec2(80.0 * zoom);
    vec2 mx = max(max(starPx, ctrl), diskEdge) + vec2(80.0 * zoom);
    if (px.x < mn.x || px.x > mx.x || px.y < mn.y || px.y > mx.y) return vec3(0.0);

    vec3 bInfo = quadBezierSigned(px, starPx, ctrl, diskEdge);
    float sDist = bInfo.x;
    float t = bInfo.y;

    // Ballistic infall acceleration pouring visibly from L1 bulge down into circularization flare
    float flow = t * (4.6 + 2.2 * t) - mod(uTime * 0.52, 600.0);
    vec3 gFlow = fbmGrad2(vec2(flow, sDist * 0.028));
    float warp1 = gFlow.x;
    float warp2 = clamp(0.5 + gFlow.y * 0.16 - gFlow.z * 0.12, 0.0, 1.0);

    float rootLock = smoothstep(0.0, 0.12, t);
    float envEnd = 1.0 - smoothstep(0.66, 0.996, t);
    // Sonic L1 nozzle pinch around t=0.14 before widening along outer Coriolis dispersion
    float spread = pow(clamp(t, 0.0, 1.0), 0.92) * mix(0.65, 1.12, smoothstep(0.08, 0.55, t));
    float midArch = sin(t * 3.14159);

    float waveS = ((warp1 - 0.5) * 14.5 * midArch + (warp2 - 0.5) * 8.0 * spread) * rootLock;

    float dCore = sDist - waveS * 0.45;
    float l1Pinch = mix(2.8, 0.88, smoothstep(0.0, 0.24, t)) * mix(1.0, 0.82, smoothstep(0.24, 0.65, t));
    float coreW = l1Pinch * max(0.75, zoom * 0.95);
    float starPull = (1.0 - smoothstep(0.0, 0.34, t));
    float coreThread = exp(-(dCore * dCore) / max(coreW * coreW, 0.35))
                     * (0.48 + 0.52 * smoothstep(0.18, 0.86, warp1)) * (0.48 + 0.52 * starPull);

    float strands = 0.0;
    for (int k = 0; k < 4; k++) {
        float fk = float(k);
        float sideK = fk - 1.5;
        float branchSpread = (11.5 * spread) * (0.50 + 0.50 * warp1) + (warp2 - 0.5) * 6.5 * rootLock;
        float dk = sDist - waveS * (0.62 + 0.10 * fk) - sideK * branchSpread;
        float wk = mix(0.62, 1.85, spread) * max(0.75, zoom * 0.95);
        float shred = smoothstep(0.20, 0.86, vnoise(vec2(flow * (1.25 + 0.22 * fk) + fk * 2.3, sDist * 0.065 + fk)));
        strands += exp(-(dk * dk) / max(wk * wk, 0.25)) * shred * (0.44 - 0.045 * abs(sideK));
    }
    strands *= smoothstep(0.03, 0.20, t);

    float wakeW = mix(4.5, 12.5, spread) * max(0.75, zoom * 0.95);
    float wake = exp(-(dCore * dCore) / max(wakeW * wakeW, 1.0)) * smoothstep(0.22, 0.84, warp1) * 0.15;
    float spark = exp(-(dCore * dCore) / max(coreW * coreW * 2.4, 0.5))
                * pow(clamp(warp1 * (0.5 + 0.8 * abs(gFlow.z)), 0.0, 1.0), 2.8) * 0.62;

    vec3 colStar = vec3(1.00, 0.94, 0.80);
    vec3 colGold = vec3(0.98, 0.82, 0.50);
    vec3 colBronze = vec3(0.78, 0.55, 0.36);

    vec3 streamCol = mix(colGold, colBronze, smoothstep(0.24, 0.92, t));
    vec3 outCol = mix(colStar, colGold, smoothstep(0.04, 0.45, t)) * (coreThread * 0.78 + wake + spark)
                + streamCol * (strands * 0.74);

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

    // Subtle Wallust harmony (14%) preserving physical blackbody & deep-space gamut
    float maxT = max(0.001, max(uTint.r, max(uTint.g, uTint.b)));
    vec3 tintMul = mix(vec3(1.0), uTint / maxT, 0.14);

    float tiltAng = uTiltRad + 0.175;
    float ct = cos(tiltAng);
    float st = sin(tiltAng);
    vec2 rotPx = vec2(relPx.x * ct - relPx.y * st, relPx.x * st + relPx.y * ct);
    vec2 scNorm = rotPx / (minDim * 0.5);
    vec2 sc = scNorm / effZoom;

    // 3D Physical Kerr-Painleve Camera Descent:
    // zoom <= 1.0: flies out 24.5 -> 52.0
    // zoom > 1.0: physically plunges past inner disk -> photon sphere (r=1.5) -> event horizon (r=1.0) -> interior (r<1.0)
    float camDist = (effZoom <= 1.0)
        ? clamp(24.5 * pow(effZoom, -0.45), 24.5, 52.0)
        : (0.28 + 24.22 * pow(effZoom, -0.82));
    float outBlend = smoothstep(1.0, 0.22, effZoom);
    float plungeMix = smoothstep(1.4, 7.5, effZoom);
    float camPitch = mix(mix(0.118, 0.165, outBlend), 0.175, plungeMix);
    vec3 camPos = vec3(0.0, sin(camPitch) * camDist, cos(camPitch) * camDist);

    vec3 rHat = normalize(camPos);
    vec3 phiHat = normalize(vec3(camPos.z, 0.0, -camPos.x));

    // Smooth camera orientation: tracks black hole center -> prograde horizon limb -> closing celestial window inside horizon
    float slew1 = smoothstep(4.5, 1.35, camDist);
    float slew2 = smoothstep(1.30, 0.55, camDist);
    vec3 gazeIn = -rHat;
    vec3 gazeLimb = normalize(phiHat * 0.72 + rHat * 0.55);
    vec3 gazeWin = normalize(rHat * 0.98 + phiHat * 0.14);
    vec3 forward = normalize(mix(gazeIn, mix(gazeLimb, gazeWin, slew2), slew1));
    vec3 worldUp = vec3(0.0, 1.0, 0.0);
    vec3 camRight = normalize(cross(forward, worldUp));
    vec3 camUp = normalize(cross(camRight, forward));

    float viewHalfAngle = (effZoom <= 1.0)
        ? (24.5 * 0.60) / (camDist * effZoom)
        : mix(0.60, 0.92, smoothstep(2.0, 36.0, effZoom)) / pow(1.0 + max(effZoom - 220.0, 0.0) / 220.0, 0.72);
    vec3 rdEye = normalize(forward + (camRight * scNorm.x - camUp * scNorm.y) * viewHalfAngle);

    // Physical relativistic observer 3-velocity inside the Gullstrand-Painleve river frame (|vRel| < 1 strictly timelike)
    float gravStrength = mix(0.18, 1.0, w);
    float vRadStat = sqrt(min(gravStrength / max(camDist, 0.1), 0.99));
    float inBoost = smoothstep(2.6, 0.40, camDist);
    float vSpeed = clamp(mix(vRadStat, 0.976, inBoost), 0.001, 0.986);
    float sinLag = 0.18 * smoothstep(10.0, 2.2, camDist) * (1.0 - smoothstep(1.3, 0.45, camDist) * 0.65);
    vec3 vRel = normalize(rHat * sqrt(max(0.01, 1.0 - sinLag * sinLag)) + phiHat * sinLag) * vSpeed;

    // Exact Lorentz boost of viewing ray from observer frame into GP local raindrop frame
    float bObs = length(vRel);
    vec3 bDir = vRel / max(bObs, 1e-6);
    float gamObs = inversesqrt(max(1.0 - bObs * bObs, 1e-5));
    float rpObs = dot(rdEye, bDir);
    vec3 rperpObs = rdEye - bDir * rpObs;
    float lorDenom = max(1.0 - bObs * rpObs, 1e-4);
    vec3 rdRain = normalize(bDir * ((rpObs - bObs) / lorDenom) + rperpObs / (gamObs * lorDenom));

    // Exact conserved gravitational + relativistic Doppler sky factor g_sky = nu_obs / nu_inf
    float kLT = 0.16 * gravStrength;
    float denomCamW = camDist * camDist * camDist + 0.30;
    vec3 Vcam = -rHat * sqrt(gravStrength / camDist) + vec3(camPos.z, 0.0, -camPos.x) * (kLT / denomCamW);
    vec3 nhat = -rdRain;
    float gSky = 1.0 / max(abs(gamObs * lorDenom * (1.0 + dot(nhat, Vcam))), 0.15);

    vec3 hVec = cross(camPos, rdEye);
    float h2 = dot(hVec, hVec);
    float spinProj = clamp(-hVec.y / max(sqrt(h2), 0.5), -1.0, 1.0);
    float critR = 1.50 - 0.11 * spinProj;

    // 3D disk impact coordinate & perspective-exact screen entry point for TDE collapsing star
    vec2 connImpactXZ = vec2(0.0);
    vec2 connDiskPx = uCenterPx;
    vec2 connDiskVel = vec2(-ct, st);
    float connAct = (uConnActive > 0.01 && w > 0.02) ? uConnActive * w : 0.0;
    if (connAct > 0.001) {
        vec2 relStar = uConnPos - uCenterPx;
        vec2 rotStar = vec2(relStar.x * ct - relStar.y * st, relStar.x * st + relStar.y * ct);
        vec2 scStar = rotStar / (minDim * 0.5 * effZoom);
        float starAz = atan(scStar.y * 2.8, scStar.x);
        float impAng = starAz + 0.18;
        float impR = 6.5;
        connImpactXZ = vec2(cos(impAng), sin(impAng)) * impR;

        vec3 imp3D = vec3(connImpactXZ.x, 0.0, connImpactXZ.y);
        vec3 vCam = imp3D - camPos;
        float fwd = max(dot(vCam, forward), 0.1);
        vec2 scImp = vec2(dot(vCam, camRight), -dot(vCam, camUp)) / (fwd * viewHalfAngle);
        scImp *= (1.0 + 1.45 / impR);
        vec2 rotImp = scImp * (minDim * 0.5);
        connDiskPx = uCenterPx + vec2(rotImp.x * ct + rotImp.y * st, -rotImp.x * st + rotImp.y * ct);

        vec3 imp3D2 = imp3D + vec3(-sin(impAng), 0.0, cos(impAng)) * 0.6;
        vec3 vCam2 = imp3D2 - camPos;
        float fwd2 = max(dot(vCam2, forward), 0.1);
        vec2 scImp2 = vec2(dot(vCam2, camRight), -dot(vCam2, camUp)) / (fwd2 * viewHalfAngle);
        scImp2 *= (1.0 + 1.45 / max(length(imp3D2), 1.0));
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
    vec3 pos = camPos;

    // Unified Horizon-Penetrating Kerr-Painleve River Geodesic Integrator (regular across r=r_s down into interior!)
    if (!(camDist > 8.0 && h2 > 660.0 && !(rdEye.y > 0.17 && h2 > 76.0))) {
        hitHorizon = true;
        for (int i = 0; i < 52; i++) {
            float r2 = dot(pos, pos);
            float r = sqrt(r2);
            minR = min(minR, r);

            if (r < 0.25 || (r < rsExtHit && plungeMix < 0.08 && i > 10)) {
                hitHorizon = true;
                break;
            }

            vec3 nn = pos / max(r, 1e-4);
            float bb = sqrt(gravStrength / max(r, 1e-4));
            float dw = r2 * r + 0.30;
            float wf = kLT / dw;
            vec3 vSw = vec3(pos.z, 0.0, -pos.x) * wf;
            vec3 k1x = -nhat - (-nn * bb + vSw);

            float nhn = dot(nhat, nn);
            // Asymptotic horizon capture: photon radially stalled along +r at r <= r_s cannot escape
            if (r <= 1.04 * gravStrength && nhn > 0.965 && dot(pos, k1x) < 0.08 && i >= 10) {
                hitHorizon = true;
                break;
            }

            if (r > max(23.5, camDist * 0.62) && dot(pos, k1x) > 0.0 && i > 1) {
                hitHorizon = false;
                break;
            }
            if (i == 51 && r > 1.05 * gravStrength && dot(pos, k1x) > 0.0) {
                hitHorizon = false;
                break;
            }

            vec3 gRad = -(bb / max(r, 1e-4)) * (nhat - 1.5 * nhn * nn);
            float qSw = nhat.x * pos.z - nhat.z * pos.x;
            float dwdr = -3.0 * kLT * r2 / (dw * dw);
            vec3 gSw = vec3(-nhat.z * wf, 0.0, nhat.x * wf) + nn * (qSw * dwdr);
            vec3 gTot = gRad + gSw;
            vec3 k1h = gTot - nhat * dot(nhat, gTot);

            float dt = clamp(0.21 * r, 0.038, 3.60);
            bendAcc += length(k1h) * dt;

            vec3 k2x = k1x;
            vec3 nextPos;
            vec3 nextNhat;
            if (r > 4.2) {
                nextPos = pos + dt * k1x;
                nextNhat = normalize(nhat + dt * k1h);
            } else {
                vec3 mx = pos + 0.5 * dt * k1x;
                vec3 mh = normalize(nhat + 0.5 * dt * k1h);
                float r2m = dot(mx, mx);
                if (r2m < 0.03) {
                    hitHorizon = true;
                    break;
                }
                float rm = sqrt(r2m);
                vec3 nnm = mx / rm;
                float bbm = sqrt(gravStrength / rm);
                float dwm = r2m * rm + 0.30;
                float wfm = kLT / dwm;
                k2x = -mh - (-nnm * bbm + vec3(mx.z, 0.0, -mx.x) * wfm);

                float nhnm = dot(mh, nnm);
                vec3 gRadM = -(bbm / rm) * (mh - 1.5 * nhnm * nnm);
                float qSwM = mh.x * mx.z - mh.z * mx.x;
                float dwdrM = -3.0 * kLT * r2m / (dwm * dwm);
                vec3 gTotM = gRadM + vec3(-mh.z * wfm, 0.0, mh.x * wfm) + nnm * (qSwM * dwdrM);
                vec3 k2h = gTotM - mh * dot(mh, gTotM);

                nextPos = pos + dt * k2x;
                nextNhat = normalize(nhat + dt * k2h);
            }

            if (crossCount < 2 && ((pos.y > 0.0 && nextPos.y <= 0.0) || (pos.y < 0.0 && nextPos.y >= 0.0))) {
                float tCross = abs(pos.y) / max(abs(pos.y) + abs(nextPos.y), 1e-6);
                vec3 hit = mix(pos, nextPos, tCross) - 0.5 * dt * tCross * (1.0 - tCross) * (k2x - k1x);
                float hitR = length(hit.xz);
                if (hitR >= mix(1.18, 1.44, plungeMix) || crossCount == 0) {
                    vec3 hitDir = normalize(mix(k1x, k2x, tCross));
                    vec4 ds = sampleDisk(hit, hitDir, crossCount, tintMul, connImpactXZ, connAct, plungeMix, bendAcc);
                    if (ds.a > 0.001) {
                        // Damp weak sub-ISCO grazing smudges inside interior void while preserving bright foreground disk
                        float innerAtten = (hitR < mix(1.24, 1.50, plungeMix)) ? smoothstep(mix(1.06, 1.42, plungeMix), mix(1.24, 1.54, plungeMix), hitR) : 1.0;
                        diskAcc += trans * ds.rgb * innerAtten;
                        trans *= (1.0 - ds.a * innerAtten);
                        if (trans < 0.04) {
                            hitHorizon = false;
                            break;
                        }
                    }
                }
                if (hitR >= 1.08) {
                    crossCount++;
                }
            }

            // Swirling helical Magnetized Accretion Corona actively coiling & rising outside photon sphere
            if (r > 1.48 && r < 9.2 && abs(pos.y) < 1.35) {
                float corAng = atan(pos.z, pos.x) - uTime * (0.34 + 0.48 / (r * r + 0.55));
                vec2 corP = vec2(cos(corAng), sin(corAng)) * (r * 0.92);
                float corFil = pow(0.35 + 0.95 * vnoise(corP + vec2(pos.y * 1.6, -pos.y * 1.3)), 1.5);
                float corSmooth = smoothstep(1.35, 0.55, abs(pos.y)) * smoothstep(9.2, 5.0, r) * smoothstep(1.48, 2.10, r);
                float hazeScale = smoothstep(0.18, 0.72, effZoom) * (1.0 - smoothstep(3.5, 16.0, effZoom));
                float hazeEnv = exp(-abs(pos.y) * 2.2) * exp(-pow((r - 2.35) / 2.55, 2.0)) * corFil * corSmooth * hazeScale;
                diskAcc += trans * tintMul * vec3(0.96, 0.80, 0.54) * (hazeEnv * dt * 0.20);
            }

            pos = nextPos;
            nhat = nextNhat;
        }

        // Authentic Kerr n=1 & n=2 orbiting photon ring caustics (100% pitch-black inside horizon!):
        float shadowGate = hitHorizon ? 0.0 : 1.0;
        float extRingW = 1.0 - smoothstep(1.8, 12.0, effZoom);
        float ringSharp = 1.0 / (1.0 + max(effZoom - 2.0, 0.0) * 0.14);
        float phDist = (minR - (1.50 - 0.18 * spinProj)) / max(0.068 * ringSharp, 0.0025);
        float phExt = exp(-phDist * phDist) * extRingW * shadowGate;
        float ein2Ext = exp(-pow((minR - ((1.50 - 0.18 * spinProj) - 0.095 * max(ringSharp, 0.08))) / max(0.024 * ringSharp, 0.0012), 2.0)) * extRingW * shadowGate * 0.44;

        // Intrinsic geodesic photon-sphere caustic (peaks smoothly along the horizon <-> sky closing rim!)
        float bendSharp = mix(0.65, 0.44, plungeMix);
        float bendCaustic = exp(-pow(max(3.95 - bendAcc, 0.0) / bendSharp, 2.0)) * shadowGate * mix(0.28, 0.96, plungeMix);
        float bendSub2 = exp(-pow(max(4.65 - bendAcc, 0.0) / (bendSharp * 0.48), 2.0)) * shadowGate * 0.44 * plungeMix;

        float ringAng = atan(rotPx.y, rotPx.x);
        float ringCaustic = 0.82 + 0.18 * sin(ringAng * 5.0 - mod(uTime * 0.68, 6.2831853))
                                   * cos(ringAng * 3.0 - mod(uTime * 1.12, 6.2831853));
        float ringSide = 0.80 + 0.36 * smoothstep(0.55, -0.55, rotPx.x / max(minDim * 0.16, 1.0));
        vec3 phCol = mix(vec3(0.98, 0.84, 0.56), vec3(1.00, 0.95, 0.84), smoothstep(0.85, 1.15, ringSide));
        float ghostVis = smoothstep(0.06, 0.30, trans);
        float phTotal = (phExt * 1.38 + bendCaustic) + (ein2Ext + bendSub2) * ghostVis;
        diskAcc += trans * tintMul * phCol * (phTotal * ringSide * ringCaustic * w);

        // Suppress diffuse flat halo/bloom cleanly during deep dive so close-up & inside-horizon views keep maximal contrast
        float diffuseSup = smoothstep(0.18, 0.70, effZoom) / (1.0 + max(effZoom - 2.2, 0.0) * 0.45);
        float prismEnv = exp(-pow((minR - (critR + 0.12)) / 0.13, 2.0)) * smoothstep(critR, critR + 0.08, minR) * (hitHorizon ? 0.0 : 1.0) * diffuseSup;
        vec3 prismArc = spectralSilk((minR - critR) * 3.1 + ringAng * 0.12 - mod(uTime * 0.16, 6.2831853));
        diskAcc += trans * prismArc * (prismEnv * 0.14 * ringSide * w);

        float haloTurb = 0.88 + 0.12 * sin(ringAng * 4.0 - mod(uTime * 0.45, 6.2831853));
        float innerHalo = exp(-pow(max(minR - critR, 0.0) / 0.22, 2.0)) * (hitHorizon ? 0.0 : 0.24) * haloTurb * diffuseSup * w;
        diskAcc += trans * tintMul * vec3(0.99, 0.84, 0.58) * (innerHalo * (0.76 + 0.24 * ringSide));

        float outerBloom = exp(-pow(max(minR - critR, 0.0) / 0.80, 2.0)) * (hitHorizon ? 0.0 : 0.13) * diffuseSup * w;
        diskAcc += trans * tintMul * mix(vec3(0.84, 0.66, 0.46), vec3(0.32, 0.44, 0.68), 0.16) * (outerBloom * (0.82 + 0.28 * ringSide));
    } else {
        // Closed-form weak-field Einstein deflection alpha = -(1.88 * M / b^2) * b_vec ensures zero sky-skip seams
        vec3 bVec = camPos - rdEye * dot(camPos, rdEye);
        vec3 escDir = normalize(rdEye - bVec * (1.88 * gravStrength / max(h2, 1.0)));
        nhat = -escDir;
    }

    vec3 skyDir = normalize(-nhat);
    // Unconditional derivative evaluation (required by GLSL ES 3.00 to avoid 2x2 quad artifacts along shadow border)
    vec3 skyDeriv = min(fwidth(skyDir), vec3(0.12));

    vec3 bgCol = vec3(0.0);
    if (!hitHorizon && trans > 0.02) {
        vec3 defl = skyDir - rdEye;
        float deflLen = length(defl);
        vec3 deflSoft = defl / (1.0 + deflLen * 0.85);

        vec2 deflCam = vec2(dot(deflSoft, camRight), -dot(deflSoft, camUp));
        float scLen = length(sc);
        float lensEnv = (1.0 / (1.0 + pow(max(scLen / 0.66, 0.0), 3.2))) * smoothstep(1.72, 0.95, scLen);

        vec2 deflRot = vec2(deflCam.x * ct + deflCam.y * st, -deflCam.x * st + deflCam.y * ct);
        vec2 uvShift = deflRot * (0.24 * lensEnv * w) * (vec2(minDim / res.x, minDim / res.y) * clamp(effZoom, 0.08, 3.5));
        vec2 uvLens = clamp(vTexCoord + uvShift, vec2(0.002), vec2(0.998));

        float dispAmt = clamp(length(uvShift) * 0.022, 0.0, 0.0030) * w;
        vec2 dispDir = (length(relPx) > 0.5) ? normalize(relPx) * dispAmt : vec2(0.0);

        float cr = texture(uTex, sampUv(clamp(uvLens + dispDir, vec2(0.002), vec2(0.998)))).r;
        float cg = texture(uTex, sampUv(uvLens)).g;
        float cb = texture(uTex, sampUv(clamp(uvLens - dispDir, vec2(0.002), vec2(0.998)))).b;
        vec3 warpedDesktop = vec3(cr, cg, cb);

        float voidDark = smoothstep(critR, 3.2, minR);
        float bhVignette = exp(-pow(scLen / 0.90, 1.85));
        float dim = mix(0.945, 0.985, bhVignette) * w;
        float desktopDiveFade = 1.0 - smoothstep(1.6, 4.2, effZoom);
        bgCol = warpedDesktop * (1.0 - dim) * mix(0.06, 1.0, voidDark) * desktopDiveFade;

        float sky3DBlend = smoothstep(1.30, 3.20, effZoom);

        if (sky3DBlend < 0.999) {
            vec2 rdCam = vec2(dot(rdEye, camRight), -dot(rdEye, camUp)) / max(0.50, dot(rdEye, forward));
            vec2 skyDefl = rdCam + deflCam * (0.72 * lensEnv);
            float galWeight = 0.0;
            vec4 voidField = sampleCosmicVoid(skyDefl, minR, scLen, galWeight);
            float voidProxFade = mix(0.35, 1.0, smoothstep(0.20, 0.72, effZoom));
            vec3 col2D = voidField.rgb * voidProxFade;

            if (trans > 0.18) {
                col2D += sampleEinsteinArcs(rotPx, minR, critR);
            }

            float tangStretch = 1.0;
            vec2 tangDir = vec2(0.0, 1.0);
            if (minR < 4.5) {
                float rPxLen = length(relPx);
                if (rPxLen > 1.0) tangDir = vec2(-relPx.y, relPx.x) / rPxLen;
                tangStretch = 1.0 + 4.8 * exp(-max(minR - critR, 0.0) * 1.35) * w;
            }

            float starPxScale = pow(clamp(effZoom, 0.05, 18.0), -0.58);
            vec2 sp = uCenterPx + (uvLens * res - uCenterPx) * starPxScale;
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
                float mwT3 = mix(0.955, 0.885, galW3);
                stars3D = sampleStars3D(skyDir, 44.0, mwT3, 3.1, dustExt3, skyDeriv) * 0.85
                        + sampleStars3D(skyDir, 96.0, 0.920, 1.7, dustExt3 * 0.72, skyDeriv) * 1.15;
            }
            float gClamped = clamp(gSky, 0.72, 1.28);
            vec3 relShift = mix(
                vec3(1.0),
                vec3(0.88 + 0.14 * gClamped, 0.94 + 0.10 * gClamped, 1.0 + 0.22 * (gClamped - 1.0)) * clamp(gSky, 0.70, 1.32),
                plungeMix * 0.45
            );
            bgCol += (void3D.rgb + stars3D * starOcc) * relShift * sky3DBlend * w;
        }
    }

    vec3 linearOut = bgCol * trans + diskAcc * w;

    if (connAct > 0.001) {
        vec3 wisp = evalTidalWisp(px, uCenterPx, uConnPos, connDiskPx, connDiskVel, clamp(effZoom, 0.15, 5.0), tintMul);
        float shadowBlock = hitHorizon ? 0.15 : 1.0;
        linearOut += wisp * shadowBlock * connAct;
    }

    vec3 toned = acesTone(linearOut * 0.94);
    toned += (vec3(1.0) - toned) * vec3(0.004, 0.005, 0.009);
    float tl = dot(toned, vec3(0.299, 0.587, 0.114));
    toned = clamp(mix(vec3(tl), toned, 1.0 + 0.24 * smoothstep(0.14, 0.6, tl)), 0.0, 1.0);
    float grain = (hash12(px + fract(uTime * 17.3) * 100.0) - 0.5) * 0.007;
    fragColor = vec4(clamp(toned + grain, vec3(0.0), vec3(1.0)), 1.0);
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
        if (previewTex_) { glDeleteTextures(1, &previewTex_); previewTex_ = 0; }
        if (previewFbo_) { glDeleteFramebuffers(1, &previewFbo_); previewFbo_ = 0; }
        if (progBlit_) { glDeleteProgram(progBlit_); progBlit_ = 0; }
        if (progGeo_) { glDeleteProgram(progGeo_); progGeo_ = 0; }
        if (progFallback_) { glDeleteProgram(progFallback_); progFallback_ = 0; }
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
    if (!progBlit_ || !progGeo_ || !progFallback_) return false;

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

    fbItemSize_ = glGetUniformLocation(progFallback_, "uItemSize");
    fbBg_ = glGetUniformLocation(progFallback_, "uBg");
    fbFg_ = glGetUniformLocation(progFallback_, "uFg");
    fbOpacity_ = glGetUniformLocation(progFallback_, "uOpacity");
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
    if (desktopFbo_ && w == physW_ && h == physH_ && desktopTex_) return;
    if (!desktopTex_) desktopTex_ = makeTexture();
    glBindTexture(GL_TEXTURE_2D, desktopTex_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    if (!desktopFbo_) glGenFramebuffers(1, &desktopFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, desktopFbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, desktopTex_, 0);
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
        glDisable(GL_BLEND);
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
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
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

    glBindFramebuffer(GL_FRAMEBUFFER, previewFbo_);
    glViewport(0, 0, physW_, physH_);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    float cx = static_cast<float>(params.logicalW) * 0.5f + params.surfOffsetX;
    float cy = static_cast<float>(params.logicalH) * 0.5f - 12.0f + params.surfOffsetY;

    glDisable(GL_BLEND);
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
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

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
