# Bin Idris

Wayland/Hyprland Wi-Fi manager and desktop gravitational lensing overlay built on an OpenGL ES 3.0 real-time 3D Kerr black hole shader, dynamic Cairo/Pango orbital UI, and `ext-image-copy-capture-v1` compositing.

## Preview

![Bin Idris Deep Zoom](assets/bin-idris-zoom.jpg)

![Bin Idris Horizon Approach](assets/bin-idris-horizon.jpg)

![Bin Idris Live Tidal Stream](assets/bin-idris-live.jpg)

![Bin Idris Cosmic Zoom Out](assets/bin-idris-zoom-out.jpg)

- **Deep Plunge (`14.0x`)**: [`assets/bin-idris-zoom.jpg`](assets/bin-idris-zoom.jpg)
- **Horizon Approach (`6.5x`)**: [`assets/bin-idris-horizon.jpg`](assets/bin-idris-horizon.jpg)
- **Tidal Stream Macro (`1.85x`)**: [`assets/bin-idris-live.jpg`](assets/bin-idris-live.jpg)
- **Default Orbit (`1.0x`)**: [`assets/bin-idris-preview.png`](assets/bin-idris-preview.png)
- **Cosmic Zoom Out (`0.35x`)**: [`assets/bin-idris-zoom-out.jpg`](assets/bin-idris-zoom-out.jpg)

## Features

- **3D Relativistic Geodesic Ray-Marcher & HDR Bloom (GLES 3.0)**
  - Null geodesic integration using Velocity-Verlet Schwarzschild Binet equations with Kerr Lense-Thirring frame-dragging (`spinJ`), prograde/retrograde critical impact asymmetry (`critR`), razor-sharp `n=1` / `n=2` photon ring caustics, and a 5-level Dual-Kawase HDR bloom + ACES filmic composite pipeline (`renderHdrComposite`).
- **Keplerian Accretion Disk & Multi-Scale Turbulence (`sampleDisk`)**
  - Differential Keplerian shear (`omegaKep`), analytical curl turbulence (`fbmGrad2`), Page–Thorne and Novikov–Thorne radial flux balance, Planckian blackbody color grading (`blackbodyPlanck`), gravitational redshift + Doppler beaming (`g`), and continuous logarithmic multi-octave Zoom LOD (`deepBillow`, `deepFil`).
- **Dynamic Cosmic Web, Starfield & Gravitational Lensing**
  - Drifting Milky Way dust corridor (`sampleCosmicVoid`) with dark nebula extinction (`dustExt`), multi-tier Salpeter IMF starfield with per-star scintillation and binary systems (`starLayerLensed`), dynamic Einstein arcs (`sampleEinsteinArcs`), 3D sky transition during horizon plunge, and live desktop lensing via `ext-image-copy-capture-v1`.
- **Roche Tidal Plasma Stream & Orbiting SSID Stars (`Cairo` + `Pango`)**
  - Discovered Wi-Fi networks (`nmcli`) glide smoothly along Keplerian orbits (`UiCairo::advancePull`) outside the exclusion ellipse with Harvard spectral coloring and optical hairline diffraction spikes.
  - Connected SSIDs channel a braided cubic-Bezier plasma stream (`evalTidalWisp`, `cubicBezierSigned`) tangentially into a 3D circularization bow shock and spiral wake (`impactFlare`, `spiralWake`), with directional `uConnRange` emergence from the star on connect and inward gravitational drain on disconnect.
- **Dynamic Wallust Integration & Hyprland Modes**
  - Watches `~/.config/waybar/wallust/colors-waybar.css` via `inotify` and supports `--mode wifi`, `--mode surf`, `--mode surf-pin`, and headless `--render-preview <out.png>` (`--preview-zoom`, `--preview-time`, `--conn-start`, `--conn-end`).

## Build & Install

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
cmake --install build
```

Installs the `bin-idris` binary to `~/.local/bin/bin-idris`.

### Render Offscreen Preview

```bash
./build/bin-idris --render-preview assets/bin-idris-preview.png
```
