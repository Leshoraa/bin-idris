# Bin Idris

Wayland/Hyprland Wi-Fi manager and desktop gravitational lensing overlay built on an OpenGL ES 3.0 real-time 3D Kerr black hole shader, dynamic Cairo/Pango orbital UI, and `ext-image-copy-capture-v1` compositing.

## Preview

![Bin Idris Deep Zoom](assets/bin-idris-zoom.jpg)

![Bin Idris Live Overlay](assets/bin-idris-live.jpg)

![Bin Idris Cosmic Zoom Out](assets/bin-idris-zoom-out.jpg)

- **Live Deep Zoom**: [`assets/bin-idris-zoom.jpg`](assets/bin-idris-zoom.jpg)
- **Live Hyprland Overlay (Default)**: [`assets/bin-idris-live.jpg`](assets/bin-idris-live.jpg)
- **Live Cosmic Zoom Out**: [`assets/bin-idris-zoom-out.jpg`](assets/bin-idris-zoom-out.jpg)
- **Headless Offscreen Render**: [`assets/bin-idris-preview.png`](assets/bin-idris-preview.png)

## Features

- **3D Kerr-Relativistic Geodesic Ray-Marcher (GLES 3.0)**
  - Null geodesic integration with Lense-Thirring frame-dragging (`r < 5.5`), prograde/retrograde critical impact asymmetry (`critR`, `rsHit`), analytical weak-field Einstein deflection on sky-skip rays, and Lyapunov-compressed `n=1` / `n=2` photon ring caustics with prismatic dispersion.
- **Keplerian Accretion Disk & Magnetized Corona**
  - Differential Keplerian shear (`omegaKep`), analytical divergence-free curl turbulence (`fbmGrad3` + `fbmGrad2`), Novikov-Thorne thermal dissipation (`ntStress`), Planckian blackbody color grading (`blackbodyPlanck`), exact relativistic `g`-factor beaming and gravitational redshift, dark silicate absorption lanes (`darkLane`), and coiling magnetized corona wisps (`corFil`).
- **Dynamic Cosmic Web, Starfield & Gravitational Lensing**
  - Drifting Zel'dovich / dendritic Milky Way dust corridor (`sampleCosmicVoid`) with Barnard dark nebula extinction (`dustExt`), multi-tier Salpeter IMF starfield with asynchronous per-star scintillation and orbiting binary stars (`starLayerLensed`), tangential Einstein lensing, dynamic Einstein arcs (`sampleEinsteinArcs`), and live desktop lensing via `ext-image-copy-capture-v1`.
- **Roche Tidal Disruption Stream & Orbiting SSID Stars (`Cairo` + `Pango`)**
  - Discovered Wi-Fi networks (`nmcli`) orbit smoothly outside the exclusion ellipse with Harvard spectral coloring and optical hairline diffraction crosses.
  - The connected SSID projects a prolate Roche L1 photosphere bulge and braided hydrodynamic plasma/dust stream (`evalTidalWisp`) feeding a 3D circularization bow shock and spiral wake (`impactFlare`, `spiralWake`) inside the accretion disk.
- **Dynamic Wallust Integration & Hyprland Modes**
  - Watches `~/.config/waybar/wallust/colors-waybar.css` via `inotify` and supports `--mode wifi`, `--mode surf`, `--mode surf-pin`, and headless `--render-preview <out.png>`.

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
