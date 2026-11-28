# ARESDROP 3D // Global Mars TRN & Autonomous EDL Engine

An interactive, zero-install 3D browser aerospace simulator modeling end-to-end interplanetary transit, orbital mechanics, autonomous Terrain Relative Navigation (TRN), Sky Crane Entry, Descent, and Landing (EDL), and Martian surface mineral spectroscopy.

## Mission Architecture (3-Stage Pipeline)

### 1. Earth Parking Orbit & Trans-Mars Injection (TMI)
- Simulates multi-orbit apogee-raising maneuvers around Earth with real-time vis-viva orbital velocity telemetry (`km/s`) and altitude tracking.
- Executes Trans-Mars Injection (TMI) trajectory burns toward Mars.

### 2. Mars Orbital Insertion (MOI) & Capture
- Models retro-propulsion capture into Mars orbit at configurable capture altitudes (`250–800 km`) before transitioning to surface landing site selection.

### 3. Autonomous Sky Crane EDL & Surface Rover Operations
- **Interactive Site Selection & AI Hazard Heatmap:** Evaluates Digital Elevation Models (DEM) across 5 Mars sectors (*Jezero Crater, Olympus Mons, Valles Marineris, Gale Crater, Hellas Planitia*) or custom Latitude/Longitude coordinates. Custom GLSL shaders highlight safe zones (`<5°`), caution zones (`5–10°`), and hazards (`>10°`). Users can select AI-recommended safe landing zones or click anywhere on the 3D terrain to pin a custom target.
- **4-Phase Powered Descent:** Executes thruster-controlled Sky Crane descent with live altitude-vs-velocity telemetry curves, touchdown, pyro bridal-cable severance, and flyaway maneuver with Martian dust particle dynamics.
- **Perseverance Rover & PIXL/SuperCam Spectrometer:** Drive the rover across Martian terrain (`W/A/S/D`) and fire the SuperCam laser (`[E]`) to scan and log surface mineral compositions and subsurface water-ice percentages.

## Controls

- **Mouse Drag / Scroll:** Orbit and zoom camera (in `Free Orbit Cam` mode)
- **Click Terrain (Standby):** Lock a custom landing target
- **W / A / S / D or Arrow Keys:** Drive rover after touchdown
- **E Key:** Fire SuperCam spectrometer laser and log mineral core sample

## Tech Stack

- **3D Rendering & Shaders:** Three.js (WebGL), Custom GLSL Day/Night & Slope-Heatmap Shaders
- **Physics & Math:** Vis-viva orbital mechanics, bilinear DEM height/slope interpolation, particle dust dynamics
- **Frontend:** Vanilla HTML5, CSS3, ES Modules (Zero build dependencies)

## Running Locally

Because the application uses native ES Modules (`type="module"`), serve it over any local HTTP server:

```bash
# Using Python
python -m http.server 8080

# Or using Node.js
npx serve .
