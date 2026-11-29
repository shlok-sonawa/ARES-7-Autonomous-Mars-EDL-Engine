import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import requests
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    import rasterio
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    from sgp4.api import Satrec, jday
    HAS_SGP4 = True
except ImportError:
    HAS_SGP4 = False

# ==============================================================================
# PATHS & CONFIGURATION
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FRONTEND_DIR = BASE_DIR / "frontend"
ASSETS_DIR = FRONTEND_DIR / "assets"
CACHE_FILE = DATA_DIR / "live_telemetry_cache.json"

GLOBAL_DEM_PATH = DATA_DIR / "Mars_HRSC_MOLA_BlendDEM_Global_200mp_v2.tif"
TERRAIN_JSON_PATH = ASSETS_DIR / "mars_terrain.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AresDrop 4K - Hybrid Interplanetary & Mars EDL Simulator", version="2.5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

# ==============================================================================
# MARS LANDING SITES (MOLA GLOBAL + HIRISE JEZERO)
# ==============================================================================
MARS_SITES = {
    "jezero": {
        "name": "Jezero Crater (Perseverance / HiRISE 2m)",
        "lat": 18.38,
        "lon": 77.58,
        "has_hirise": True,
        "elevation_offset_m": -2570.0,
        "description": "Ancient river delta & paleolake; ultra-HD MRO HiRISE DTM active."
    },
    "gale": {
        "name": "Gale Crater (Curiosity / Mount Sharp)",
        "lat": -5.45,
        "lon": 137.44,
        "has_hirise": False,
        "elevation_offset_m": -4500.0,
        "description": "5.5 km central peak Aeolis Mons; MOLA-HRSC regional terrain."
    },
    "olympus": {
        "name": "Olympus Mons Caldera Rim",
        "lat": 18.65,
        "lon": 226.20,
        "has_hirise": False,
        "elevation_offset_m": 21229.0,
        "description": "Tallest shield volcano in the Solar System; steep caldera walls."
    },
    "valles": {
        "name": "Valles Marineris (Coprates Chasma)",
        "lat": -13.90,
        "lon": 300.80,
        "has_hirise": False,
        "elevation_offset_m": -6200.0,
        "description": "4,000 km tectonic canyon system; deep valley descent corridor."
    }
}

# ==============================================================================
# LIVE NASA JPL HORIZONS & CELESTRAK SATELLITE TELEMETRY
# ==============================================================================
def _kepler_fallback_vectors(now_dt: datetime) -> Dict[str, Any]:
    j2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    days = (now_dt - j2000).total_seconds() / 86400.0

    e_theta = math.radians((100.46435 + 0.985609101 * days) % 360.0)
    e_r = 1.000 * (1 - 0.0167**2) / (1 + 0.0167 * math.cos(e_theta))
    earth_pos = [e_r * math.cos(e_theta), 0.0, -e_r * math.sin(e_theta)]

    m_theta = math.radians((355.45332 + 0.52402068 * days) % 360.0)
    m_r = 1.523679 * (1 - 0.0934**2) / (1 + 0.0934 * math.cos(m_theta))
    m_inc = math.radians(1.85)
    mars_pos = [
        m_r * math.cos(m_theta),
        m_r * math.sin(m_theta) * math.sin(m_inc),
        -m_r * math.sin(m_theta) * math.cos(m_inc),
    ]

    dist_au = math.dist(earth_pos, mars_pos)
    return {
        "earth_au": earth_pos,
        "mars_au": mars_pos,
        "earth_mars_distance_mkm": round(dist_au * 149.5978707, 2),
        "mro_status": "MRO Polar Orbit (255 x 320 km) Nominal",
        "source": "KEPLERIAN_EPHEMERIS_ENGINE"
    }


def fetch_jpl_horizons_vectors(now_dt: datetime) -> Dict[str, Any]:
    start_str = now_dt.strftime("%Y-%m-%d %H:%M")
    stop_dt = datetime.fromtimestamp(now_dt.timestamp() + 3600, tz=timezone.utc)
    stop_str = stop_dt.strftime("%Y-%m-%d %H:%M")

    def query_body(command_id: str) -> Optional[List[float]]:
        url = "https://ssd.jpl.nasa.gov/api/horizons.api"
        params = {
            "format": "json",
            "COMMAND": f"'{command_id}'",
            "OBJ_DATA": "'NO'",
            "MAKE_EPHEM": "'YES'",
            "EPHEM_TYPE": "'VECTORS'",
            "CENTER": "'500@10'",
            "START_TIME": f"'{start_str}'",
            "STOP_TIME": f"'{stop_str}'",
            "STEP_SIZE": "'1 h'",
            "VEC_TABLE": "'1'",
            "OUT_UNITS": "'AU-D'"
        }
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        text = resp.json().get("result", "")
        if "$$SOE" not in text:
            return None
        block = text.split("$$SOE")[1].split("$$EOE")[0]
        for line in block.splitlines():
            if "X =" in line and "Y =" in line and "Z =" in line:
                parts = line.replace("X =", " ").replace("Y =", " ").replace("Z =", " ").split()
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                return [x, z, -y]
        return None

    try:
        earth_vec = query_body("399")
        mars_vec = query_body("499")
        if earth_vec and mars_vec:
            dist_au = math.dist(earth_vec, mars_vec)
            return {
                "earth_au": earth_vec,
                "mars_au": mars_vec,
                "earth_mars_distance_mkm": round(dist_au * 149.5978707, 2),
                "mro_status": "NASA JPL HORIZONS LIVE | MRO (-74) LOCKED",
                "source": "NASA_JPL_HORIZONS_LIVE"
            }
    except Exception:
        pass

    return _kepler_fallback_vectors(now_dt)


def fetch_celestrak_leo_satellites(now_dt: datetime) -> List[Dict[str, Any]]:
    targets = [
        {"name": "ISS (ZARYA)", "catnr": 25544, "agency": "NASA", "color": "#38bdf8"},
        {"name": "CARTOSAT-3", "catnr": 44804, "agency": "ISRO", "color": "#fb923c"},
        {"name": "RISAT-2BR1", "catnr": 44857, "agency": "ISRO", "color": "#4ade80"},
    ]
    satellites = []
    jd, fr = (0.0, 0.0)
    if HAS_SGP4:
        jd, fr = jday(now_dt.year, now_dt.month, now_dt.day, now_dt.hour, now_dt.minute, now_dt.second)

    for idx, t in enumerate(targets):
        lat, lon, alt_km = 28.5 * math.sin(idx + 0.5), (idx * 115.0 - 60.0), 415.0 + idx * 45.0
        status = "CACHED_ORBIT"
        try:
            url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={t['catnr']}&FORMAT=TLE"
            r = requests.get(url, timeout=4)
            lines = [ln.strip() for ln in r.text.strip().splitlines() if ln.strip()]
            if len(lines) >= 3 and HAS_SGP4:
                sat = Satrec.twoline2rv(lines[1], lines[2])
                e, pos_km, _ = sat.sgp4(jd, fr)
                if e == 0:
                    x, y, z = pos_km
                    r_mag = math.sqrt(x*x + y*y + z*z)
                    alt_km = round(r_mag - 6371.0, 1)
                    lat = round(math.degrees(math.asin(z / r_mag)), 2)
                    lon = round(math.degrees(math.atan2(y, x)), 2)
                    status = "LIVE_TLE"
        except Exception:
            pass

        satellites.append({
            "name": t["name"],
            "catnr": t["catnr"],
            "agency": t["agency"],
            "lat": lat,
            "lon": lon,
            "alt_km": alt_km,
            "inclination_deg": 51.6 if t["catnr"] == 25544 else 97.5,
            "color": t["color"],
            "status": status
        })
    return satellites


def build_mission_trajectory(jpl_data: Dict[str, Any]) -> Dict[str, Any]:
    earth_au = jpl_data["earth_au"]
    mars_au = jpl_data["mars_au"]

    # Phase 1: Ascent + 2 LEO Phasing Revolutions (Earth radius = 1.0)
    leo_points = []
    for i in range(45):
        t = i / 44.0
        r = 1.0 + 0.16 * (t ** 0.72)
        theta = t * math.pi * 0.65
        inc = math.radians(28.5)
        leo_points.append([
            round(r * math.cos(theta), 4),
            round(r * math.sin(theta) * math.sin(inc), 4),
            round(-r * math.sin(theta) * math.cos(inc), 4)
        ])

    for i in range(130):
        t = i / 129.0
        theta = math.pi * 0.65 + t * (4.0 * math.pi)
        r = 1.16
        inc = math.radians(28.5)
        leo_points.append([
            round(r * math.cos(theta), 4),
            round(r * math.sin(theta) * math.sin(inc), 4),
            round(-r * math.sin(theta) * math.cos(inc), 4)
        ])

    # Phase 2: Heliocentric Hohmann Transfer Curve
    scale = 45.0
    p0 = np.array(earth_au) * scale
    p2 = np.array(mars_au) * scale
    mid_dir = (p0 / np.linalg.norm(p0)) + (p2 / np.linalg.norm(p2))
    if np.linalg.norm(mid_dir) < 1e-3:
        mid_dir = np.array([0.0, 0.0, 1.0])
    mid_dir = mid_dir / np.linalg.norm(mid_dir)
    p1 = mid_dir * ((np.linalg.norm(p0) + np.linalg.norm(p2)) * 0.64) + np.array([0.0, 2.2, 0.0])

    transfer_points = []
    for i in range(160):
        t = i / 159.0
        pt = ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2
        transfer_points.append([round(float(pt[0]), 3), round(float(pt[1]), 3), round(float(pt[2]), 3)])

    return {
        "leo_ascent_and_orbit": leo_points,
        "heliocentric_transfer": transfer_points,
        "telemetry_metrics": {
            "leo_altitude_km": 408.0,
            "leo_velocity_kms": 7.67,
            "tmi_delta_v_kms": 3.61,
            "cruise_duration_days": 214,
            "entry_interface_kms": 5.9,
            "peak_plasma_temp_c": 1480
        }
    }


# ==============================================================================
# ROUTES
# ==============================================================================
@app.get("/")
def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"status": "Backend online. Place index.html inside frontend/."}


@app.get("/api/live-mission")
def get_live_mission(force_refresh: bool = False):
    now_dt = datetime.now(timezone.utc)
    if not force_refresh and CACHE_FILE.exists():
        try:
            cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if time.time() - cached.get("timestamp", 0) < 900:
                return cached
        except Exception:
            pass

    jpl_data = fetch_jpl_horizons_vectors(now_dt)
    leo_sats = fetch_celestrak_leo_satellites(now_dt)
    trajectory = build_mission_trajectory(jpl_data)

    payload = {
        "timestamp": time.time(),
        "utc_time": now_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "jpl_ephemeris": jpl_data,
        "leo_satellites": leo_sats,
        "mission_trajectory": trajectory
    }

    try:
        CACHE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass

    return payload


@app.get("/api/sites")
def list_mars_sites():
    return {"sites": MARS_SITES, "global_dem_available": GLOBAL_DEM_PATH.exists()}


@app.get("/api/terrain")
def get_terrain(site: str = Query("jezero")):
    site_key = site.lower()
    if site_key == "jezero" and TERRAIN_JSON_PATH.exists():
        try:
            return json.loads(TERRAIN_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    info = MARS_SITES.get(site_key, MARS_SITES["jezero"])
    grid_size = 128

    if HAS_RASTERIO and GLOBAL_DEM_PATH.exists():
        try:
            with rasterio.open(GLOBAL_DEM_PATH) as src:
                lon = info["lon"] if info["lon"] <= 180 else info["lon"] - 360
                row, col = src.index(lon, info["lat"])
                half = grid_size // 2
                col_off = max(0, min(src.width - grid_size, col - half))
                row_off = max(0, min(src.height - grid_size, row - half))
                win = Window(col_off, row_off, grid_size, grid_size)
                elev = src.read(1, window=win).astype(np.float32)
                elev = np.nan_to_num(elev, nan=info["elevation_offset_m"])
                elev_rel = elev - float(np.mean(elev))

                gy, gx = np.gradient(elev_rel, 200.0)
                slope_deg = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))
                hazard = np.clip(slope_deg / 25.0, 0.0, 1.0)

                return {
                    "site": site_key,
                    "name": info["name"],
                    "source": "NASA_HRSC_MOLA_GLOBAL_DEM_200M",
                    "width": grid_size,
                    "height": grid_size,
                    "resolution_m": 200.0,
                    "elevations": np.round(elev_rel, 2).tolist(),
                    "hazard_scores": np.round(hazard, 3).tolist()
                }
        except Exception:
            pass

    x = np.linspace(-3.2, 3.2, grid_size)
    y = np.linspace(-3.2, 3.2, grid_size)
    xx, yy = np.meshgrid(x, y)
    crater = -28.0 * np.exp(-((xx - 0.6)**2 + (yy + 0.4)**2) * 1.6)
    ridge = 24.0 * np.sin(xx * 1.3) * np.cos(yy * 1.1) + 6.0 * np.sin(xx * 4.5) * np.sin(yy * 4.2)
    zz = crater + ridge
    gy, gx = np.gradient(zz, 4.0)
    hazard = np.clip(np.degrees(np.arctan(np.sqrt(gx**2 + gy**2))) / 25.0, 0.0, 1.0)

    return {
        "site": site_key,
        "name": info["name"],
        "source": "SYNTHETIC_TERRAIN_FALLBACK",
        "width": grid_size,
        "height": grid_size,
        "resolution_m": 10.0,
        "elevations": np.round(zz, 2).tolist(),
        "hazard_scores": np.round(hazard, 3).tolist()
    }


class SimRequest(BaseModel):
    site: str = "jezero"
    target_x: float = 0.0
    target_z: float = 0.0
    fuel_kg: float = 420.0


@app.post("/api/simulate")
def simulate_edl(req: SimRequest):
    steps = 100
    points = []
    for i in range(steps):
        t = i / (steps - 1)
        if t < 0.72:
            p = t / 0.72
            alt = 950.0 * ((1.0 - p) ** 1.85) + 24.0
            x = req.target_x * p + 55.0 * ((1.0 - p) ** 2)
            z = req.target_z * p - 42.0 * ((1.0 - p) ** 2)
            phase = "AEROSHELL_ENTRY" if p < 0.35 else ("HEATSHIELD_DROP" if p < 0.55 else "POWERED_DESCENT")
        else:
            p = (t - 0.72) / 0.28
            alt = 24.0 * (1.0 - p)
            x = req.target_x
            z = req.target_z
            phase = "SKYCRANE_BRIDLE_LOWER" if p < 0.85 else "TOUCHDOWN_FLYAWAY"

        points.append({
            "t": round(t, 4),
            "x": round(x, 2),
            "y": round(alt, 2),
            "z": round(z, 2),
            "phase": phase
        })

    return {
        "site": req.site,
        "trajectory": points,
        "fuel_remaining_kg": round(max(18.0, req.fuel_kg - 312.4), 1)
    }