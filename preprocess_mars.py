import os
import json
import numpy as np
import rasterio
from scipy.ndimage import sobel, generic_filter
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "frontend", "assets")
os.makedirs(OUT_DIR, exist_ok=True)


def find_nasa_files():
    dtm_file = None
    ortho_file = None
    for f in os.listdir(DATA_DIR):
        upper = f.upper()
        full = os.path.join(DATA_DIR, f)
        if not os.path.isfile(full):
            continue
        if upper.startswith("DTEED") or upper.startswith("DTEEC") or upper.endswith(".IMG"):
            dtm_file = full
        elif "ORTHO" in upper or upper.endswith((".JP2", ".TIF", ".TIFF", ".JPG", ".PNG")):
            ortho_file = full
    return dtm_file, ortho_file


def normalize_band(arr):
    valid = arr[np.isfinite(arr) & (arr > 0)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    p2, p98 = np.percentile(valid, (2, 98))
    scaled = np.clip((arr - p2) / max(p98 - p2, 1e-6), 0, 1)
    return (scaled * 255).astype(np.uint8)


def process_terrain():
    dtm_path, ortho_path = find_nasa_files()
    if not dtm_path:
        raise FileNotFoundError(f"Koi NASA DTM file nahi mili {DATA_DIR} mein! Files check karo.")

    print(f"[1/4] NASA DTM padh rahe hain: {os.path.basename(dtm_path)}")
    with rasterio.open(dtm_path) as src:
        band = src.read(1).astype(np.float32)
        nodata = src.nodata if src.nodata is not None else -3.4028227e38
        pixel_size = abs(src.transform.a) if abs(src.transform.a) > 0 else 2.01

        # Valid data mask (NASA HiRISE DTMs have rotated corners with nodata)
        valid_mask = (band > -1e10) & (band != nodata) & np.isfinite(band)

        # Find richest central window of size 256x256 (512m x 512m real Mars terrain)
        GRID = 256
        h, w = band.shape
        cy, cx = h // 2, w // 2
        half = GRID // 2

        # Search near center for a window with 100% valid pixels
        best_r, best_c = max(0, cy - half), max(0, cx - half)
        for dy in range(-400, 401, 50):
            for dx in range(-400, 401, 50):
                r0, c0 = cy - half + dy, cx - half + dx
                if 0 <= r0 and r0 + GRID <= h and 0 <= c0 and c0 + GRID <= w:
                    patch_valid = valid_mask[r0:r0 + GRID, c0:c0 + GRID]
                    if np.all(patch_valid):
                        best_r, best_c = r0, c0
                        break
            else:
                continue
            break

        elev = band[best_r:best_r + GRID, best_c:best_c + GRID].copy()
        med = float(np.median(elev[elev > -1e10])) if np.any(elev > -1e10) else 0.0
        elev[elev <= -1e10] = med
        elev = elev - float(np.min(elev))  # Relative height in meters above lowest point

    print(f"[2/4] Terrain cropped ({GRID}x{GRID} @ {pixel_size:.2f}m/px). Slope & Hazard AI scan chal raha hai...")

    # Calculate true physical slope in degrees using Sobel gradients
    dz_dx = sobel(elev, axis=1) / (8.0 * pixel_size)
    dz_dy = sobel(elev, axis=0) / (8.0 * pixel_size)
    slope_deg = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))

    # Local roughness (3x3 standard deviation in meters)
    roughness = generic_filter(elev, np.std, size=3)

    # Landing Safety Score (0 = Lethal Crater/Cliff, 100 = Flat Safe Pad)
    # NASA EDL constraint: Slope < 10 deg and Roughness < 0.8m
    slope_penalty = np.clip(slope_deg / 15.0, 0, 1) * 70.0
    rough_penalty = np.clip(roughness / 1.2, 0, 1) * 30.0
    safety_score = np.clip(100.0 - (slope_penalty + rough_penalty), 0, 100)

    # Generate Hazard Heatmap Texture (Green = Safe, Yellow = Caution, Red = Hazard)
    hazard_rgb = np.zeros((GRID, GRID, 3), dtype=np.uint8)
    safe = safety_score >= 72
    warn = (safety_score >= 45) & (~safe)
    danger = safety_score < 45

    hazard_rgb[safe] = [34, 197, 94]      # Emerald Green (Safe Landing Zone)
    hazard_rgb[warn] = [250, 204, 21]     # Amber Yellow (Moderate Slope)
    hazard_rgb[danger] = [239, 68, 68]    # Crimson Red (Crater Rim / Boulder Hazard)
    Image.fromarray(hazard_rgb).save(os.path.join(OUT_DIR, "mars_hazard.png"))

    # Generate Surface Photo Texture from NASA Orthoimage (or realistic Martian shaded relief)
    print("[3/4] NASA Orthoimage surface texture generate ho raha hai...")
    surface_saved = False
    if ortho_path:
        try:
            with rasterio.open(ortho_path) as osrc:
                oh, ow = osrc.height, osrc.width
                or0 = int((best_r / h) * oh)
                oc0 = int((best_c / w) * ow)
                or1 = min(oh, or0 + int((GRID / h) * oh))
                oc1 = min(ow, oc0 + int((GRID / w) * ow))
                win = rasterio.windows.Window(oc0, or0, max(16, oc1 - oc0), max(16, or1 - or0))

                if osrc.count >= 3:
                    r = normalize_band(osrc.read(1, window=win))
                    g = normalize_band(osrc.read(2, window=win))
                    b = normalize_band(osrc.read(3, window=win))
                    rgb = np.dstack([r, g, b])
                else:
                    gray = normalize_band(osrc.read(1, window=win)).astype(np.float32)
                    r = np.clip(gray * 1.18 + 24, 0, 255).astype(np.uint8)
                    g = np.clip(gray * 0.82 + 12, 0, 255).astype(np.uint8)
                    b = np.clip(gray * 0.58 + 6, 0, 255).astype(np.uint8)
                    rgb = np.dstack([r, g, b])

                img = Image.fromarray(rgb).resize((1024, 1024), Image.Resampling.BICUBIC)
                img.save(os.path.join(OUT_DIR, "mars_surface.png"))
                surface_saved = True
        except Exception as e:
            print(f"Orthoimage warning ({e}), shaded Mars texture bana rahe hain...")

    if not surface_saved:
        norm_h = (elev - elev.min()) / max(elev.max() - elev.min(), 1e-6)
        shade = np.clip(1.0 - slope_deg / 35.0, 0.35, 1.0)
        base = (norm_h * 140 + 70) * shade
        rgb = np.dstack([
            np.clip(base * 1.25, 0, 255).astype(np.uint8),
            np.clip(base * 0.78, 0, 255).astype(np.uint8),
            np.clip(base * 0.52, 0, 255).astype(np.uint8),
        ])
        Image.fromarray(rgb).resize((1024, 1024), Image.Resampling.BICUBIC).save(
            os.path.join(OUT_DIR, "mars_surface.png")
        )

    # Save structured terrain JSON for Backend Physics & Frontend 3D Mesh
    print("[4/4] 3D Terrain Mesh JSON save ho raha hai...")
    terrain_payload = {
        "site_name": "Jezero Crater — Octavia E. Butler Landing Sector (NASA HiRISE)",
        "coordinates": {"lat": 17.620, "lon": 78.495},
        "grid_size": GRID,
        "pixel_size_m": round(float(pixel_size), 3),
        "span_m": round(float(GRID * pixel_size), 2),
        "min_elevation_m": 0.0,
        "max_elevation_m": round(float(elev.max()), 2),
        "elevations": np.round(elev, 2).tolist(),
        "slopes": np.round(slope_deg, 2).tolist(),
        "safety": np.round(safety_score, 1).tolist(),
    }

    with open(os.path.join(OUT_DIR, "mars_terrain.json"), "w") as f:
        json.dump(terrain_payload, f)

    print("SUCCESS! Teeno NASA 3D terrain files frontend/assets/ mein ban gayi hain!")


if __name__ == "__main__":
    process_terrain()