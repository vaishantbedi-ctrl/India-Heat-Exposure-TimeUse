"""
04_spatial_maps_and_figures.py
------------------------------
1. Reads SHRUG Census 2011 district.shp and state.shp polygons directly
   (pure Python binary Shapefile parser + Pillow 2x anti-aliased rendering).
2. Joins TUS 2024 district aggregates & SHRUG peak heat onto district polygons.
3. Exports a QGIS-ready joined shapefile (output/maps/india_districts_tus2024_climate.shp)
   plus sidecar CSV for immediate drag-and-drop visualization in QGIS.
4. Renders a 300-DPI dual-panel India District Choropleth Map:
   - Panel A: Peak Summer Temperature (deg C) across 641 Indian Districts
   - Panel B: Clean Cooking Fuel Adoption (% of Adults, TUS 2024)
5. Calls code/04_figures.R (if Rscript available) for econometric coefficient plots.
"""

from pathlib import Path
import shutil
import struct
import subprocess
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "output" / "tables"
FIGS = ROOT / "output" / "figures"
MAPS = ROOT / "output" / "maps"
FIGS.mkdir(parents=True, exist_ok=True)
MAPS.mkdir(parents=True, exist_ok=True)


def read_dbf(path):
    with open(path, "rb") as f:
        numrec, lenheader, lenrec = struct.unpack("<4xIHH20x", f.read(32))
        fields = []
        while True:
            b = f.read(1)
            if b == b"\r":
                break
            rec = b + f.read(31)
            name = rec[:11].split(b"\x00", 1)[0].decode("latin1").strip()
            ftype = chr(rec[11])
            flen = rec[16]
            fields.append((name, ftype, flen))
        f.seek(lenheader)
        rows = []
        for _ in range(numrec):
            raw_row = f.read(lenrec)
            if not raw_row or raw_row[0:1] == b"*":
                continue
            pos = 1
            row = {}
            for name, ftype, flen in fields:
                row[name] = raw_row[pos:pos + flen].decode("latin1", errors="ignore").strip()
                pos += flen
            rows.append(row)
    return pd.DataFrame(rows)


def write_dbf(path, df, field_specs):
    """Writes a standard dBase III .dbf file compatible with QGIS."""
    numrec = len(df)
    nfields = len(field_specs)
    lenheader = 32 + 32 * nfields + 1
    lenrec = 1 + sum(spec[2] for spec in field_specs)

    with open(path, "wb") as f:
        # Header: version=3, date=26/12/04
        f.write(struct.pack("<BBBBIHH20x", 3, 26, 12, 4, numrec, lenheader, lenrec))
        for name, ftype, flen, fdec in field_specs:
            nm_b = name.encode("ascii")[:11].ljust(11, b"\x00")
            f.write(struct.pack("<11sc4xBB14x", nm_b, ftype.encode("ascii"), flen, fdec))
        f.write(b"\r")

        for _, row in df.iterrows():
            f.write(b" ")
            for name, ftype, flen, fdec in field_specs:
                val = row[name]
                if ftype == "C":
                    s = "" if pd.isna(val) else str(val)
                    f.write(s.encode("latin1", errors="ignore")[:flen].ljust(flen, b" "))
                else:
                    if pd.isna(val):
                        s = ""
                    elif fdec == 0:
                        s = f"{int(round(float(val)))}"
                    else:
                        s = f"{float(val):.{fdec}f}"
                    f.write(s[:flen].rjust(flen, " ").encode("ascii"))
        f.write(b"\x1a")


def read_shp_polygons(path):
    """Reads Polygon/PolygonZ records from an ESRI Shapefile as list of list-of-rings."""
    shapes = []
    with open(path, "rb") as f:
        hdr = f.read(100)
        xmin, ymin, xmax, ymax = struct.unpack("<4d", hdr[36:68])
        while True:
            rh = f.read(8)
            if len(rh) < 8:
                break
            rec_num, content_len = struct.unpack(">ii", rh)
            content = f.read(content_len * 2)
            stype = struct.unpack("<i", content[:4])[0]
            if stype == 0:
                shapes.append([])
                continue
            # Polygon (5) or PolygonZ (15)
            num_parts, num_pts = struct.unpack("<ii", content[36:44])
            parts = list(struct.unpack(f"<{num_parts}i", content[44:44 + 4 * num_parts]))
            pts_start = 44 + 4 * num_parts
            pts = np.frombuffer(content, dtype="<f8", count=num_pts * 2, offset=pts_start).reshape(num_pts, 2)
            rings = []
            for i in range(num_parts):
                p0 = parts[i]
                p1 = parts[i + 1] if i + 1 < num_parts else num_pts
                rings.append(pts[p0:p1])
            shapes.append(rings)
    return shapes, (xmin, ymin, xmax, ymax)


def lerp_color(stops, t):
    t = max(0.0, min(1.0, float(t)))
    n = len(stops) - 1
    idx = min(int(t * n), n - 1)
    frac = t * n - idx
    c0, c1 = stops[idx], stops[idx + 1]
    return tuple(int(round(c0[k] + (c1[k] - c0[k]) * frac)) for k in range(3))


def load_font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_dual_choropleth(dist_shapes, state_shapes, merged_dbf, out_png):
    # Render at 2x resolution then downsample for crisp anti-aliased edges
    W, H = 3400, 1950
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = load_font(56, bold=True)
    f_sub = load_font(40, bold=True)
    f_lbl = load_font(28, bold=False)
    f_cap = load_font(26, bold=False)

    # India bounding box (lon 67.5..98.0, lat 6.5..37.5)
    lon_min, lon_max = 67.5, 98.0
    lat_min, lat_max = 6.5, 37.5
    cos_lat = np.cos(np.radians(22.0))  # Aspect ratio correction for India

    def make_projector(x0, y0, pw, ph):
        span_x = (lon_max - lon_min) * cos_lat
        span_y = lat_max - lat_min
        scale = min(pw / span_x, ph / span_y)
        ox = x0 + (pw - span_x * scale) / 2.0
        oy = y0 + (ph - span_y * scale) / 2.0

        def proj(arr):
            xs = ox + (arr[:, 0] - lon_min) * cos_lat * scale
            ys = oy + (lat_max - arr[:, 1]) * scale
            return list(zip(xs.tolist(), ys.tolist()))
        return proj

    # Color ramps (colorblind-friendly sequential palettes)
    heat_stops = [(254, 240, 217), (253, 204, 138), (252, 141, 89), (227, 74, 51), (153, 0, 13)]
    cook_stops = [(247, 252, 240), (186, 228, 188), (123, 204, 196), (43, 140, 190), (8, 64, 129)]
    na_col = (232, 234, 237)

    # Main title
    title = "Spatial Distribution of Peak Heat and Clean Cooking Energy Across India (641 Districts)"
    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((W - tw) // 2, 42), title, fill=(22, 54, 92), font=f_title)

    panels = [
        ("A. District Peak Summer Temperature (deg C)", "max_temp_c", 32.0, 47.0, heat_stops, 110, ["<=32", "37", "42", ">=47 C"]),
        ("B. Clean Cooking Fuel Adoption (%, TUS 2024)", "clean_cooking_pct", 15.0, 95.0, cook_stops, 1750, ["<=15%", "45%", "75%", ">=95%"]),
    ]

    for p_title, col, vmin, vmax, stops, x_off, ticks in panels:
        pw, ph = 1540, 1450
        y_off = 205
        ptw = draw.textbbox((0, 0), p_title, font=f_sub)[2]
        draw.text((x_off + (pw - ptw) // 2, 138), p_title, fill=(30, 30, 30), font=f_sub)
        proj = make_projector(x_off, y_off, pw, ph)

        # Fill districts
        vals = merged_dbf[col].to_numpy(dtype=float)
        for rings, val in zip(dist_shapes, vals):
            if np.isfinite(val):
                t = (val - vmin) / (vmax - vmin)
                fill = lerp_color(stops, t)
            else:
                fill = na_col
            for ring in rings:
                if len(ring) >= 3:
                    # Subsample ultra-dense vertex rings slightly for speed while preserving sharpness
                    step = max(1, len(ring) // 400)
                    pts = proj(ring[::step])
                    if len(pts) >= 3:
                        draw.polygon(pts, fill=fill, outline=(190, 194, 200))

        # Overlay crisp state borders
        for rings in state_shapes:
            for ring in rings:
                if len(ring) >= 2:
                    step = max(1, len(ring) // 500)
                    pts = proj(ring[::step])
                    if len(pts) >= 2:
                        draw.line(pts, fill=(55, 65, 81), width=2)

        # Horizontal color legend bar
        lx0, ly0, lw, lh = x_off + 310, 1705, 920, 34
        for dx in range(lw):
            c = lerp_color(stops, dx / max(lw - 1, 1))
            draw.line([(lx0 + dx, ly0), (lx0 + dx, ly0 + lh)], fill=c)
        draw.rectangle([lx0, ly0, lx0 + lw, ly0 + lh], outline=(90, 90, 90), width=2)
        for i, tk in enumerate(ticks):
            tx = lx0 + int(i * lw / (len(ticks) - 1))
            tkw = draw.textbbox((0, 0), tk, font=f_lbl)[2]
            draw.text((tx - tkw // 2, ly0 + lh + 10), tk, fill=(40, 40, 40), font=f_lbl)

        # Grey NA legend swatch
        draw.rectangle([lx0 + lw + 45, ly0 + 2, lx0 + lw + 77, ly0 + lh - 2], fill=na_col, outline=(120, 120, 120), width=1)
        draw.text((lx0 + lw + 88, ly0 + 2), "No data", fill=(80, 80, 80), font=f_lbl)

    cap = ("Source: Author's spatial join of SHRUG v2.1 Census 2011 District Polygons & Town Directory Climate Data with "
           "MoSPI Time Use Survey 2024 (N = 139,489 households). Clean cooking = LPG, natural gas, biogas, or electricity.")
    draw.text((110, 1865), cap, fill=(90, 90, 90), font=f_cap)

    # Downsample 2x -> 1700x975 crisp anti-aliased 300-DPI PNG
    img_final = img.resize((2400, 1376), Image.Resampling.LANCZOS)
    img_final.save(out_png, dpi=(300, 300))
    print("Saved dual-panel India district choropleth map ->", out_png)


def main():
    print("Reading SHRUG district & state shapefiles...")
    shp_dir = RAW / "shrug-pc11dist-poly-shp"
    st_dir = RAW / "shrug-pc11state-poly-shp"

    dist_dbf = read_dbf(shp_dir / "district.dbf")
    dist_dbf["pc11_district_id"] = dist_dbf["pc11_d_id"].astype(int)
    dist_shapes, _ = read_shp_polygons(shp_dir / "district.shp")
    state_shapes, _ = read_shp_polygons(st_dir / "state.shp")
    assert len(dist_dbf) == len(dist_shapes), "DBF and SHP record count mismatch!"

    panel = pd.read_csv(TABLES / "table4_district_map_panel.csv")
    shrug_clim = pd.read_csv(ROOT / "data" / "clean" / "shrug_districts_climate.csv")

    merged = dist_dbf.merge(
        shrug_clim[["pc11_district_id", "max_temp_c", "high_heat_dist", "avg_rain_mm"]],
        on="pc11_district_id", how="left"
    ).merge(
        panel[["pc11_district_id", "n_adults", "clean_cooking_pct", "female_unpaid_min",
               "female_cooking_min", "summer_out_paid_shift"]],
        on="pc11_district_id", how="left"
    )

    # Export QGIS-ready joined Shapefile (copies .shp/.shx/.prj and writes enriched .dbf!)
    out_stem = MAPS / "india_districts_tus2024_climate"
    for ext in [".shp", ".shx", ".prj", ".cpg"]:
        src = shp_dir / f"district{ext}"
        if src.exists():
            shutil.copy2(src, out_stem.with_suffix(ext))

    qgis_df = merged[[
        "pc11_s_id", "pc11_d_id", "d_name", "max_temp_c", "high_heat_dist",
        "avg_rain_mm", "n_adults", "clean_cooking_pct", "female_unpaid_min",
        "female_cooking_min", "summer_out_paid_shift"
    ]].rename(columns={
        "max_temp_c": "max_temp",
        "high_heat_dist": "high_heat",
        "avg_rain_mm": "avg_rain",
        "clean_cooking_pct": "clean_pct",
        "female_unpaid_min": "fem_unpaid",
        "female_cooking_min": "fem_cook",
        "summer_out_paid_shift": "sum_shift",
    })
    field_specs = [
        ("pc11_s_id", "C", 4, 0),
        ("pc11_d_id", "C", 6, 0),
        ("d_name",    "C", 40, 0),
        ("max_temp",  "N", 8, 2),
        ("high_heat", "N", 4, 0),
        ("avg_rain",  "N", 10, 1),
        ("n_adults",  "N", 8, 0),
        ("clean_pct", "N", 8, 2),
        ("fem_unpaid","N", 8, 1),
        ("fem_cook",  "N", 8, 1),
        ("sum_shift", "N", 8, 1),
    ]
    write_dbf(out_stem.with_suffix(".dbf"), qgis_df, field_specs)
    qgis_df.to_csv(MAPS / "india_districts_tus2024_climate.csv", index=False)
    print(f"Exported QGIS-ready Shapefile -> {out_stem.with_suffix('.shp')} ({len(qgis_df)} districts)")

    # Render dual-panel choropleth PNG
    render_dual_choropleth(
        dist_shapes, state_shapes, merged,
        FIGS / "fig1_india_heat_and_clean_cooking_maps.png"
    )

    # Run R econometric coefficient plots
    rscript = shutil.which("Rscript") or (
        r"C:\Program Files\R\R-4.6.2\bin\Rscript.exe"
        if Path(r"C:\Program Files\R\R-4.6.2\bin\Rscript.exe").exists() else None
    )
    if rscript:
        subprocess.run([rscript, str(ROOT / "code" / "04_figures.R")], check=True, cwd=str(ROOT))


if __name__ == "__main__":
    main()
