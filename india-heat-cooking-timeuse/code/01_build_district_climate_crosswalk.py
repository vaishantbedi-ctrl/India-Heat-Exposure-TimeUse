"""
01_build_district_climate_crosswalk.py
--------------------------------------
Constructs a clean district-level climate & infrastructure panel from
Development Data Lab's SHRUG v2.1 (Census 2011 District Shapefile DBF,
Town Directory climate variables, and Village Directory rural controls),
and builds the exact crosswalk mapping MoSPI TUS 2024 (state, district)
codes to Census 2011 district IDs (pc11_d_id), including post-2011
Telangana (State 36 -> AP) and Ladakh (State 37 -> J&K) mappings.
"""

from pathlib import Path
import struct
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)


def read_dbf(path):
    """Lightweight pure-Python DBF reader (zero external GIS dependencies)."""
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
                val = raw_row[pos:pos + flen].decode("latin1", errors="ignore").strip()
                pos += flen
                row[name] = val
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    print("Loading SHRUG Census 2011 district shapefile DBF and climate tables...")
    dbf = read_dbf(RAW / "shrug-pc11dist-poly-shp" / "district.dbf")
    dbf["pc11_state_id"] = dbf["pc11_s_id"].astype(int)
    dbf["pc11_district_id"] = dbf["pc11_d_id"].astype(int)
    dbf = dbf.sort_values(["pc11_state_id", "pc11_district_id"]).reset_index(drop=True)
    dbf["within_state_rank"] = dbf.groupby("pc11_state_id").cumcount() + 1

    # Load SHRUG Town Directory (climate: max_temp, min_temp, avg_rain)
    td = pd.read_csv(RAW / "shrug-td11-csv" / "pc11_td_clean_pc11dist.csv")
    td_keep = td[["pc11_state_id", "pc11_district_id", "pc11_td_max_temp",
                  "pc11_td_min_temp", "pc11_td_avg_rain", "pc11_td_area"]].copy()

    # Load SHRUG Village Directory (rural baseline controls: population, irrigation, power)
    vd = pd.read_csv(RAW / "shrug-vd11-csv" / "pc11_vd_clean_pc11dist.csv")
    vd_cols = [c for c in ["pc11_state_id", "pc11_district_id", "pc11_vd_t_p",
                           "pc11_vd_area", "pc11_vd_power_dom", "pc11_vd_tar_road"] if c in vd.columns]
    vd_keep = vd[vd_cols].copy()

    dist = dbf[["pc11_state_id", "pc11_district_id", "within_state_rank", "d_name"]].merge(
        td_keep, on=["pc11_state_id", "pc11_district_id"], how="left"
    ).merge(
        vd_keep, on=["pc11_state_id", "pc11_district_id"], how="left"
    )

    # Sanity-clean extreme implausible temperature typos (keep realistic India range 10-52 C)
    dist.loc[~dist["pc11_td_max_temp"].between(10, 52), "pc11_td_max_temp"] = np.nan
    dist.loc[~dist["pc11_td_min_temp"].between(-35, 35), "pc11_td_min_temp"] = np.nan

    # Impute missing island/rural-only district temperatures with state mean (only ~6 districts)
    state_mean_tmax = dist.groupby("pc11_state_id")["pc11_td_max_temp"].transform("mean")
    dist["max_temp_c"] = dist["pc11_td_max_temp"].fillna(state_mean_tmax)
    dist["min_temp_c"] = dist["pc11_td_min_temp"].fillna(
        dist.groupby("pc11_state_id")["pc11_td_min_temp"].transform("mean")
    )
    dist["avg_rain_mm"] = dist["pc11_td_avg_rain"]

    # Heat exposure indicators:
    # - High-heat district: peak max_temp >= 42 C (IMD severe summer heat threshold in plains)
    # - Standardized continuous heat intensity (mean 0, SD 1 across districts)
    dist["high_heat_dist"] = (dist["max_temp_c"] >= 42.0).astype(int)
    dist["extreme_heat_dist"] = (dist["max_temp_c"] >= 44.0).astype(int)
    dist["z_max_temp"] = (dist["max_temp_c"] - dist["max_temp_c"].mean()) / dist["max_temp_c"].std()

    # Build MoSPI TUS 2024 (tus_state, tus_dist) -> pc11_district_id crosswalk
    # 1. Direct Census 2011 match (all states where state_id == pc11_state_id and dist == within_state_rank)
    xwalk_rows = []
    for _, r in dist.iterrows():
        xwalk_rows.append({
            "tus_state": int(r["pc11_state_id"]),
            "tus_dist": int(r["within_state_rank"]),
            "pc11_state_id": int(r["pc11_state_id"]),
            "pc11_district_id": int(r["pc11_district_id"]),
            "d_name": r["d_name"],
        })

    # 2. Ladakh (MoSPI State 37 -> Census 2011 J&K districts 3=Leh, 4=Kargil)
    jk = dist[dist["pc11_state_id"] == 1].set_index("within_state_rank")
    for tus_d, jk_rank in [(1, 3), (2, 4)]:
        if jk_rank in jk.index:
            r = jk.loc[jk_rank]
            xwalk_rows.append({
                "tus_state": 37,
                "tus_dist": tus_d,
                "pc11_state_id": 1,
                "pc11_district_id": int(r["pc11_district_id"]),
                "d_name": r["d_name"],
            })

    # 3. Telangana (MoSPI State 36 -> Census 2011 Andhra Pradesh Telangana districts 1..10)
    ap = dist[dist["pc11_state_id"] == 28].set_index("within_state_rank")
    for tus_d in range(1, 11):
        if tus_d in ap.index:
            r = ap.loc[tus_d]
            xwalk_rows.append({
                "tus_state": 36,
                "tus_dist": tus_d,
                "pc11_state_id": 28,
                "pc11_district_id": int(r["pc11_district_id"]),
                "d_name": r["d_name"],
            })

    xwalk = pd.DataFrame(xwalk_rows).drop_duplicates(subset=["tus_state", "tus_dist"])
    dist_final = xwalk.merge(
        dist[["pc11_district_id", "max_temp_c", "min_temp_c", "avg_rain_mm",
              "high_heat_dist", "extreme_heat_dist", "z_max_temp"]],
        on="pc11_district_id", how="left"
    )

    dist.to_csv(CLEAN / "shrug_districts_climate.csv", index=False)
    dist_final.to_csv(CLEAN / "tus_to_shrug_district_crosswalk.csv", index=False)
    print(f"  SHRUG districts loaded: {len(dist)} (valid max_temp: {dist['max_temp_c'].notna().sum()})")
    print(f"  Mean district peak max temp: {dist['max_temp_c'].mean():.2f} C "
          f"| High-heat (>=42 C) districts: {dist['high_heat_dist'].sum()} ({100*dist['high_heat_dist'].mean():.1f}%)")
    print(f"  Saved crosswalk -> {CLEAN / 'tus_to_shrug_district_crosswalk.csv'} ({len(dist_final)} entries)")


if __name__ == "__main__":
    main()
