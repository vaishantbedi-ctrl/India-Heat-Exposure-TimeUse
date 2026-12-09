"""
00_master.py
------------
Push-button master script for:
  "Extreme Heat, Clean Cooking Energy, and Gendered Time Allocation in India:
   Evidence from the 2024 Time Use Survey and District Climate Data"

Runs the entire empirical and spatial pipeline end-to-end using relative paths:
  1. 01_build_district_climate_crosswalk.py -> SHRUG Census 2011 district climate & crosswalk
  2. 02_stream_clean_tus2024.py             -> Streams 10.21M TUS 2024 diary rows & merges HH/climate
  3. 03_tables_and_regressions.py           -> Summary stats, Seasonal Heat DiD, Clean Cooking FE WLS
  4. 04_spatial_maps_and_figures.py         -> District choropleth maps, QGIS shapefile export, coef plots
"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"


def run_step(script_name, label):
    print(f"\n{'=' * 72}\nRUNNING: {label}\n{'=' * 72}")
    subprocess.run([sys.executable, str(CODE / script_name)], check=True, cwd=str(ROOT))


def main():
    run_step("01_build_district_climate_crosswalk.py", "Step 1: SHRUG District Climate & Crosswalk")
    run_step("02_stream_clean_tus2024.py",             "Step 2: Stream & Clean 10.21M TUS 2024 Episodes")
    run_step("03_tables_and_regressions.py",           "Step 3: Summary Stats, Heat DiD & Clean Cooking FE")
    run_step("04_spatial_maps_and_figures.py",         "Step 4: India District Maps, QGIS Export & Charts")
    print("\nFull Project 2 pipeline completed cleanly.")


if __name__ == "__main__":
    main()
