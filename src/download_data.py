"""
Phase 2 — Data Download Script
Downloads NYC PLUTO dataset directly from NYC Open Data API.
Run this once to save the raw data locally.
"""

import requests
import pandas as pd
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DIR / "pluto_raw.csv"

# ── NYC Open Data — PLUTO dataset (Socrata API) ────────────────────────────────
# Dataset: Primary Land Use Tax Lot Output (PLUTO)
# We pull the most useful columns only to keep file size manageable.

API_URL = "https://data.cityofnewyork.us/resource/64uk-42ks.csv"

COLUMNS = [
    "borough",
    "block",
    "lot",
    "zipcode",
    "address",
    "landuse",
    "yearbuilt",
    "numfloors",
    "unitstotal",
    "lotarea",
    "bldgarea",
    "comarea",
    "resarea",
    "officearea",
    "retailarea",
    "lotfront",
    "lotdepth",
    "bldgfront",
    "bldgdepth",
    "assessland",
    "assesstot",
    "exempttot",
    "zonedist1",
    "bldgclass",
    "latitude",
    "longitude",
]

LIMIT = 300000  # 300,000 rows — large enough for robust modelling


def download_pluto():
    print("=" * 60)
    print("NYC PLUTO Dataset Downloader")
    print("=" * 60)

    if OUTPUT_FILE.exists():
        size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)
        print(f"\nFile already exists: {OUTPUT_FILE}")
        print(f"Size: {size_mb:.1f} MB")
        print("Delete it manually if you want to re-download.")
        return

    print(f"\nDownloading up to {LIMIT:,} records from NYC Open Data...")
    print("This may take 1-3 minutes depending on your internet speed.\n")

    params = {
        "$select": ",".join(COLUMNS),
        "$limit": LIMIT,
        "$where": "numfloors > 0 AND bldgarea > 0 AND yearbuilt > 1800",
        "$order": "numfloors DESC",  # tall buildings first
    }

    try:
        response = requests.get(API_URL, params=params, timeout=120)
        response.raise_for_status()

        # Save raw CSV
        with open(OUTPUT_FILE, "wb") as f:
            f.write(response.content)

        # Quick check
        df = pd.read_csv(OUTPUT_FILE)
        size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)

        print(f"Download complete!")
        print(f"  Rows    : {len(df):,}")
        print(f"  Columns : {len(df.columns)}")
        print(f"  Size    : {size_mb:.1f} MB")
        print(f"  Saved to: {OUTPUT_FILE}")

    except requests.exceptions.Timeout:
        print("ERROR: Request timed out. Check your internet connection and retry.")
    except requests.exceptions.RequestException as e:
        print(f"ERROR: {e}")


if __name__ == "__main__":
    download_pluto()
