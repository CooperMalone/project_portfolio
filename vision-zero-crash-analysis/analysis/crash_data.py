"""Shared crash-data loading, KSI filtering, HRN scoring, and location helpers."""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
DATA_PATH = ROOT / "2025CrashData.xlsx"

LAT_RANGE = (40.6, 41.0)
LON_RANGE = (-96.95, -96.45)
ALL_ALLEYS = 2  # LOCKEY 2 ("ALLEY & ALL") pools citywide alley crashes

ROAD_CLASS_PTS = {0: 0, 33: 0, 2: 1, 22: 1, 23: 1, 1: 2, 12: 2, 13: 2, 11: 3, 4: 3}
CONTROL_PTS = {
    # segments (lane configuration)
    11: 2, 12: 2, 15: 2, 17: 2, 18: 2, 22: 1, 23: 1, 25: 0, 35: 0,
    # intersections (traffic control)
    1: 2, 2: 1, 3: 1, 4: 1, 5: 0,
}
TIERS = ["High", "Moderate", "Low"]


def adt_pts(adt):
    """Return 0-3 High Risk Network points for average daily traffic (ADT)."""
    return 3 if adt >= 30000 else 2 if adt >= 15000 else 1 if adt >= 5000 else 0


def tier(score):
    """Map an integer 0-8 High Risk Network score to High / Moderate / Low."""
    return "High" if score >= 6 else "Moderate" if score >= 3 else "Low"


def nice(name):
    """Title-case uppercase street and location names cleanly for display."""
    if not isinstance(name, str):
        return "Unnamed location"
    words = re.sub(r"[\w'-]+", lambda w: w[0].capitalize(), name)
    return words.replace(" To ", " to ")


def load_crashes(path=DATA_PATH):
    """Load the raw Excel crash workbook and add `CASE`, `fatal`, and `ksi` columns."""
    df = pd.read_excel(path)
    df["CASE"] = range(1, len(df) + 1)
    df["fatal"] = df["# of Fatalities (1)"] > 0
    df["ksi"] = df["fatal"] | (df["# of Suspected Serious Injuries (2)"] > 0)
    return df


def load_ksi(path=DATA_PATH):
    """Load the crash workbook and return only KSI (fatal or serious injury) rows."""
    df = load_crashes(path)
    return df[df["ksi"]].copy()


def load_mapped_crashes(path=DATA_PATH):
    """Load crashes with cleaned coordinates, location names, and HRN scores.

    Returns (all_crashes, mapped_crashes_in_lincoln).
    """
    df = load_crashes(path)
    lat = pd.to_numeric(df["Latitude"], errors="coerce")
    lon = pd.to_numeric(df["Longitude"], errors="coerce")
    swapped = lat < 0
    df["lat"] = lat.where(~swapped, lon)
    df["lon"] = lon.where(~swapped, lat)

    on_street = df["On Street (Name)"].fillna("").astype(str).str.strip()
    at_street = df["At Street"].fillna("").astype(str).str.strip()
    between_street = df["Between Street \n(if midblock)"].fillna("").astype(str).str.strip()
    midblock = df["Between Street \n(if midblock)"].notna()

    df["segment"] = midblock
    df["location"] = on_street + " & " + at_street
    df.loc[midblock, "location"] = on_street + " (" + at_street + " to " + between_street + ")"

    df["hrn_score"] = (
        df["Road Classification Code"].map(ROAD_CLASS_PTS).fillna(0)
        + df["ADT"].map(adt_pts)
        + df["Lockey Traffic Control Code"].map(CONTROL_PTS).fillna(0)
    ).astype(int)
    df["hrn_tier"] = df["hrn_score"].map(tier)

    in_lincoln = df["lat"].between(*LAT_RANGE) & df["lon"].between(*LON_RANGE)
    print(
        f"Crashes: {len(df)}, mapped: {in_lincoln.sum()} "
        f"({swapped.sum()} lat/lon swaps fixed, {(~in_lincoln).sum()} dropped)"
    )
    return df, df[in_lincoln].copy()


def location_counts(m):
    """Aggregate mapped crashes by LOCKEY (excluding pooled citywide alley LOCKEY 2)."""
    return (
        m[m["LOCKEY"] != ALL_ALLEYS].groupby("LOCKEY")
        .agg(
            location=("location", "first"),
            lat=("lat", "median"),
            lon=("lon", "median"),
            crashes=("ksi", "size"),
            ksi=("ksi", "sum"),
            segment=("segment", "first"),
            adt=("ADT", "first"),
            hrn_score=("hrn_score", "first"),
            hrn_tier=("hrn_tier", "first"),
        )
        .sort_values("crashes", ascending=False)
    )
