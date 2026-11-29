"""Maps of 2025 crash locations, in the spirit of the KSI and High Injury
Network maps in the Safe Streets Lincoln Vision Zero Action Plan.

Outputs (in figures/):
  ksi_map.png             every crash as a faint dot, KSI crashes on top
                          (fatal vs. serious injury)
  crash_hotspots.png      crash count per location (LOCKEY), top 10 labeled
  crashes_by_street.png   top 15 streets by crash count, with KSI count
  crashes_by_street.csv   the table behind that chart
  top_25_locations.csv    the 25 locations (LOCKEYs) with the most crashes
  crash_map.html          interactive Vision Zero explorer (built from
                          analysis/crash_map_template.html):
                          - layers: adjustable crash heat map, KSI markers
                            (fatal on top, details on click), Top 25 locations,
                            High Risk Network tiers (Canvas), and individual
                            crash dots (Canvas, details on click)
                          - light / dark theme and 5 basemaps (CARTO Positron,
                            Dark Matter, Voyager, Esri Light Gray, Satellite)
                          - filters by date (quarter, month, week, day, custom
                            range, weekday/weekend/day-of-week), severity, mode,
                            light, time of day, weather, and HRN tier, plus
                            quick presets and live cross-filtered counts
                          - Top 25 tab ranked by filtered crash count or by
                            full-year Empirical Bayes excess above traffic-
                            adjusted expectation (from adt_rates.py)
                          - live Charts tab (monthly, day-of-week, time of day,
                            HRN share) with click-to-filter
                          - fuzzy location search, filtered CSV export,
                            Google Street View links, and keyboard shortcuts

Coordinates: about 2% are blank, two Latitude cells hold case numbers, and a
few rows have Latitude and Longitude swapped. Swapped pairs are fixed, then
anything outside the Lincoln area is dropped.

LOCKEY 2 ("ALLEY & ALL") pools alley crashes from all over the city, so it
is left out of the location ranking (its crashes still appear as points).

Run from the repo root:
    uv run --with pandas --with openpyxl --with matplotlib --with contextily --with scipy python analysis/crash_map.py
"""

import json
import re
from pathlib import Path

import contextily as cx
import matplotlib.pyplot as plt
import pandas as pd

from adt_rates import traffic_adjusted
from high_risk_network import CONTROL_PTS, ROAD_CLASS_PTS, TIERS, adt_pts, tier
from ksi_by_gender_mode import MODE_ORDER, mode_and_gender
from ksi_share_by_mode import CITY_PCT

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
TEMPLATE = Path(__file__).resolve().parent / "crash_map_template.html"

LAT_RANGE = (40.6, 41.0)
LON_RANGE = (-96.95, -96.45)
BASEMAP = cx.providers.Esri.WorldGrayCanvas
ALL_ALLEYS = 2
GRAY, SERIOUS, FATAL = "#a3a29d", "#eb6834", "#7a1c0c"
INK, MUTED = "#0b0b0b", "#52514e"
LABEL_ALL_ZOOM = 13  # below this zoom, only ranks 1-10 are labeled
TIER_INDEX = {"Low": 0, "Moderate": 1, "High": 2}
# The text column is blank in 489 rows, so names come from the code.
ROAD_CLASS_NAMES = {
    0: "Local", 1: "Major", 2: "Collector", 4: "Expressway", 11: "Major/Major",
    12: "Major/Collector", 13: "Major/Local", 22: "Collector/Collector",
    23: "Collector/Local", 33: "Local/Local",
}


def nice(name):
    if not isinstance(name, str):
        return "Unnamed location"
    words = re.sub(r"[\w'-]+", lambda w: w[0].capitalize(), name)
    return words.replace(" To ", " to ")


def clean_desc(value, fallback="Unknown"):
    """Format uppercase spreadsheet condition labels cleanly for popups."""
    if pd.isna(value):
        return fallback
    text = re.sub(r"\s*,\s*", ", ", str(value).strip())
    return text.capitalize() if text else fallback


def load():
    df = pd.read_excel(ROOT / "2025CrashData.xlsx")
    df["CASE"] = range(1, len(df) + 1)
    lat = pd.to_numeric(df["Latitude"], errors="coerce")
    lon = pd.to_numeric(df["Longitude"], errors="coerce")
    swapped = lat < 0
    df["lat"] = lat.where(~swapped, lon)
    df["lon"] = lon.where(~swapped, lat)
    df["fatal"] = df["# of Fatalities (1)"] > 0
    df["ksi"] = df["fatal"] | (df["# of Suspected Serious Injuries (2)"] > 0)
    df["location"] = df["On Street (Name)"].str.strip() + " & " + df["At Street"].astype(str).str.strip()
    midblock = df["Between Street \n(if midblock)"].notna()
    df["segment"] = midblock
    # High Risk Network score, as in high_risk_network.py (constant per LOCKEY).
    df["hrn_score"] = (
        df["Road Classification Code"].map(ROAD_CLASS_PTS).fillna(0)
        + df["ADT"].map(adt_pts)
        + df["Lockey Traffic Control Code"].map(CONTROL_PTS).fillna(0)
    ).astype(int)
    df["hrn_tier"] = df["hrn_score"].map(tier)
    df.loc[midblock, "location"] = (
        df["On Street (Name)"].str.strip() + " (" + df["At Street"].astype(str).str.strip()
        + " to " + df["Between Street \n(if midblock)"].astype(str).str.strip() + ")"
    )
    in_lincoln = df["lat"].between(*LAT_RANGE) & df["lon"].between(*LON_RANGE)
    print(f"Crashes: {len(df)}, mapped: {in_lincoln.sum()} "
          f"({swapped.sum()} lat/lon swaps fixed, {(~in_lincoln).sum()} dropped)")
    return df, df[in_lincoln].copy()


def style(ax, title, note):
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.figure.text(0.01, 0.01, note, fontsize=6.5, color=MUTED)


def add_basemap(ax):
    cx.add_basemap(ax, crs="EPSG:4326", source=BASEMAP, attribution_size=5)


def ksi_map(m):
    ksi = m[m["ksi"]]
    fig, ax = plt.subplots(figsize=(8, 8), dpi=200)
    ax.scatter(m["lon"], m["lat"], s=2, color=GRAY, alpha=0.35, linewidths=0,
               label=f"All crashes (n={len(m):,})")
    ax.scatter(ksi.loc[~ksi["fatal"], "lon"], ksi.loc[~ksi["fatal"], "lat"], s=30,
               color=SERIOUS, edgecolors="white", linewidths=0.8,
               label=f"Serious injury (n={(~ksi['fatal']).sum()})")
    ax.scatter(ksi.loc[ksi["fatal"], "lon"], ksi.loc[ksi["fatal"], "lat"], s=60, marker="D",
               color=FATAL, edgecolors="white", linewidths=0.8,
               label=f"Fatal (n={ksi['fatal'].sum()})")
    add_basemap(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none",
              fontsize=8, markerscale=1.2)
    style(ax, "Where fatal and serious injury (KSI) crashes happened in Lincoln, 2025",
          "KSI = at least one fatality or suspected serious injury. Basemap: Esri World Gray Canvas.")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "ksi_map.png", facecolor="white")
    plt.close(fig)


def location_counts(m):
    return (
        m[m["LOCKEY"] != ALL_ALLEYS].groupby("LOCKEY")
        .agg(location=("location", "first"), lat=("lat", "median"), lon=("lon", "median"),
             crashes=("ksi", "size"), ksi=("ksi", "sum"), segment=("segment", "first"),
             adt=("ADT", "first"), hrn_score=("hrn_score", "first"), hrn_tier=("hrn_tier", "first"))
        .sort_values("crashes", ascending=False)
    )


def top_locations_csv(locs):
    top = locs.head(25).reset_index()
    pd.DataFrame({
        "rank": range(1, len(top) + 1),
        "location": top["location"].map(nice),
        "type": top["segment"].map({True: "Road segment", False: "Intersection"}),
        "crashes": top["crashes"],
        "ksi_crashes": top["ksi"],
        "adt": top["adt"].astype("Int64"),
        "hrn_tier": top["hrn_tier"],
        "hrn_score": top["hrn_score"],
        "lockey": top["LOCKEY"],
        "lat": top["lat"].round(5),
        "lon": top["lon"].round(5),
    }).to_csv(FIG / "top_25_locations.csv", index=False)


def hotspot_map(locs):
    fig, ax = plt.subplots(figsize=(8, 8), dpi=200)
    ax.scatter(locs["lon"], locs["lat"], s=locs["crashes"] * 4, color="#2a78d6",
               alpha=0.45, edgecolors="white", linewidths=0.5)
    top = locs.head(10)
    for rank, (_, r) in enumerate(top.iterrows(), 1):
        ax.annotate(str(rank), (r["lon"], r["lat"]), fontsize=7, fontweight="bold",
                    color=INK, ha="center", va="center")
    add_basemap(ax)
    for s in (5, 20, 50):
        ax.scatter([], [], s=s * 4, color="#2a78d6", alpha=0.45, label=f"{s} crashes")
    key = "\n".join(f"{i}. {nice(r['location'])} ({r['crashes']})"
                    for i, (_, r) in enumerate(top.iterrows(), 1))
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none",
              fontsize=7, labelspacing=1.4, borderpad=1)
    ax.text(0.99, 0.01, key, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
            color=INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))
    style(ax, "Crash hotspots in Lincoln, 2025: crashes per intersection or segment",
          "Circle area is proportional to the number of crashes at each location (LOCKEY). "
          "Basemap: Esri World Gray Canvas.")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "crash_hotspots.png", facecolor="white")
    plt.close(fig)


def street_chart(df):
    streets = (
        df.assign(street=df["On Street (Name)"].str.strip())
        .groupby("street").agg(crashes=("ksi", "size"), ksi=("ksi", "sum"))
        .sort_values("crashes", ascending=False).head(15)
    )
    streets.to_csv(FIG / "crashes_by_street.csv")

    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    y = range(len(streets))
    bars = ax.barh(y, streets["crashes"], height=0.7, color="#2a78d6")
    ax.bar_label(bars, labels=[f"{c}  ({k} KSI)" if k else str(c)
                               for c, k in zip(streets["crashes"], streets["ksi"])],
                 padding=3, fontsize=8, color=MUTED)
    ax.set_yticks(list(y), [nice(s) for s in streets.index])
    ax.invert_yaxis()
    ax.set_xlabel("Number of crashes", color=MUTED)
    ax.set_xlim(0, streets["crashes"].max() * 1.2)
    ax.set_title("Streets with the most crashes in Lincoln, 2025", loc="left", fontsize=11, color=INK)
    ax.xaxis.grid(True, color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0)
    fig.text(0.01, 0.01, "Street = the 'On Street' of the crash location, so a crash at an "
             "intersection counts toward one street only. KSI = fatal or suspected serious injury.",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "crashes_by_street.png", facecolor="white")
    plt.close(fig)
    return streets


# Categories for the interactive map filters. Each crash carries an index into these lists.
SEVERITY = ["Fatal or serious (KSI)", "Minor or possible injury", "No injury reported"]
LIGHT_NAMES = {1: "Daylight", 2: "Dawn or dusk", 3: "Dark, street lit", 4: "Dark, unlit"}
LIGHT_ORDER = [*LIGHT_NAMES.values(), "Unknown"]
TIME_BINS = [(0, 6, "12–6 am"), (6, 9, "6–9 am (rush)"), (9, 15, "9 am–3 pm"),
             (15, 19, "3–7 pm (rush)"), (19, 24, "7 pm–12 am")]
TIME_ORDER = [label for *_, label in TIME_BINS] + ["Unknown"]
WEATHER_ORDER = ["Clear", "Cloudy", "Rain", "Snow / Ice", "Fog / Wind / Other", "Unknown"]
WEATHER_MAP = {
    3: 0,                              # Clear
    4: 1,                              # Cloudy
    7: 2,                              # Rain
    2: 3, 6: 3, 9: 3, 10: 3,           # Blowing snow, Freezing rain/drizzle, Sleet/hail, Snow
    1: 4, 5: 4, 8: 4, 98: 4,           # Blowing sand, Fog/smog/smoke, Severe crosswinds, Other
}
HRN_FILTER_OPTIONS = ["Low risk (0–2)", "Moderate risk (3–5)", "High risk (6–8)", "Unscored / Alley"]

# Row layout of CRASHES sent to the browser:
#   [lat, lon, mode, day, place, LOCKEY, KSI 0/1, severity, light, time, hrn_tier, weather, case_no, street_i]
GROUPS = [
    dict(id="severity", title="Severity", field=7, options=SEVERITY),
    dict(id="mode", title="Mode", field=2, options=MODE_ORDER),
    dict(id="light", title="Light", field=8, options=LIGHT_ORDER),
    dict(id="time", title="Time of day", field=9, options=TIME_ORDER),
    dict(id="weather", title="Weather", field=11, options=WEATHER_ORDER),
    dict(id="hrn", title="High Risk Network Tier", field=10, options=HRN_FILTER_OPTIONS),
]


def severity_index(m):
    """0 KSI, 1 minor or possible injury only, 2 no injury reported."""
    minor = m[["# of Suspected Minor Injuries (3)", "# of Possible Injuries (4)"]].fillna(0).sum(axis=1)
    return (minor > 0).map({True: 1, False: 2}).where(~m["ksi"], 0)


def time_index(t):
    if pd.isna(t) or t == 9999:
        return len(TIME_BINS)
    hour = int(t) // 100
    return next((i for i, (lo, hi, _) in enumerate(TIME_BINS) if lo <= hour < hi), len(TIME_BINS))


def compact_json(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def fill_template(template, **values):
    """Replace __NAME__ tokens, so JavaScript needs no doubled braces."""
    for name, value in values.items():
        template = template.replace(f"__{name}__", value)
    return template


def ksi_records(m):
    """Build KSI popup/marker rows, sorted with Serious first and Fatal last (on top)."""
    ksi = m[m["ksi"]].sort_values(["fatal", "LPD Date", "CASE"])
    rows = []
    for _, r in ksi.iterrows():
        date = pd.to_datetime(r["LPD Date"]).strftime("%b %d, %Y")
        t = int(r["Time of Accident"]) if pd.notna(r["Time of Accident"]) else 9999
        time_str = "time unknown" if t == 9999 else f"{t // 100:02d}:{t % 100:02d}"
        ped_action = (
            clean_desc(r["Ped Accident Type Desc"], "")
            if r["mode"] == "Pedestrian" and pd.notna(r["Ped Accident Type Desc"])
            else ""
        )
        road = ROAD_CLASS_NAMES.get(r["Road Classification Code"], "Unknown")
        hrn_text = (
            "Unscored (alley)"
            if r["LOCKEY"] == ALL_ALLEYS
            else f"{r['hrn_tier']} (score {int(r['hrn_score'])}/8)"
        )
        rows.append([
            round(float(r["lat"]), 6),
            round(float(r["lon"]), 6),
            1 if r["fatal"] else 0,
            int(r["mode_i"]),
            r["day"],
            int(r["light_i"]),
            int(r["time_i"]),
            nice(r["location"]),
            f"{date}, {time_str}",
            clean_desc(r["Type of Accident"], ""),
            ped_action,
            clean_desc(r["Light Condition"]),
            clean_desc(r["Weather Condition"]),
            road,
            hrn_text,
            str(int(r["CASE"])),
            int(r["hrn_i"]),
            int(r["weather_i"]),
            int(r["street_i"]),
        ])
    return rows


def interactive_map(m, locs, n_total):
    year = int(pd.to_datetime(m["LPD Date"]).dt.year.mode()[0])
    adj, _ = traffic_adjusted(m, locs)

    # Index street names ("On Street") so crashes carry a tiny integer street_i.
    # Index 0 is reserved for blank / Alley so alleys stay out of Top Streets.
    raw_street = m["On Street (Name)"].fillna("").astype(str).str.strip().map(nice)
    raw_street = raw_street.where((m["LOCKEY"] != ALL_ALLEYS) & (raw_street != "Alley") & (raw_street != ""), "")
    street_list = [""] + raw_street[raw_street != ""].value_counts().index.tolist()
    street_to_i = {s: i for i, s in enumerate(street_list)}

    mode = m.apply(lambda row: mode_and_gender(row)[0], axis=1)
    m = m.assign(
        mode=mode,
        mode_i=mode.map(MODE_ORDER.index),
        day=pd.to_datetime(m["LPD Date"]).dt.strftime("%Y-%m-%d"),
        sev_i=severity_index(m),
        light_i=m["Light Condition Code"].map(
            {code: i for i, code in enumerate(LIGHT_NAMES)}
        ).fillna(len(LIGHT_NAMES)).astype(int),
        time_i=m["Time of Accident"].map(time_index),
        weather_i=m["Weather Condition Code"].map(WEATHER_MAP).fillna(len(WEATHER_ORDER) - 1).astype(int),
        hrn_i=m["hrn_tier"].map(TIER_INDEX).where(m["LOCKEY"] != ALL_ALLEYS, 3).astype(int),
        street_i=raw_street.map(street_to_i).astype(int),
    )

    crashes = (
        m.assign(place=m["location"].map(nice), k=m["ksi"].astype(int))
        [["lat", "lon", "mode_i", "day", "place", "LOCKEY", "k", "sev_i",
          "light_i", "time_i", "hrn_i", "weather_i", "CASE", "street_i"]]
        .round({"lat": 5, "lon": 5})
        .values.tolist()
    )

    places = {
        str(int(key)): [
            nice(r["location"]),
            round(float(r["lat"]), 5),
            round(float(r["lon"]), 5),
            1 if r["segment"] else 0,
            int(r["adt"]) if pd.notna(r["adt"]) else 0,
            TIER_INDEX[r["hrn_tier"]],
            int(r["hrn_score"]),
            i,
            int(r["crashes"]),
            int(r["ksi"]),
        ]
        for i, (key, r) in enumerate(locs.iterrows())
    }

    adjusted = [
        [
            int(key),
            int(r["crashes"]),
            int(r["ksi"]),
            round(float(r["expected"]), 1),
            round(float(r["excess"]), 1),
            r["control"].lower(),
            r["group"],
        ]
        for key, r in adj.head(50).iterrows()
    ]

    rated = {
        str(int(key)): [
            round(float(r["expected"]), 1),
            int(r["excess_rank"]),
            r["control"].lower(),
            round(float(r["excess"]), 1),
        ]
        for key, r in adj.iterrows()
    }

    ksi = ksi_records(m)
    city_mode_pct = [CITY_PCT.get(name) for name in MODE_ORDER]
    n_ksi = int(m["ksi"].sum())
    n_fatal = int(m["fatal"].sum())
    n_serious = n_ksi - n_fatal

    center = [round(float(m["lat"].median()), 5), round(float(m["lon"].median()), 5)]
    home = [
        [round(float(m["lat"].quantile(0.002)), 6), round(float(m["lon"].quantile(0.002)), 6)],
        [round(float(m["lat"].quantile(0.998)), 6), round(float(m["lon"].quantile(0.998)), 6)],
    ]
    today = pd.Timestamp.today()
    generated = f"{today:%B} {today.day}, {today.year}"

    html = fill_template(
        TEMPLATE.read_text(encoding="utf-8"),
        YEAR=str(year),
        N_TOTAL=f"{n_total:,}",
        N_MAPPED=f"{len(m):,}",
        N_DROPPED=f"{n_total - len(m):,}",
        N_KSI=f"{n_ksi:,}",
        N_FATAL=f"{n_fatal:,}",
        N_SERIOUS=f"{n_serious:,}",
        KSI_RATE=f"{100 * n_ksi / len(m):.1f}%",
        NRATED=str(len(rated)),
        NRATED_FMT=f"{len(rated):,}",
        GENERATED=generated,
        LABEL_ALL_ZOOM=str(LABEL_ALL_ZOOM),
        CENTER=compact_json(center),
        HOME=compact_json(home),
        GROUPS=compact_json(GROUPS),
        STREETS=compact_json(street_list),
        CITY_MODE_PCT=compact_json(city_mode_pct),
        CRASHES=compact_json(crashes),
        PLACES=compact_json(places),
        ADJUSTED=compact_json(adjusted),
        RATED=compact_json(rated),
        KSI=compact_json(ksi),
    )
    (FIG / "crash_map.html").write_text(html, encoding="utf-8")


def main():
    df, mapped = load()
    FIG.mkdir(exist_ok=True)
    locs = location_counts(mapped)
    ksi_map(mapped)
    top_locations_csv(locs)
    hotspot_map(locs)
    streets = street_chart(df)
    interactive_map(mapped, locs, len(df))
    print("\nTop 10 locations:\n" + locs.head(10)[["location", "crashes", "ksi"]].to_string())
    print("\nTop streets:\n" + streets.to_string())
    print("\nSaved ksi_map.png, crash_hotspots.png, crashes_by_street.png/.csv, "
          "top_25_locations.csv, crash_map.html in figures/")


if __name__ == "__main__":
    main()
