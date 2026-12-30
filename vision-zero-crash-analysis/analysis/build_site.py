"""Build the project overview landing page (figures/index.html) from the
generated CSV tables and analysis/site_template.html.

Because figures/index.html sits alongside figures/crash_map.html and the
PNG charts in figures/, it works identically both when opened directly from
disk and when deployed to Cloudflare Pages with:
    mkdir -p dist && cp figures/*.html figures/*.png figures/*.pdf dist/

Run from the repo root:
    uv run --with pandas python analysis/build_site.py
"""

import html
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
TEMPLATE = Path(__file__).resolve().parent / "site_template.html"
OUT = FIG / "index.html"

BONFERRONI = 0.05 / 7


def fmt_p(p):
    if p < 0.001:
        return "&lt;0.001"
    if p < 0.05:
        return f"{p:.3f}"
    return f"{p:.2f}"


def build_tests_rows(tests_df):
    rows = []
    for _, r in tests_df.iterrows():
        measure = str(r["measure"])
        p = float(r["p_value"])
        src = str(r["city_source"]).strip() if pd.notna(r.get("city_source")) else ""
        src_html = f' <span class="src-ref">Action Plan {html.escape(src)}</span>' if src else ""
        is_count = pd.isna(r["city_pct"])
        if is_count:
            m_lam = re.search(r"lambda=([0-9]+(?:\.[0-9]+)?)", str(r.get("test", "")))
            plan_str = f"{m_lam.group(1)} / yr" if m_lam else "—"
            val_str = f"<b>{int(r['count_2025'])}</b>"
        else:
            plan_str = f"{float(r['city_pct']):.1f}%"
            val_str = f"<b>{float(r['pct_2025']):.1f}%</b> ({int(r['count_2025'])}/{int(r['n_2025'])})"

        if p < BONFERRONI:
            if is_count:
                badge = '<span class="badge badge-good">Significant drop</span>'
            else:
                badge = '<span class="badge badge-sig">Significant · nearly 2×</span>'
        elif p < 0.05:
            badge = '<span class="badge badge-warn">Higher · borderline</span>'
        else:
            badge = '<span class="badge badge-muted">Consistent with Action Plan</span>'

        rows.append(
            f"<tr>"
            f"<td>{html.escape(measure)}{src_html}</td>"
            f'<td class="num">{plan_str}</td>'
            f'<td class="num">{val_str}</td>'
            f'<td class="num">{fmt_p(p)}</td>'
            f"<td>{badge}</td>"
            f"</tr>"
        )
    return "\n".join(rows)


def extract_place_coords():
    """Read lat/lon by LOCKEY from figures/crash_map.html for direct Map deep-links."""
    map_path = FIG / "crash_map.html"
    if not map_path.exists():
        return {}
    text = map_path.read_text(encoding="utf-8")
    m = re.search(r"const PLACES = (.*?);$", text, re.M)
    if not m:
        return {}
    places = json.loads(m.group(1))
    return {int(k): (v[1], v[2]) for k, v in places.items()}


def build_hidden_rows(adj_df, coords):
    hidden = adj_df[adj_df["group"] == "Hidden risk"].sort_values("excess_rank")
    rows = []
    for _, r in hidden.iterrows():
        lockey = int(r["lockey"])
        loc = html.escape(str(r["location"]))
        ctrl = html.escape(str(r["control"]))
        view = ""
        if lockey in coords:
            lat, lon = coords[lockey]
            view = f"&view={lat:.4f},{lon:.4f},16"
        href = f"crash_map.html#tab=top25&rank=excess&layers=heat,ksi,top{view}"
        rows.append(
            f"<tr>"
            f'<td class="num"><b>#{int(r["excess_rank"])}</b></td>'
            f"<td><b>{loc}</b></td>"
            f"<td>{ctrl}</td>"
            f'<td class="num">#{int(r["count_rank"])}</td>'
            f'<td class="num">{int(r["crashes"])}</td>'
            f'<td class="num">{float(r["expected"]):.1f}</td>'
            f'<td class="num"><b>+{float(r["excess"]):.1f}</b></td>'
            f'<td class="num">{float(r["times_expected"]):.1f}×</td>'
            f'<td><a class="map-go" href="{href}">Map →</a></td>'
            f"</tr>"
        )
    return "\n".join(rows), hidden


def main():
    tests = pd.read_csv(FIG / "city_comparison_tests.csv")
    adj = pd.read_csv(FIG / "adt_ranking.csv")
    hrn = pd.read_csv(FIG / "high_risk_network_summary.csv")
    coords = extract_place_coords()

    tests_rows = build_tests_rows(tests)
    hidden_rows, hidden_df = build_hidden_rows(adj, coords)

    ped_row = tests[tests["measure"].str.contains("pedestrian", case=False)].iloc[0]
    n_total = int(hrn["crashes"].sum())
    n_locations = int(hrn["locations"].sum())
    n_ksi = int(hrn["ksi"].sum())

    # Pull exact mapped count from crash_map.html if present
    n_mapped = 6611
    map_path = FIG / "crash_map.html"
    if map_path.exists():
        m = re.search(r"const CRASHES = (.*?);$", map_path.read_text(encoding="utf-8"), re.M)
        if m:
            n_mapped = len(json.loads(m.group(1)))

    today = pd.Timestamp.today()
    generated = f"{today:%B} {today.day}, {today.year}"

    values = {
        "YEAR": "2025",
        "N_TOTAL": f"{n_total:,}",
        "N_MAPPED": f"{n_mapped:,}",
        "N_LOCATIONS": f"{n_locations:,}",
        "N_INTERSECTIONS": "4,296",
        "N_MIDBLOCK": "2,480",
        "N_KSI": f"{n_ksi:,}",
        "N_FATAL": "17",
        "N_SERIOUS": f"{n_ksi - 17}",
        "PED_PCT": f"{float(ped_row['pct_2025']):.1f}",
        "PED_COUNT": f"{int(ped_row['count_2025'])}",
        "PED_P": fmt_p(float(ped_row["p_value"])),
        "N_RATED": f"{len(adj):,}",
        "N_HIDDEN": str(len(hidden_df)),
        "MAX_MULT": f"{float(hidden_df['times_expected'].max()):.1f}",
        "TESTS_ROWS": tests_rows,
        "HIDDEN_ROWS": hidden_rows,
        "GENERATED": generated,
    }

    page = TEMPLATE.read_text(encoding="utf-8")
    for k, v in values.items():
        page = page.replace(f"__{k}__", v)

    leftover = sorted(set(re.findall(r"__[A-Z0-9_]+__", page)))
    assert not leftover, f"Unreplaced tokens in site_template.html: {leftover}"
    OUT.write_text(page, encoding="utf-8")
    print(f"Generated {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
