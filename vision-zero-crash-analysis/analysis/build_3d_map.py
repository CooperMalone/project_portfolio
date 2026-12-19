"""Build the standalone 3D Vision Zero crash map (figures/3d.html) using the
exact cleaned 2025 crash dataset already embedded in figures/crash_map.html
and the MapLibre GL JS + Deck.gl template in analysis/crash_map_3d_template.html.

Run from the repo root:
    uv run python analysis/build_3d_map.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
MAP_2D = FIG / "crash_map.html"
TEMPLATE = Path(__file__).resolve().parent / "crash_map_3d_template.html"
OUT = FIG / "3d.html"

CONSTANTS = (
    "CRASHES",
    "PLACES",
    "ADJUSTED",
    "RATED",
    "KSI",
    "GROUPS",
    "STREETS",
    "CITY_MODE_PCT",
    "YEAR",
    "NRATED",
    "CENTER",
)


def extract_const(src, name):
    m = re.search(rf"^\s*const {name} = (.*?);$", src, re.M)
    if not m:
        raise RuntimeError(f"Could not extract `const {name}` from {MAP_2D}")
    return m.group(1)


def main():
    src = MAP_2D.read_text(encoding="utf-8")
    values = {name: extract_const(src, name) for name in CONSTANTS}

    crashes = json.loads(values["CRASHES"])
    ksi = json.loads(values["KSI"])
    n_mapped = len(crashes)
    n_ksi = len(ksi)
    n_fatal = sum(1 for k in ksi if k[2] == 1)
    n_serious = n_ksi - n_fatal
    n_rated = int(values["NRATED"])

    # Pull total/dropped/generated metadata directly from the 2D About text if present
    m_tot = re.search(r"([0-9,]+) total crashes", src)
    n_total = int(m_tot.group(1).replace(",", "")) if m_tot else 6776
    m_gen = re.search(r"(?:Updated|Generated) ([^.<]+)\.", src)
    generated = m_gen.group(1).strip() if m_gen else "2026"

    values.update(
        N_TOTAL=f"{n_total:,}",
        N_MAPPED=f"{n_mapped:,}",
        N_DROPPED=f"{n_total - n_mapped:,}",
        N_KSI=f"{n_ksi:,}",
        N_FATAL=f"{n_fatal:,}",
        N_SERIOUS=f"{n_serious:,}",
        KSI_RATE=f"{100 * n_ksi / n_mapped:.1f}%",
        NRATED_FMT=f"{n_rated:,}",
        GENERATED=generated,
    )

    html = TEMPLATE.read_text(encoding="utf-8")
    for k, v in values.items():
        html = html.replace(f"__{k}__", v)

    leftover = sorted(set(re.findall(r"__[A-Z0-9_]+__", html)))
    assert not leftover, f"Unreplaced tokens in crash_map_3d_template.html: {leftover}"

    OUT.write_text(html, encoding="utf-8")
    print(f"Generated {OUT} ({OUT.stat().st_size:,} bytes; {n_mapped:,} crashes, {n_ksi} KSI)")


if __name__ == "__main__":
    main()
