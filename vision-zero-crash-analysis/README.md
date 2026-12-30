# Connecting the Dots: Updating Lincoln's Vision Zero Crash Analysis with 2025 Data

**University of Nebraska–Lincoln · MATH 435**
Team: Cooper Malone, Linda Ngo, Sophia Thompson · Client: City of Lincoln, NE (LTU)
Status: complete

In March 2026 the City of Lincoln adopted the *Safe Streets Lincoln Vision Zero Action Plan*. Its goal is zero traffic deaths and serious injuries, and its priorities rest on crashes from 2014–2023. Lincoln Transportation and Utilities (LTU) gave our team the complete record of the **6,776 crashes reported in Lincoln in 2025** (137 fields per crash) to test whether the Action Plan's headline statistics, high-risk corridors, and intersection priorities still hold.

The analysis centers on **KSI crashes**, those in which someone was **k**illed or **s**eriously **i**njured. In 2025 there were **102 KSI crashes**: 17 fatal crashes (18 people killed) and 85 serious-injury-only crashes (93 people seriously injured).

- **▶ [Open the live project site](https://lincoln-crash-map-2025.pages.dev/)** *(or open [`figures/index.html`](./figures/index.html))*
- **▶ [Launch the 2D interactive crash map](https://lincoln-crash-map-2025.pages.dev/crash_map.html)** *(or download [`figures/crash_map.html`](./figures/crash_map.html))*
- **▶ [Launch the 3D extruded crash map](https://lincoln-crash-map-2025.pages.dev/3d.html)** *(MapLibre GL JS + Deck.gl; or download [`figures/3d.html`](./figures/3d.html))*
- **▶ [Read the full project report (PDF)](https://lincoln-crash-map-2025.pages.dev/Connecting_the_Dots_Report.pdf)** *(also included at [`figures/Connecting_the_Dots_Report.pdf`](./figures/Connecting_the_Dots_Report.pdf))*
- **▶ [View the final presentation slides (PDF)](https://lincoln-crash-map-2025.pages.dev/Connecting_the_Dots_Presentation.pdf)** *(also included at [`figures/Connecting_the_Dots_Presentation.pdf`](./figures/Connecting_the_Dots_Presentation.pdf))*
- **▶ [Read Lincoln's Vision Zero Action Plan (PDF)](https://lincoln-crash-map-2025.pages.dev/Safe_Streets_Lincoln_Vision_Zero_Action_Plan.pdf)** *(baseline 2014–2023 plan, also at [`figures/Safe_Streets_Lincoln_Vision_Zero_Action_Plan.pdf`](./figures/Safe_Streets_Lincoln_Vision_Zero_Action_Plan.pdf))*

---

## Key findings

### 1. Overall KSI crashes dropped, while pedestrian KSI share nearly doubled

Each 2025 benchmark was tested against the Action Plan's 10-year value (2014–2023). Seven tests were run, giving a Bonferroni-corrected significance threshold of α = 0.05 / 7 ≈ 0.007.

| Action Plan statistic (2014–2023) | Action Plan | 2025 | p-value | Interpretation |
|---|---:|---:|---:|---|
| KSI crashes per year | 130.5 | 102 | 0.006 | **Significant drop** (−22%, Poisson test) |
| KSI crashes involving a pedestrian | 11.0% | 20.6% (21/102) | 0.003 | **Significant · nearly double** |
| KSI crashes with a male road user (known gender) | 60.4% | 72.3% (68/94) | 0.011 | Higher, borderline after Bonferroni |
| KSI crashes involving a motorcyclist | 19.0% | 13.7% (14/102) | 0.11 | Consistent with Action Plan |
| KSI crashes involving a bicyclist | 6.0% | 4.9% (5/102) | 0.42 | Consistent with Action Plan |
| KSI in High Risk Network tier | 58.1% | 52.0% (53/102) | 0.12 | Consistent with Action Plan |
| Intersection KSI at a signalized intersection* | 55.5% | 49.2% (31/63) | 0.19 | Consistent with Action Plan |

\*Per written confirmation from City staff, the Action Plan's 55.5% signalized figure is compared on an intersection-KSI basis (31 of 63 intersection KSI crashes in 2025).

<img src="./figures/ksi_share_by_mode.png" alt="Share of KSI crashes by mode, Action Plan vs 2025" width="720">

### 2. A raw crash-count ranking misses 8 "hidden risk" intersections

Busy intersections have more crashes simply because more vehicles pass through them. Following the *Highway Safety Manual*, I fit a **zero-truncated negative binomial safety performance function** for each control type (signal, roundabout, stop/yield) across **925 intersections** with measured traffic volume (ADT > 2,500), then ranked intersections by **Empirical Bayes excess crashes** above expectation.

Of the top 25 intersections by excess crashes, **17 also rank in the top 25 by raw crash count** (consistent hotspots). The other **8 are "hidden risks"**: intersections ranked as low as #91 by raw count whose crash frequencies are **1.6× to 5.1×** what their traffic volume predicts.

<img src="./figures/adt_excess_top20.png" alt="Top 20 intersections by Empirical Bayes excess crashes" width="760">

### 3. Hotspot SVD splits Lincoln's 47 busiest locations by time of day and weather

An SVD of all **47 locations with 15 or more crashes** (excluding citywide alley code `LOCKEY 2`) across 18 external-condition shares (five equally weighted blocks: weather, road surface, lighting, time of day, and day of week) explains **52.6% of variation** (52% when summing rounded 29% + 23% as reported in the PDF) in its first two orthogonal patterns:

- **Pattern 1 (29% of variance):** separates weekend, after-dark hotspots (W A St & S Folsom St, O St & 9th St, Cornhusker Hwy & N 27th St) from weekday, daylight commuter intersections (L St & S 70th St, Old Cheney Rd & S 84th St).
- **Pattern 2 (23% of variance):** separates clear, dry evening hotspots from cloudy, wet, and snowy/icy daytime hotspots, flagging South St & S 27th St (**35%** snowy/icy roads), O St & 9th St (**23%**), and Adams St & N 14th St (**18%**) vs. a 5% average, plus Old Cheney Rd & S 14th St at **33% wet roads** (vs. 10% average).

<img src="./figures/conditions_svd.png" alt="SVD Pattern 1 heat map of crash conditions at hotspots" width="900">

### 4. Where KSI crashes happened

<img src="./figures/ksi_map.png" alt="Map of 2025 KSI crashes in Lincoln" width="560">

---

## Methods

| Question | Method | Script |
|---|---|---|
| Do the Action Plan's statistics still hold? | One-sided **binomial** tests for shares, an exact **Poisson** test for annual KSI count, and Bonferroni correction across 7 tests | [`city_comparison_tests.py`](./analysis/city_comparison_tests.py), [`ksi_share_by_mode.py`](./analysis/ksi_share_by_mode.py), [`ksi_by_gender_mode.py`](./analysis/ksi_by_gender_mode.py), [`signalized_ksi.py`](./analysis/signalized_ksi.py) |
| Does the High Risk Network still capture KSI crashes? | Rebuilt systemic risk scoring from road class (0–3), ADT (0–3), and control or lane geometry (0–2), scored 0–8 and split into High (6–8), Moderate (3–5), and Low (0–2) tiers (scoring diagram: [`high_risk_network_scoring.png`](./figures/high_risk_network_scoring.png)) | [`high_risk_network.py`](./analysis/high_risk_network.py), [`high_risk_network_scoring.py`](./analysis/high_risk_network_scoring.py) |
| Which intersections are riskier than their traffic explains? | Safety performance functions μ = e<sup>a</sup>·ADT<sup>b</sup>, fit by **maximum likelihood** to a **zero-truncated negative binomial**, since zero-crash intersections are absent from the crash file. **Empirical Bayes** shrinkage (*Highway Safety Manual*) guards against regression to the mean | [`adt_rates.py`](./analysis/adt_rates.py) |
| Do hotspots differ in *when* and *under what conditions* crashes happen? | Matrix of 47 locations × 18 condition shares, centered with equal variance per block, then a **singular value decomposition** checked against KSI share via Spearman correlation | [`conditions_svd.py`](./analysis/conditions_svd.py) |
| Where are crashes concentrated? | Static maps, location rankings, a full project overview site, a 2D **Leaflet** map (five layers, Top 10/25/50 raw & Empirical Bayes excess, HRN tiers, live charts, CSV export, Street View popups), and a companion **3D MapLibre + Deck.gl** view extruding each intersection by crash count & severity with floating KSI beacons and 3D buildings | [`crash_map.py`](./analysis/crash_map.py), [`build_3d_map.py`](./analysis/build_3d_map.py), [`build_site.py`](./analysis/build_site.py) |

**Data cleaning** followed written guidance from City staff. Key decisions:
- Assigned sequential row IDs 1–6,776 for confidentiality.
- Excluded 552 unknown crash times (`9999`) from time-of-day analyses only.
- Corrected 4 swapped latitude/longitude pairs and excluded 165 unmappable rows from maps and location rankings only (all 165 remain in citywide totals).
- Excluded `LOCKEY 2` (30 pooled alley crashes) from location rankings and 406 intersections with placeholder ADT (≤ 2,500) from the traffic-adjusted ranking.
- Assigned one representative driver condition per crash across multi-vehicle crashes using the City's rule.

The full list of variables and cleaning rules is in [DATA_DICTIONARY.md](./DATA_DICTIONARY.md).

## My role

I wrote the Python analysis pipeline, project website, and interactive crash map in this folder: the Action Plan hypothesis tests, High Risk Network rebuild, Empirical Bayes traffic-adjusted ranking, hotspot external-conditions SVD, data dictionary, static figures, and web deployment. Teammates Linda Ngo and Sophia Thompson led the internal driver-condition analysis, driver-characteristics SVD, and intersection-characteristics SVD (summarized on the [live project site](https://lincoln-crash-map-2025.pages.dev/) and in the [presentation slides](https://lincoln-crash-map-2025.pages.dev/Connecting_the_Dots_Presentation.pdf)), and all three of us co-authored the presentation and final report.

## Reproducing

The raw crash records came from the City of Lincoln and are **not included** in this repository. Place the spreadsheet at `vision-zero-crash-analysis/2025CrashData.xlsx`, install dependencies from [`requirements.txt`](./requirements.txt), and run the pipeline in order so downstream CSV and HTML inputs are present:

```bash
cd vision-zero-crash-analysis
pip install -r requirements.txt

# 1. Core tables & charts (high_risk_network.py must run before city_comparison_tests.py)
python analysis/high_risk_network.py
python analysis/high_risk_network_scoring.py
python analysis/ksi_by_gender_mode.py
python analysis/ksi_share_by_mode.py
python analysis/signalized_ksi.py
python analysis/city_comparison_tests.py

# 2. Traffic-adjusted Empirical Bayes ranking, hotspot SVD, and 2D crash map
python analysis/adt_rates.py
python analysis/conditions_svd.py
python analysis/crash_map.py

# 3. Companion 3D map (reads cleaned data from figures/crash_map.html) and overview site
python analysis/build_3d_map.py
python analysis/build_site.py
```

Every script also lists its standalone `uv run` command in its docstring, and shared Excel/KSI loading lives in [`analysis/crash_data.py`](./analysis/crash_data.py).

## Structure

```text
vision-zero-crash-analysis/
├── 2025CrashData.xlsx                           # (Not committed) raw City crash workbook for reproduction
├── analysis/                                    # Python scripts + HTML templates for 2D/3D maps & site
├── figures/                                     # Charts, CSV tables, project site, 2D/3D maps & PDFs
│   ├── index.html                               # Project overview site
│   ├── crash_map.html                           # Full-screen 2D interactive crash map
│   ├── 3d.html                                  # Companion 3D extruded crash map (MapLibre + Deck.gl)
│   ├── Connecting_the_Dots_Report.pdf                       # Final written project report
│   ├── Connecting_the_Dots_Presentation.pdf                 # Final presentation slides
│   └── Safe_Streets_Lincoln_Vision_Zero_Action_Plan.pdf     # City of Lincoln 2014–2023 Action Plan
├── DATA_DICTIONARY.md                           # Fields used, code lists, and City staff guidance
├── README.md                                    # Project overview, key findings, and reproduction guide
└── requirements.txt                             # Python dependencies for analysis/ scripts
```
