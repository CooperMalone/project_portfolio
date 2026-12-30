# Cooper Malone · Project Portfolio

Data science, statistics and machine learning projects from my work at the University of Nebraska–Lincoln. Each folder has the source code, the results and a write-up. Start with the project README; the full paper or report is linked from it.

| Project | What it is | Headline result | Stack |
|---|---|---|---|
| [**Vision Zero Crash Analysis**](./vision-zero-crash-analysis) | Updates Lincoln, NE's *Vision Zero Action Plan* (2014–2023) using all 6,776 crashes from 2025. Work for the City of Lincoln. | Overall KSI dropped 22% (*p* = 0.006), while pedestrians rose to **20.6%** of KSI crashes (nearly double the Action Plan's 11.0%, *p* = 0.003). Found **8 hidden-risk intersections** (up to 5.1× expected) missed by raw counts. | Python, pandas, SciPy, Leaflet, MapLibre, Deck.gl, Matplotlib |
| [**Lane Marker Detection**](./lane-marker-detection) | A Spatial CNN (ResNet-18 backbone) that segments lane markings in CULane driving images, trained on a GPU cluster. | Best validation **F1 = 0.441**, IoU = 0.297. Showed that **44× more training data didn't help** and traced the plateau to the model's stride-32 output resolution. | PyTorch, CUDA/AMP, SLURM, OpenCV |
| [**Adaptive Chunk-Based Compression**](./adaptive-chunk-compression) | Integer codecs for search-engine posting lists (vByte, Elias gamma, bit packing), plus an adaptive scheme that picks the best codec for each chunk. | **49% smaller** than the best fixed codec on lists that mix gap patterns. On real text the per-chunk codec IDs cost more than they save, and the paper works out why. | Python, pytest (127 tests), uv |

---

## Vision Zero Crash Analysis
**Team of 3 · client: City of Lincoln**

<a href="https://lincoln-crash-map-2025.pages.dev/"><img src="./vision-zero-crash-analysis/figures/crash_map_preview.png" alt="Interactive 2025 Lincoln crash density map — click to explore" width="720"></a>

**[Live project site →](https://lincoln-crash-map-2025.pages.dev/)** · **[2D crash map →](https://lincoln-crash-map-2025.pages.dev/crash_map.html)** · **[3D crash map →](https://lincoln-crash-map-2025.pages.dev/3d.html)** · **[Full report (PDF) →](https://lincoln-crash-map-2025.pages.dev/Connecting_the_Dots_Report.pdf)** · **[Presentation slides (PDF) →](https://lincoln-crash-map-2025.pages.dev/Connecting_the_Dots_Presentation.pdf)**

Lincoln Transportation and Utilities (LTU) gave our team its complete 2025 crash records to test whether its *Safe Streets Lincoln Vision Zero Action Plan* (2014–2023) still reflects the city's streets. I built the Python analysis pipeline, project site, and 2D/3D interactive maps:

- **Hypothesis tests** (binomial and Poisson, Bonferroni-corrected) comparing seven Action Plan benchmarks against 2025.
- **Safety performance functions** fit by maximum likelihood to a zero-truncated negative binomial, plus **Empirical Bayes** shrinkage to rank 925 intersections by excess crashes for their traffic volume.
- **Singular value decomposition** of external crash conditions (weather, road surface, lighting, time of day, day of week) across the 47 highest-crash locations, explaining 52% of variation in two patterns (day/night and dry evenings vs. wet/snowy daytime).
- A **[public project site and 2D/3D interactive crash maps](https://lincoln-crash-map-2025.pages.dev/)** (Leaflet 2D + MapLibre GL JS / Deck.gl 3D extruded bars with floating KSI beacons and 3D buildings) for City staff and residents, filterable by severity, travel mode, street corridor, date, light, time of day, weather, and risk tier, with live charts, CSV export, and shareable URL views.

## Lane Marker Detection
**Individual project**

<a href="./lane-marker-detection"><img src="./lane-marker-detection/report/figures/success_13.png" alt="Predicted lane mask next to a bus" width="560"></a>

- Implemented a Spatial CNN, which passes messages row by row and column by column so that lane lines stay continuous where they're hidden.
- Trained in two phases on a V100 GPU with SLURM and mixed precision: 48 epochs on a 2k-image subset, then 48 more on the full 88,880-image CULane training set.
- Found that the extra data never beat the subset's epoch-12 peak. Traced the plateau to message passing on a 9×25 feature grid, which can't draw lines a few pixels wide.

## Adaptive Chunk-Based Compression
**Individual project**

- Implemented vByte, Elias gamma and bit-packing encoders and decoders from scratch, using bit-level buffered writes.
- Built an adaptive compressor that encodes each chunk of a posting list with every codec, keeps the smallest, and stores a codec ID.
- Benchmarked on synthetic gap patterns and a positional index of Shakespeare, separating the benefit of chunking from the benefit of choosing a codec.
- On mixed-pattern lists, adaptive was 49% smaller than any fixed codec. On real text, 52% of terms occur once, so the codec IDs outweigh the savings; entropy-coding them would turn that into a small gain.

---

## Skills shown

- **Statistics:** hypothesis testing, count models (Poisson, negative binomial), maximum likelihood, empirical Bayes, SVD/PCA, multiple-comparison control
- **Machine learning:** CNN segmentation, transfer learning, mixed-precision training, model evaluation (IoU, F1), diagnosing why a model plateaus
- **Engineering:** reproducible script pipelines, unit testing, HPC job scheduling, algorithm implementation at the bit level
- **Communication:** technical reports and presentations, interactive maps and charts for a non-technical client

## Contact

Cooper Malone · [coopercruz2004@gmail.com](mailto:coopercruz2004@gmail.com)
