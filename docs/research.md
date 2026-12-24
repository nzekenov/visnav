# Research notes: GPS-denied visual navigation

Searched 2026-12-24 through the arXiv API, partly with the `literature-search-arxiv` skill (Google DeepMind, commit 370f8f3).
Depth: "full" = main text fetched and summarised by a tool; "abstract" = abstract only.
Numbers are the authors' own. Of these methods only RoMa v2 was run in this project.

## What was built instead

The table below is the plan from before any code. Three parts changed:

- **Matcher:** RoMa v2 only. R2Loc has no declared licence, so it was not used.
- **Relative motion:** planar tracking with PX4's attitude and barometric height, not OpenVINS. From 120 m over
  nearly flat ground this is much simpler, and its error could be measured directly.
- **PX4 input:** MAVLink ODOMETRY (external vision), which also carries speed, not auxiliary global position.

Spoofing detection was not built. The planner was tested as an experiment, as planned.

## Design decisions (before building)

| Part | Decision | Evidence |
|---|---|---|
| Precise map fix | Benchmark R2Loc against RoMa v2; LightGlue is a baseline only | 2612.36846 |
| Position belief | Particle filter over the map, not a single best match | 2611.37888 |
| Pose without terrain heights | Planar PnP first, LDVP-SAC if relief hurts accuracy | 2610.14945 |
| Relative motion | OpenVINS first, cuVSLAM as comparison | Engineering choice, not settled by these papers |
| Spoofing | Compare GPS with the map-based position, not only filter residuals | 2611.40986, 2608.06885 |
| Planner | Treat confidence-aware routing as an experiment, not a given benefit | 2611.37888 |
| PX4 input | Auxiliary global position in v1.18.0 | PX4 release notes |

## Papers

### Map localization
- [2612.36846 R2Loc](https://arxiv.org/abs/2612.36846) (full, last part of page not read). Direct position and orientation from image plus map. About 47 ms vs 126 ms for RoMa v2 on an RTX 4090. Recall at 10 m/10 deg: OrthoLoC inPlace 100.0% vs 97.2%, AEM-Ortho 77.7% vs 72.1%; SuperPoint+LightGlue 22.7% and 29.6%. Zero-shot recall is only 12.7-40.9%, and RoMa v2 wins on UAVD4L (52.1% vs 40.9%). Single-frame.
- [2610.14945 LDVP-SAC](https://arxiv.org/abs/2610.14945) (abstract + README). Metric position without an elevation model.
- [2610.11049 SatFix](https://arxiv.org/abs/2610.11049) (full). Median error 45.66 m single view, 21.96 m with nine views; no calibrated uncertainty. Too coarse for our main fix.
- [2612.04930 ObliqueLoc](https://arxiv.org/abs/2612.04930) (abstract). Image sequences plus 2D map; 3.386 m median. No code link in the abstract.
- [2612.25006 TokenGeo](https://arxiv.org/abs/2612.25006) (abstract). Training-free retrieval with DINO features. Candidate for coarse relocalization.
- [2609.28225 Building-footprint localization](https://arxiv.org/abs/2609.28225) (abstract). 100% Recall@1 over about 254 km2 using building layouts. Possible fallback in towns.
- [2611.30278 RigidAnchor](https://arxiv.org/abs/2611.30278) (abstract). Good fit for nadir views, but the repo was about 4 KB when checked: no usable code.
- [2603.20778 PiLoT](https://arxiv.org/abs/2603.20778) and [2606.31098 PiLoT v2](https://arxiv.org/abs/2606.31098) (abstracts). Over 25 FPS on Jetson Orin claimed for v1, but the linked repo returned 404.

### Belief, planning and integrity
- [2611.37888 Localization Is Sufficient](https://arxiv.org/abs/2611.37888) (full). Particle filter reached 0.91 / 0.60 success under mild / severe map change; SLAM+A* 0.51 / 0.08, attributed to confident wrong matches. Four active-localization mechanisms gave no improvement. Theory says detours can pay only where distinctiveness varies sharply, such as water beside a coastline; the authors did not test that case. Uses orthophoto crops, not real drone frames.
- [2611.40986 Cross-layer reliability](https://arxiv.org/abs/2611.40986) (abstract). Passing estimator consistency tests does not guarantee mission safety under spoofing.
- [2608.06885 Rigid-covert spoofing](https://arxiv.org/abs/2608.06885) (abstract). Swarm setting; absolute anchors expose drift that relative checks miss.

### Odometry
- [2609.35482 ForVis](https://arxiv.org/abs/2609.35482) (abstract). 504 runs: sensor choice mattered more than algorithm choice; OAK-D Pro beat RealSense D435i for all seven methods. Useful for the later hardware choice.
- [2605.03678 SLAM comparison](https://arxiv.org/abs/2605.03678) (abstract). Learned methods hold up better in degraded images; DPVO best efficiency trade-off.

## Code status (GitHub, 2026-12-24)

| Repo | Status | License |
|---|---|---|
| UAV-AVL/R2Loc | Inference code and weights | None declared |
| UAV-AVL/LDVP-SAC | Code | None declared |
| Parskatt/RoMaV2 | Code | MIT; DINOv3 backbone has its own license |
| cvg/LightGlue | Code | Apache-2.0 |
| rpng/open_vins | Code | GPL-3.0 |
| nvidia-isaac/cuVSLAM | Code | NVIDIA Community License, NVIDIA platforms only |
| UAV-AVL/Benchmark (AnyVisLoc) | Test code and data links | Dataset non-commercial, no redistribution |

Do not copy code from repos without a license into ours. Run them as optional external backends.

## Gaps
- Targeted searches found no paper testing confidence-aware routing with satellite matching where terrain distinctiveness varies sharply. The searches were narrow, so this is a lead, not proof of novelty.
- No source reports R2Loc or RoMa v2 speed on a Jetson Orin.

## Test area: central Astana (2026-12-24)
- Real imagery: fMoW-rgb, 2016-05-28 and 2016-09-29, about 0.34 m. In the central 8.1 km2 box, 0.82 km2 is covered on both dates, as separate patches.
- fMoW licence: non-commercial sharing and adaptation allowed, attribution and share-alike required.
- Oskemen has only 3 single-date fMoW images, so it cannot support a two-date test.
- OpenStreetMap as of 2016-09-29, same box: 1321 buildings (98 with height or floor count), 922 road segments.
- Sentinel-2 has clear dates over both cities in 2019, 2021, 2024 and 2026.
- Ground between patches is to be generated and never used as a map reference. Candidate model: VectorSynth (2511.07744, Apache-2.0 repo).
- Rejected: Esri World Imagery (terms say not for offline export), Satellogic EarthView (no tiles within 20 km), OpenAerialMap (none).
