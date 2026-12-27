# visnav: finishing a drone mission after GPS is jammed

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25677390-blue)](https://doi.org/10.5281/zenodo.25677390)

A drone loses GPS for good in the middle of a mission. It finishes the route and lands at home using only a
downward camera, its motion sensors and an old satellite map.

![A simulated mission over Astana, 20 times real speed](docs/demo.gif)

*A simulated mission over Astana with the PX4 autopilot, 20 times real speed ([video](docs/demo.mp4)).*

- **12 of 12** simulated test missions completed without GPS. Plain PX4: 0 of 12.
- **601 to 613 of 955** real drone photos located on a satellite map by a matcher made smaller and trained for this job
  (three trainings). The original RoMa v2: 362.
- **147 or 148 of 165** unseen places in eight European countries and the USA, against 51 for the original.
- **18 ms** per photo and map square instead of 87 ms, on an RTX 4080.
- **[The trained network can be downloaded](#locate-your-own-photo)**, free for non-commercial use.

The flights are simulated and the photos are real; nothing here has flown on a real drone yet.

![Three real drone photos laid on the map where the network puts them](docs/real_photos.jpg)

*Real photos from a survey in Ohio (CC0) on a USGS aerial photo. The original network refused all three; the first training of the new version
located 56 of the 77 photos in this survey, the original 27 (25 in the first test below, with other starting guesses). The bigger tests, and their limits, are in
[experiment 08](experiments/08_onboard_roma/README.md).*

## Locate your own photo

`visnav.locate` takes a photo that looks straight down and a north-up map, and says where the photo was taken, or nothing when
unsure. It needs the photo's rough width on the ground (within 8%) and compass heading (within 8 degrees).
The answer is where the middle of the photo is, not where the drone was: at 120 m height, 10 degrees of tilt puts them 21 m apart.

```bash
git clone https://github.com/nzekenov/visnav && cd visnav && uv sync --extra gpu
uv run python -m visnav.locate photo.jpg map.tif --width-m 130 --heading 35 --out check.jpg
```

The network (50 MB) and RoMa v2 download on first use. A map of about 1 km² takes about a second per photo on an RTX 4080, because
every square is searched. Tests, limits and licence of the network: [docs/MODEL.md](docs/MODEL.md).

## Simulated missions

![One held-out mission flown three ways](docs/flight.png)

These flights used the original RoMa v2. Twelve missions that were never used for tuning, each flown three ways in real time. Routes, wind (up to 8 m/s),
moment of GPS loss, camera misalignment, height error, exposure, blur and noise differ per mission.

| After losing GPS | Missions completed | Typical position error | Landed from home (median, worst) |
|---|---|---|---|
| **Camera + map (this project)** | **12 of 12** (76–100%) | 7 m | 10 m, 23 m |
| Camera only, no map | 1 of 12 (1–35%) | 35 m | 42 m, 69 m |
| Plain PX4, default settings | 0 of 12 (0–24%) | 90 m | 1,291 m, 2,476 m |

Success means the whole route was flown, the drone was within 25 m of its true position at every stop, and it
landed within 25 m of home. The range is a 95% interval: twelve flights cannot prove a rate more exactly.

![Where all flights landed](docs/held_out.png)

- The twelve successful missions covered **59 km without GPS**. At the 49 stops flown after GPS was lost, the drone was
  4.9 m off (median) and never more than 12.4 m.
- **Between** mapped places the error grows. In ten flights it peaked at 11 to 44 m. In the other two it
  jumped to almost 200 m for up to about 4 seconds (see [the known flaw](#what-this-does-not-show)).
- Plain PX4 stops the mission and lands wherever it is, which is what it is designed to do.
- With GPS lost at stop 3, the goal set at the start, a development mission also succeeded: 4.1 km without GPS,
  landed 9 m from home ([stop3.json](experiments/04_held_out/stop3.json)).

Every flight is listed in [experiments/04_held_out](experiments/04_held_out/README.md).

![The simulated city, the mapped patches, and plain PX4 with and without GPS](docs/baseline.jpg)

*The simulated city. White squares: the only places the drone has photos of. Red: plain PX4 after losing GPS.*

## How it works

```
camera ──► motion between photos ──────┐
PX4 attitude, barometer ───────────────┼──► particle filter ──► position and speed ──► PX4
camera ──► match to old map (RoMa v2) ─┘
```

1. **Between known places** it tracks points on the ground from photo to photo. With PX4's tilt and
   height, that gives metres flown. The error grows by up to about 3.5 m per 100 m.
2. **Over a mapped place** a neural network (RoMa v2) matches the camera view to the satellite photo. Bunched-up
   or rotated matches are refused.
3. **A particle filter** keeps 2000 guesses of position, scale and heading error, and combines both.
4. **PX4 flies as usual.** It gets the position through its normal external-vision input. Its mission
   and safety logic are unmodified; only settings were changed. One of
   them is a safety limit: PX4 may keep flying while its position uncertainty is up to 100 m.

## How the test stays honest

- The ground shows photos from **28 May 2016**; the drone carries photos from **29 September 2016**.
- The map covers only 8 separate patches, **6.6% of the area**. The ground between them is generated from
  OpenStreetMap and Sentinel-2 colours and is never in the map. A test enforces this.
- The navigator never sees the true position. The simulator records it separately, for scoring.
- Tuning used six other flights. The code was then frozen (git tag `frozen-before-held-out`) and the twelve
  missions were flown once. One flight was repeated because the simulator failed to start and the drone
  never took off. Flights in which the simulator lost motion data would not count; none did.

## Tuning

Method after [karpathy/autoresearch](https://github.com/karpathy/autoresearch): one editable file, one fixed score,
keep or revert. It took 19 experiments, of which 5 were kept (the first is the starting point), and stopped after
10 in a row without gain. All are listed in [results.tsv](experiments/autoresearch/results.tsv).

![Tuning history](docs/tuning.png)

## Does planning through photo patches help?

Yes, on average. Between patches the error grows with distance, so the planner (`planner.py`) looks for the shortest
route on which the predicted error stays below 35 m. Six start and goal pairs were picked by a rule fixed before flying,
and each was flown both ways without GPS from the start point.

| Mean of six pairs | Straight line | Through photo patches |
|---|---|---|
| Position error at the goal | 34 m | **10 m** |
| Largest error on the way | 34 m | **18 m** |
| Distance flown | 1.91 km | 2.34 km (+22%) |

![Planner comparison](docs/planner.png)

It lowered the largest error in four of six cases. In the other two, the straight line did better than predicted and the
detour's largest error was the higher one. The rule only picks pairs where the planner predicts a benefit; six of the twelve pairs
considered qualified. Per-flight numbers are in [results.json](experiments/05_planner/results.json).

## Real drone photos, first test

The original RoMa v2 with the same rules on 77 real photos from a public drone survey in Ohio, against a USGS aerial photo:
25 were located, with 9.5 m median error (the photos' own GPS is only good to a few metres). None of
the 77 was accepted when shown the wrong place. See [the test](experiments/03_real_footage/README.md).

## Side experiments

- [Would LightGlue be better than RoMa v2?](experiments/06_lightglue/README.md) No: it is lighter, but it located 34 of
  77 real drone photos at best, against 51 for RoMa v2 under the same optimistic rule.
- [Can building outlines alone say where a photo was taken?](experiments/07_building_outlines/README.md) Often: with no
  starting position, 19 of 32 real satellite photos were placed correctly in 604 km² of Astana. It is not part of the
  navigator, and not tested on drone video.
- [Can RoMa v2 be made small enough to carry on board?](experiments/08_onboard_roma/README.md) It now takes 18 ms instead
  of 87 ms on the desktop card, and after training for this job it located 601 to 613 of 955 unseen real drone photos, against
  362 for the original and 445 for LoRetta (2026). Not yet run on an onboard computer.
- [PiLoT v2 rebuilt from its paper](experiments/09_pilot/README.md) A small network that follows the position from frame
  to frame. In simulated flights it worked best with RoMa v2 correcting it once a second. It does not reach the paper's
  results.

![Red: buildings found in the photo. Yellow: OpenStreetMap outlines.](experiments/07_building_outlines/figure.jpg)

## What this does not show

- **No real flight.** Simulated cameras and air are kinder than real ones. Two thirds of the real photos were
  refused, so map fixes would be rarer in reality.
- **A known flaw.** One symmetrical square can match 200 m off, and the navigator then believes a single match over
  its own confident position. This happened briefly (up to about 4 s) in two of the twelve flights. Left
  unfixed on purpose, because fixing it after seeing these flights would have spoiled the test.
- **Easy ground.** The simulated terrain is flat, and buildings inside photo patches are flat too. The compass is
  assumed undisturbed, which steel and power lines can break.
- **Daylight and similar seasons only.** No snow, night, fog or low clouds.
- **GPS loss, not spoofing.** The drone is told that GPS is gone; it does not detect false signals.
- **Desktop computer.** The matcher ran on an RTX 4080. Speed on an onboard computer was not measured.

## Run it

Needs Linux, Docker, an NVIDIA GPU with 6 GB free, about 12 GB of disk and [uv](https://docs.astral.sh/uv/).
No sudo or NVIDIA Container Toolkit. The network weights download on first use.

```bash
uv sync --extra gpu --extra report
docker build -t visnav-sim sim
for part in photos osm sentinel; do uv run python -m visnav.fetch $part; done
uv run python -m visnav.build_world
env -u PYTHONPATH uv run pytest            # PYTHONPATH from ROS 2 breaks pytest

uv run python -m visnav.fly --seed 101 --navigator map        # one mission, about 12 minutes
uv run python -m visnav.evaluate runs/live_map_101
uv run python -m visnav.video live_map_101 demo.mp4
```

| To repeat | Command | Time |
|---|---|---|
| All held-out flights | `experiments/04_held_out/run.sh` | about 2.5 hours |
| Planner experiment | `uv run python experiments/05_planner/run.py fly`, then `judge` | about 40 minutes |
| Real photos | `uv run python experiments/03_real_footage/run.py` | a few minutes |
| Development recordings, then the tuning score | `uv run python -m visnav.fly --seed N` for N = 1 to 6, then `uv run python -m visnav.replay` | 1 hour |
| Figures | `uv run python -m visnav.figures tuning\|held_out\|planner\|flight out.png` | seconds |

## Related work

The idea is not new: matching a downward camera to a map and fusing it with odometry in a particle filter goes back at
least to [Jurevičius et al., 2019](https://arxiv.org/abs/1910.12121) and [Kinnari et al., 2021](https://arxiv.org/abs/2103.14381).
[A 2026 preprint](https://arxiv.org/abs/2612.00042) does it on ten real survey flights, and
[wildnav](https://github.com/TIERS/wildnav) is an open implementation of map matching. This project adds a complete,
rerunnable test: PX4 flies on the estimate, the map covers only scattered patches, and routes are planned around them.

## Built with AI

The code, experiments and this report were written with Claude (Anthropic) working from the author's goals and
decisions. [PROGRAM.md](PROGRAM.md) holds the rules it worked under.

## Citing

If you use the code, results, figures or trained networks, please cite this project and link to it. GitHub's "Cite this
repository" button gives the reference in APA and BibTeX:

```bibtex
@software{zekenov2026visnav,
  author = {Zekenov, Nurassyl},
  title  = {visnav: finishing a drone mission after GPS is jammed},
  year   = {2026},
  doi    = {10.5281/zenodo.25677390},
  url    = {https://github.com/nzekenov/visnav}
}
```

## Credits

This project stands on other people's work. Full references are in [docs/REFERENCES.md](docs/REFERENCES.md); if you use the
matcher, please cite RoMa v2 as well.

- **Matcher:** [RoMa v2](https://arxiv.org/abs/2511.15706) by Edstedt et al. (MIT), which contains Meta's
  [DINOv3](https://arxiv.org/abs/2508.10104). The compact version adds an encoder based on
  [DINOv2](https://arxiv.org/abs/2304.07193) (Apache-2.0).
- **Tracker of experiment 09:** rebuilt from the [PiLoT v2](https://arxiv.org/abs/2606.31098) paper by Liu et al.; not their code.
- **Compared with:** [LoRetta](https://doi.org/10.1109/TPAMI.2026.3759282), [LightGlue](https://arxiv.org/abs/2306.13643), [SuperPoint](https://arxiv.org/abs/1712.07629) and
  [ALIKED](https://arxiv.org/abs/2304.03608).
- **Flight:** [PX4](https://px4.io), [Gazebo](https://gazebosim.org), [OpenCV](https://opencv.org).

Meta's DINOv3 licence forbids military use, so RoMa v2 and anything here that uses it may not be used for that.

## Data and licences

- **Code: [MIT](LICENSE).** Trained network: **non-commercial, no military use**, see [docs/MODEL.md](docs/MODEL.md). Images and video that show satellite photos: **non-commercial**, see [docs/MEDIA_LICENSE.md](docs/MEDIA_LICENSE.md).

- Photos: [fMoW](https://github.com/fMoW/dataset), DigitalGlobe. **Non-commercial**, attribution, share-alike.
  Images and videos made from them, including the ones above, carry the same terms.
- Map data © OpenStreetMap contributors, ODbL. Contains modified Copernicus Sentinel data 2017.
- Real drone photos: OpenDroneMap Aukerman, CC0. Aerial photo: USGS, public domain.
- Test photos of experiment 08: [UAV-VisLoc](https://arxiv.org/abs/2405.11936) by Xu et al., CC BY 4.0. Not included here.
- Training photos of experiment 08: fMoW, USGS and 1,934 surveys from [OpenAerialMap](https://openaerialmap.org), each
  credited in [photo_sources.csv](experiments/08_onboard_roma/photo_sources.csv). Not included here.
- Maps and drone surveys of the multi-country test: credited in [experiment 08](experiments/08_onboard_roma/README.md#other-countries).
  Not included here.
- Papers behind the design: [docs/research.md](docs/research.md). Decisions along the way: [STATUS.md](STATUS.md).
