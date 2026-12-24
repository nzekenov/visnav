# visnav: finishing a drone mission after GPS is jammed

A PX4 drone flies over central Astana, loses GPS mid-mission, and has to finish using its
camera, motion sensors and an out-of-date satellite map.

![Baseline flights](docs/baseline.jpg)

## Status

- [x] Photo-based 3D world of central Astana in Gazebo, with PX4 v1.18 flying in it
- [x] Baseline: what PX4 does when GPS disappears
- [x] Map matching on simulated flight frames (offline)
- [ ] Visual odometry between photo patches
- [ ] Particle filter feeding position fixes to PX4, closing the loop
- [ ] Planner that routes by where the drone can locate itself
- [ ] Tests on real drone footage

## Results so far (2026-12-24, calm air)

| Flight | Outcome | PX4's position error |
|---|---|---|
| With GPS | 5.7 km route finished, landed at home | 1.2 m median, 1.5 m max |
| GPS cut at the third stop | Mission abandoned after 4 s, landed 1.2 km from the cut | 9.1 km at touchdown |

Map matching with RoMa v2 on 60 frames from the GPS flight, starting from a guess up to 60 m off in
each direction: 60 of 60 located, 3.7 m median and 5.0 m 90th-percentile error, and none of 15
wrong-place tests accepted. This is not yet connected to the drone.

## How the test stays honest

- The ground shows photos from **28 May 2016**; the onboard map holds photos from **29 September 2016**.
- Photos exist for 8 separate patches (6.6% of the area). Everything between them is generated from
  OpenStreetMap and Sentinel-2 colours, and is **never** in the map. A test enforces this.

Known limits: photo patches are flat, so tall buildings there show no parallax; most building heights
are guesses; terrain is flat; there is no wind yet; matching uses true attitude plus noise.

## Run it

Needs Linux, Docker, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). No sudo or NVIDIA Container Toolkit.

```bash
uv sync
docker build -t visnav-sim sim
uv run python -m visnav.fetch osm && uv run python -m visnav.fetch sentinel
uv run python -m visnav.build_world
uv run python -m visnav.fly --name with_gps --limit 220
uv run python -m visnav.fly --name gps_cut --cut-after 3 --limit 150
uv run python -m visnav.score with_gps gps_cut
env -u PYTHONPATH uv run pytest      # PYTHONPATH from ROS 2 breaks pytest
```

The fMoW photos must be in `data/astana/fmow/`; a download script is still to be written.

## Data and licences

- Photos: [fMoW](https://github.com/fMoW/dataset), DigitalGlobe. **Non-commercial**, attribution, share-alike.
  Images made from them, including the one above, carry the same terms.
- Map data © OpenStreetMap contributors, ODbL. Contains modified Copernicus Sentinel data 2017.
- Research behind the design: [docs/research.md](docs/research.md)
