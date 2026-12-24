# Status

Updated: 2026-12-25

| Step | State |
|---|---|
| 1. World, baseline flights, offline matching | done (d0c9265) |
| 2. Flight recordings with camera, attitude, barometer; replay evaluator | in progress: seeds 1-5 flying, seed 6 and both baselines still to fly |
| 3. Navigator: odometry, map fixes, particle filter | written, needs scoring on the new recordings |
| 4. Autoresearch tuning on development flights | to do |
| 5. Closed loop into PX4 | written (`live.py`, `fly.py --seed N --navigator map`), not flown yet |
| 6. Held-out flights and baselines | to do |
| 7. Planner experiment | planner written (`planner.py`), experiment to do |
| 8. Real drone images | CC0 flights downloading to `data/real/`; map from USGS NAIP |
| 9. Report, video, fresh-clone check | to do |

## Decisions

- Autoresearch: the method is used, not the code (it trains language models and has no licence file).
- Motion between patches: planar tracking of a downward camera with PX4 attitude and barometric
  height, instead of a full VIO package. The ground is nearly flat from 120 m, so this is simpler.
- Tuning runs on recorded flights, not live ones, so one experiment takes about a minute.
- All flights run at real-time speed, at most 5 at once. Faster or more, and PX4 loses motion samples,
  which corrupts its heading. `flight.json` records `imu_coverage`; flights under 0.995 do not count.
- Compass: Gazebo's sensor is wrong when tilted, so PX4's own compass simulation is used. PX4's
  defaults then ignore the compass in cruise; two settings in `simulator.py` keep it in use. This
  assumes no magnetic disturbance, which real flights near power lines or steel do not guarantee.
  Results from before 2026-12-25 used the faulty compass and must not be reported.
- Real footage: UAV-VisLoc is not used (academic research only, Google Earth maps). OpenDroneMap
  flights released as CC0 and public-domain USGS photos are.
