# Status

Updated: 2026-12-25

| Step | State |
|---|---|
| 1. World, baseline flights, offline matching | done (d0c9265) |
| 2. Flight recordings with camera, attitude, barometer; replay evaluator | done: six development flights |
| 3. Navigator: odometry, map fixes, particle filter | done |
| 4. Autoresearch tuning on development flights | done: 19 experiments, stopped after 10 in a row without gain; score 51.7 to 18.9 m |
| 5. Closed loop into PX4 | works: three development flights out of three succeeded with the final code or the one before it |
| 6. Held-out flights and baselines | flying since 2026-12-25 01:50: `experiments/04_held_out/run.sh` (resumable; just start it again). Code frozen at tag `frozen-before-held-out` |
| 7. Planner experiment | `experiments/05_planner/run.py`, not started |
| 8. Real drone images | done: `experiments/03_real_footage/` |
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
- Navigator frozen after tuning. One later change, not a tuning step: blind below 3 m it assumes no sideways
  motion, because the first live flight tipped over at touchdown. The replay score is the same with it.
- Rejected after an offline check: cancelling PX4's heading wander with the turn seen by the camera
  (120 s wander 0.88 to 0.81 deg at best, worse on some flights).
- Google Earth imagery is not used: its terms do not allow storing it or analysing it automatically.
- Planner experiment uses random start and goal points (rule in `cases.py`, fixed before flying). Between
  photo patches there is one large gap, so routes from patch to patch would all test the same detour.
- Known weakness found in the held-out flights (101 and 108), deliberately not fixed during them: approached from
  the west, the symmetrical square `fountain_900` can match about 200 m off, and one such match is believed for 1 to 4 s
  although it contradicts a confident position. Requiring a second agreeing match was tried in tuning (experiment 3)
  and scored worse there, because none of the development flights showed this.
