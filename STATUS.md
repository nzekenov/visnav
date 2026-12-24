# Status

Updated: 2026-12-25

| Step | State |
|---|---|
| 1. World, baseline flights, offline matching | done (d0c9265) |
| 2. Flight recordings with camera, attitude, barometer; replay evaluator | in progress |
| 3. Navigator: odometry, map fixes, particle filter | to do |
| 4. Autoresearch tuning on development flights | to do |
| 5. Closed loop into PX4 | to do |
| 6. Held-out flights and baselines | to do |
| 7. Planner experiment | to do |
| 8. Real drone images | to do |
| 9. Report, video, fresh-clone check | to do |

## Decisions

- Autoresearch: the method is used, not the code (it trains language models and has no licence file).
- Motion between patches: planar tracking of a downward camera with PX4 attitude and barometric
  height, instead of a full VIO package. The ground is nearly flat from 120 m, so this is simpler.
- Tuning runs on recorded flights, not live ones, so one experiment takes about a minute.
