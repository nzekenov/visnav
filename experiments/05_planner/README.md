# Does planning through photo patches help?

Six start and goal pairs, chosen by the rule in `cases.py` before any flight. GPS is cut at the start point. Each pair is
flown straight and through the photo patches the planner picks, with the same wind and camera flaws.

| Case | Largest error, straight | Largest error, patches | Error at goal, straight | Error at goal, patches | Distance |
|---|---|---|---|---|---|
| 1 | 65.7 m | 17.7 m | 65.7 m | 1.0 m | +39% |
| 2 | 8.4 m | 10.1 m | 8.3 m | 8.9 m | +24% |
| 3 | 49.4 m | 30.0 m | 49.4 m | 30.0 m | +49% |
| 4 | 6.1 m | 16.3 m | 2.8 m | 2.3 m | +2% |
| 5 | 39.9 m | 22.7 m | 39.9 m | 9.5 m | +8% |
| 6 | 36.2 m | 10.6 m | 36.2 m | 8.2 m | +20% |

The detour was better in four of six cases. Limits: six pairs is a small sample, the rule only picks pairs where the
planner predicts a benefit, and the arrival point counts as reached within PX4's 15 m radius.

Run: `python run.py fly`, then `python run.py judge`. Data: `results.json`.
