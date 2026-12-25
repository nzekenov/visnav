# Would LightGlue be better than RoMa v2?

2026-12-25. No. LightGlue is lighter and, with SuperPoint, faster, but it recognises fewer real photos and steers
the simulated flights less accurately. The project keeps RoMa v2.

## Real drone photos

The 77 photos, map and position guesses of [experiment 03](../03_real_footage/README.md), shown once with the right
part of the map and once with a wrong part.

| Matcher | Located, project's rule | Located, simple rule | Median / worst error, simple rule |
|---|---|---|---|
| RoMa v2 | 24 | 51 | 13.0 / 24.5 m |
| LightGlue + SuperPoint | 2 | 34 | 12.4 / 21.7 m |
| LightGlue + ALIKED | 0 | 24 | 12.9 / 29.4 m |
| LightGlue + DISK | 0 | 8 | 14.6 / 39.7 m |

- Project's rule: at least 60 agreeing points, and plausible scale, heading and spread. It was tuned for RoMa v2, and
  LightGlue typically finds about 5 agreeing points here, so this column is unfair to it. No wrong place was accepted.
- Simple rule: more agreeing points than that matcher ever gave a wrong place. The limit comes from the same photos,
  so the column is optimistic for every matcher.
- Halving the resolution first did not close the gap (SuperPoint 28, ALIKED 17, DISK 13).
- Experiment 03 reports 25 for RoMa v2. It samples points at random, so one borderline photo changed.

## Recorded simulated flights

The six development flights after GPS loss, replayed with only the matcher changed. Score: 95th percentile position
error, averaged over flights.

| Matcher | Minimum points | Score | Worst error | Time per match | GPU memory |
|---|---|---|---|---|---|
| RoMa v2 | 60 | 18.9 m | 41 m | 89 ms | 1.7 GB |
| LightGlue + SuperPoint | 25 | 20.1 m | 245 m | 47 ms | 1.0 GB |
| LightGlue + SuperPoint | 60 | 22.8 m | 245 m | 47 ms | 1.0 GB |
| LightGlue + ALIKED | 60 | 22.8 m | 42 m | 60 ms | 3.0 GB |
| LightGlue + ALIKED | 25 | 23.3 m | 42 m | 60 ms | 3.0 GB |
| LightGlue + DISK | 60 | 24.9 m | 46 m | 118 ms | 4.5 GB |

With SuperPoint the position jumped by about 190 to 245 m for a few seconds at most in four of the six flights.

The navigator was tuned on these flights with RoMa v2, which favours it. Six flights are few: the gap to SuperPoint with
25 points is within what luck could produce, the jumps are not. Time and memory are for one 800 px view against one
1337 px map patch on an RTX 4080, with up to 4096 keypoints per image.

## Run

    pip install git+https://github.com/cvg/LightGlue
    cd experiments/06_lightglue
    python photos.py superpoint        # or roma, aliked, disk; add 0.5 for half resolution
    python flights.py superpoint 1 25  # matcher, recorded flight, minimum points; needs the recordings in runs/

SuperPoint's weights are for non-commercial use only. Numbers per photo are in `photos_*.json`, per flight in
`flights.json`.
