# Experiment 09: PiLoT v2 rebuilt from the paper

[PiLoT v2](https://arxiv.org/abs/2606.31098) follows a drone's position by sliding the camera picture over the map
until learned features line up, starting from the previous answer. I found no public code, so this is written from the
paper's text and equations. It is a reduced version and does not reproduce the paper's results.

## Result

Six recorded simulated flights over Astana (development flights, not the final ones), 4,657 frames at 5 a second, in
38 passes of 6 to 34 seconds. The camera sees May, the map shows September. Every pass starts about 5 m off.

**No help from the true position after the start** (`--free`, `--rescue`):

| | median error | within 5 m and 5° | frames over 20 m off |
|---|---|---|---|
| no camera, last position kept | 110.5 m | 2% | 90.2% |
| PiLoT alone, 30 ms a frame | 4.8 m | 52% | 13.5% |
| RoMa v2 once a second, position kept in between | 9.0 m | 20% | 9.7% |
| **PiLoT, corrected by RoMa v2 once a second** | **4.6 m** | **57%** | **3.1%** |

RoMa v2 replaces the position only when it is more than 10 m away. "Position kept" is a low bar: a real drone would
also use its speed estimate.

**The paper's rule**: restart from the true pose after an answer more than 20 m or 20° off.

| | median error | within 5 m and 5° | restarts | ms |
|---|---|---|---|---|
| no camera | 11.9 m | 22% | 441 | – |
| `pilot1` (90 min), one start | 4.7 m, 1.2° | 54% | 80 | 30 |
| `pilot1`, 1,211 starts | 4.6 m, 1.1° | 56% | 143 | 209 |
| `pilot1`, 1,211 starts, no motion sensor or height terms in the solver (each frame still starts from them) | 11.1 m, 4.1° | 25% | 1,060 | 207 |
| `pilot2` (3 h, varied pictures), one start | 4.7 m, 1.1° | 54% | 54 | 30 |
| `pilot2`, 1,211 starts | 4.4 m, 1.0° | 59% | 91 | 209 |

Times are on an RTX 4080. All runs: [results.json](results.json).

## What I learned

- Many starting poses, the paper's main addition, bring little here: slightly more accurate, seven times slower, and
  lost more often than a single start.
- The solver needs the motion sensor and height terms.
- About 3 m of the error is a shift to the north-west that RoMa v2 shows too, at almost every place. The likely cause
  is a small misalignment between the two satellite photos. It is not corrected in any number above.
- The worst place is a building site whose towers grew between the photos, lean differently and cast long shadows.
  RoMa v2 gives no answer in 214 of 370 tries there.
- `pilot2` differs from `pilot1` in both training time and pictures, so its gain has no single proven cause.

## Differences from the paper

- About 4,000 places on one GPU, not 2.4 million pairs on eight.
- Flat ground everywhere, in training and flight. The paper uses real heights; this is probably the largest loss.
- Barometric height instead of a laser range.
- The map piece is cut where the starting guess looks. Tilt errors in training are small, as motion sensors give them.
- Damping in the solver is relative to each unknown's own size.

## Run

```
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test_solver.py   # in this folder
python experiments/09_pilot/train.py pilot2 180
python experiments/09_pilot/fly.py pilot2 --one --rescue
```

`pilot1` was trained before `vary` was added to `train.py`.
