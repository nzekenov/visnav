# Tuning the navigator

One idea per experiment, scored on the six recorded development flights (`visnav.replay`: mean over
flights of the 95th-percentile position error, in metres). Better is kept, equal or worse is reverted.
Only `src/visnav/navigator.py` may change. The held-out flights are never used here.

Method from [karpathy/autoresearch](https://github.com/karpathy/autoresearch); no code from it is used.
Every attempt, including the failed ones, is in `results.tsv`. Run one with `./run.sh "what changed"`.
