# Program: finish the mission without GPS

Instructions for the agent working on this project unattended. Owner's request (2026-12-24): do the
whole job without asking questions, resume after limits, deliver a final result that is fully tested
and evidenced, and use the autoresearch method where it fits.

On every start: read STATUS.md and `git log`, check nothing is already running, continue the first
unfinished step. Update STATUS.md and commit after each step.

## Definition of done

1. **Closed loop:** GPS is cut at stop 3 and the drone finishes the route and lands, using only
   camera, IMU, barometer, compass and the September map. No ground truth reaches the navigator.
2. **Evidence:** at least 10 held-out flights, with different routes, wind, cut points and sensor noise,
   run at real-time speed. Report every flight, including failures, with success rate and a 95% interval.
   Success = whole route flown, true error under 25 m at every stop, landing within 25 m of home.
3. **Baselines on the same flights:** no navigator, and odometry without map fixes.
4. **Planner experiment:** direct routes against routes through photo patches, same start and goal.
   Report the result even if the planner does not help.
5. **Real images:** at least one test on real drone footage with a licence that allows it. If none
   is usable, say so plainly instead of replacing it with simulation.
6. Tests pass, a fresh clone can be rebuilt from the README, and there is a short report with
   figures and a demo video.

## Autoresearch loop (for tuning the navigator)

- Editable: `src/visnav/navigator.py` only. Fixed: the evaluator, recorded flights and score.
- One idea per experiment. Commit, run, log to `experiments/autoresearch/results.tsv`
  (commit, score, status, description). Better: keep. Equal or worse: revert. Simpler at equal score: keep.
- Score only on the development flights. Held-out flights are run once, after tuning ends.
- Stop after 40 experiments, or 10 in a row without improvement.

## Deciding without the owner

- Choose the simplest option that meets the definition of done, and record why in STATUS.md.
- After three failed attempts at one approach, switch approach. If a goal proves impossible, record
  the evidence, finish everything else and report it as not met. Never weaken a goal quietly.
- Every number in the report must come from a file in the repository or a rerunnable command.

## Limits that always apply

- Work only in this folder and the session's temp folder. Local commits only.
- Do not push, publish, message anyone, spend money, use sudo, or change system settings.
- Do not delete anything this project did not create. Keep at least 15 GB of disk free.
- Use data only as its licence allows. fMoW is non-commercial.
