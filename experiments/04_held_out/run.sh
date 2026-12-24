#!/bin/bash
# Fly every held-out scenario three ways: full navigator, odometry only, no navigator.
# At most two flights with the map at once (GPU memory) and four simulators in total.
# Finished flights are skipped, so it can be stopped and started again.
cd "$(dirname "$0")/../.."
fly() { # seed navigator instance
  run=runs/live_$2_$1
  grep -qs '"imu_coverage"' $run/flight.json && return
  timeout 1100 .venv/bin/python -m visnav.fly --seed $1 --navigator $2 --instance $3 > runs/held_$2_$1.log 2>&1
  # Photos (0.6 GB per flight) do not fit on this disk; one flight, chosen beforehand, keeps them for the video.
  [ $run = runs/live_map_101 ] || find $run/frames -name '*.jpg' -delete
  nice gzip -f $run/px4.ulg
  echo "$1 $2: $(tail -n1 runs/held_$2_$1.log | cut -c1-120)"
}
lane() { # instance navigator seeds...
  i=$1; n=$2; shift 2; for s in "$@"; do fly $s $n $i; done
}
( # the flight the project set out to make: GPS lost at stop 3 (development scenario 3, not counted as held-out)
  grep -qs '"imu_coverage"' runs/stop3/flight.json ||
    timeout 1100 .venv/bin/python -m visnav.fly --seed 3 --cut-after 3 --navigator map --instance 1 --name stop3 > runs/stop3.log 2>&1
  .venv/bin/python -m visnav.evaluate runs/stop3 --save experiments/04_held_out/stop3.json
  lane 1 map 101 102 103 104 105 106 ) &
sleep 20
lane 2 map 107 108 109 110 111 112 &
sleep 20
lane 3 odometry 101 102 103 104 105 106 107 108 109 110 111 112 &
sleep 5
lane 4 none 101 102 103 104 105 106 107 108 109 110 111 112 &
wait
.venv/bin/python -m visnav.evaluate runs/live_*_1?? --save experiments/04_held_out/results.json
