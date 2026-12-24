# Held-out flights

Missions 101 to 112, never used for tuning, flown once each with the code at git tag `frozen-before-held-out`.
A mission succeeds if every stop is passed with a true position error under 25 m and the drone lands within 25 m of home.

Mission 105 with the map needed a second start: in the first attempt the simulator delivered no sensor data within 60 s,
so the drone never took off. No other flight was repeated. The simulator lost no meaningful motion data in any
flight (`imu_coverage` is at least 0.9998 everywhere).

Run: `run.sh` (resumable). Data: `results.json`. `stop3.json` is one development mission with GPS cut at stop 3.

## Camera + map

| Mission | Success | Error at each stop, m | Stops missed | Landed from home, m | Median error, m | Largest error, m | km without GPS |
|---|---|---|---|---|---|---|---|
| 101 | yes | 1.8, 6.2, 2.5, 3.6, 4.9 | 0 | 19.2 | 5.6 | 198.6 | 6.04 |
| 102 | yes | 4.4, 7.0, 9.0, 8.5, 10.6 | 0 | 9.0 | 7.4 | 20.6 | 4.35 |
| 103 | yes | 2.4, 4.1, 3.1, 8.7 | 0 | 4.8 | 5.6 | 10.9 | 3.91 |
| 104 | yes | 7.3, 2.8, 4.0, 7.4 | 0 | 7.9 | 6.7 | 38.6 | 5.21 |
| 105 | yes | 5.3, 5.0, 4.9, 3.2, 10.2 | 0 | 14.8 | 6.2 | 43.5 | 6.39 |
| 106 | yes | 4.6, 3.4, 4.1, 7.6 | 0 | 22.6 | 6.2 | 24.2 | 5.23 |
| 107 | yes | 2.6, 3.2, 4.3, 1.7 | 0 | 4.1 | 3.7 | 18.3 | 6.29 |
| 108 | yes | 5.5, 3.8, 6.0, 8.1 | 0 | 4.9 | 7.5 | 189.9 | 4.21 |
| 109 | yes | 8.8, 7.0, 12.4, 5.4 | 0 | 8.0 | 8.1 | 15.8 | 4.39 |
| 110 | yes | 1.9, 1.8, 8.3 | 0 | 14.7 | 7.5 | 23.3 | 4.06 |
| 111 | yes | 7.1, 4.6, 3.5, 4.9 | 0 | 12.9 | 7.0 | 37.4 | 5.14 |
| 112 | yes | 8.5, 6.2, 1.2 | 0 | 11.2 | 8.0 | 18.1 | 4.01 |

## Camera only, no map

| Mission | Success | Error at each stop, m | Stops missed | Landed from home, m | Median error, m | Largest error, m | km without GPS |
|---|---|---|---|---|---|---|---|
| 101 | no | 59.6, 47.2, 45.8, 59.2, 34.5 | 0 | 10.8 | 36.0 | 64.2 | 5.9 |
| 102 | yes | 12.0, 13.0, 12.4, 19.9, 18.4 | 0 | 17.8 | 14.5 | 23.0 | 4.33 |
| 103 | no | 9.4, 27.1, 32.1, 53.9 | 0 | 48.8 | 42.2 | 53.9 | 3.83 |
| 104 | no | 76.3, 28.1, 33.2, 62.9 | 0 | 69.4 | 61.7 | 78.0 | 5.11 |
| 105 | no | 93.8, 61.2, 43.7, 61.0, 62.4 | 0 | 32.0 | 49.5 | 94.2 | 6.24 |
| 106 | no | 45.7, 26.4, 20.8, 24.0 | 0 | 28.8 | 24.8 | 47.1 | 5.23 |
| 107 | no | 32.1, 22.8, 18.4, 16.4 | 0 | 13.0 | 16.6 | 34.9 | 6.21 |
| 108 | no | 14.2, 12.6, 22.1, 48.5 | 0 | 47.9 | 22.8 | 50.6 | 4.15 |
| 109 | no | 22.9, 31.8, 47.1, 19.0 | 0 | 46.1 | 33.6 | 50.2 | 4.29 |
| 110 | no | 30.9, 36.4, 52.3 | 0 | 37.8 | 37.1 | 52.3 | 4.01 |
| 111 | no | 47.2, 29.3, 32.2, 36.1 | 0 | 52.1 | 33.1 | 52.7 | 5.07 |
| 112 | no | 29.1, 44.0, 60.3 | 0 | 64.6 | 41.6 | 65.3 | 3.96 |

## Plain PX4

| Mission | Success | Error at each stop, m | Stops missed | Landed from home, m | Median error, m | Largest error, m | km without GPS |
|---|---|---|---|---|---|---|---|
| 101 | no | - | 5 | 251.6 | 73.2 | 271.1 | 0.51 |
| 102 | no | - | 5 | 2280.2 | 61.7 | 140.2 | 1.38 |
| 103 | no | 236.1 | 3 | 1425.6 | 111.0 | 282.0 | 0.2 |
| 104 | no | - | 4 | 1262.6 | 115.9 | 313.1 | 0.5 |
| 105 | no | - | 5 | 484.5 | 121.9 | 342.6 | 0.34 |
| 106 | no | - | 4 | 296.5 | 69.4 | 174.3 | 0.14 |
| 107 | no | - | 4 | 1456.3 | 70.3 | 230.0 | 1.22 |
| 108 | no | - | 4 | 1309.8 | 107.0 | 287.7 | 1.2 |
| 109 | no | - | 4 | 1704.1 | 49.3 | 132.4 | 0.39 |
| 110 | no | - | 3 | 2475.7 | 122.5 | 366.7 | 1.18 |
| 111 | no | - | 4 | 197.4 | 124.2 | 323.8 | 1.16 |
| 112 | no | - | 3 | 1273.0 | 64.0 | 278.4 | 0.2 |
