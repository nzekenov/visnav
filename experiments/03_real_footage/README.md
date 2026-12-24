# Test on real drone photos

Can the same matcher and the same acceptance rule locate **real** photos, not simulated ones?

- Photos: 77 pictures of Aukerman Park, Ohio, taken 29 June 2016 by a senseFly fixed-wing drone at
  about 100 m. Released as CC0 by OpenDroneMap.
- Map: USGS National Map aerial photo of the same place (public domain), another camera and date.
- Position guess: wrong by up to 60 m east and north. Truth: the GPS tag in each photo, which has
  a few metres of error of its own.

| | |
|---|---|
| Photos located | 25 of 77 |
| Error of those | 9.5 m median, 17.6 m 90th percentile, 23.8 m worst |
| Accepted when shown the wrong part of the map | 0 of 77 |

What this shows: the matching works on real pictures, and the acceptance rule never accepted a wrong place.
What it does not show: real flight. These are single photos from another aircraft, at lower
height, over a park rather than a city. The camera's quarter-turn mounting was not documented, so it was
picked using 6 of the 77 photos. Nothing else was tuned on this data.

These numbers are for the final navigator. An earlier version with a looser rule on how widely the matching points
must be spread (10 m instead of 15 m) located 35 of 77, also with no wrong place accepted. The rule was tightened
during tuning on simulated flights, not because of this test.

Two thirds of the photos were refused. Refusing is safe for the navigator, which carries on by camera
odometry until the next fix, but real flights would get fixes less often than simulated ones do.

Run: `python experiments/03_real_footage/run.py` (downloads the photos and the map, needs a GPU).
Numbers per photo are in `results.json`.
