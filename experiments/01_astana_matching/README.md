# Can a May view of Astana be located on a September map?

2026-12-24. 16 sites in Astana from fMoW-rgb, each photographed on 2016-05-28 and 2016-09-29 at about 0.34 m.
48 simulated drone views (120 m square, random position and heading) cut from May, matched to the September photo
of the same site, and to a different site to measure false matches. Heading known to about 5 deg, scale within 15%.

| Matcher | Accepted, right place | Median / 90th pct error | Strongest wrong-place score vs typical right-place |
|---|---|---|---|
| SIFT | 36 / 48 | 3.6 / 4.7 m | 0 vs 11 inliers |
| RoMa v2 | 47 / 48 | 3.2 / 3.9 m | 40 vs 2470 inliers |

"Accepted" uses a threshold set just above the strongest wrong-place score in this same test, so it is optimistic.
Errors include a shared offset of about 3 m between the two photos' georeferencing.

Limits: flat crops, not 3D renders or real drone video; same satellite family; only four months apart; the candidate
site is given, so this is not a city-wide search. RoMa v2 took 637 ms per pair on the RTX 4080, including file writes.

Run: `python match.py sift` or `python match.py roma` (needs the `romav2` package and a GPU).
Imagery: fMoW, DigitalGlobe, non-commercial licence in data/astana/fmow/LICENSE.
