# RoMa v2 made smaller and faster, and better at this one job

2026-12-26. The matcher now takes 18 ms instead of 87 ms on an RTX 4080 and about 1 GB of graphics memory. On 955 real
drone photos it was never tuned on, it located 601 to 613 (three trainings) instead of 362.

**Not measured on a Jetson yet.** The aim is an onboard computer, but every time here is from a desktop graphics card.

## Final test

Three drone flights over China from [UAV-VisLoc](https://zenodo.org/records/24442075), against older satellite maps.
The rules are in [final_test.py](final_test.py) and were fixed before any network saw these photos. Every photo counts.
"Located" means accepted by the navigator's unchanged rule and within 50 m of the recorded place.

| Version | ms | Located | Yunnan (473) | Zhuxi (338) | Huailai (144) | Best guess within 50 m, no rule |
|---|---|---|---|---|---|---|
| Original RoMa v2, setting "fast" | 87 | 362 (38%) | 200 | 151 | 11 | 528 |
| Original RoMa v2, "base" | 124 | 349 (37%) | 188 | 152 | 9 | 531 |
| Original RoMa v2, "precise", its default | 558 | 332 (35%) | 180 | 145 | 7 | 515 |
| Slim, original weights | 42 | 366 (38%) | 203 | 151 | 12 | 530 |
| Slim + small trained encoder | 29 | 603 (63%) | 402 | 155 | 46 | 839 |
| **The same without the finest stages** | **18** | **613 (64%)** | 407 | 159 | 47 | 844 |
| Half the matching layers | 21 | 478 (50%) | 312 | 142 | 24 | 824 |
| Half the layers, no finest stages | 14 | 439 (46%) | 275 | 143 | 21 | 827 |
| Small encoder that only copied RoMa v2 | 18 | 326 (34%) | 196 | 128 | 2 | 464 |
| The same, with as much training time as ours | 18 | 381 (40%) | 240 | 139 | 2 | 550 |
| **Fair copy: trained exactly like ours, but on RoMa v2's answers** | 18 | 417 (44%) | 249 | 154 | 14 | 620 |
| Big encoder, matching stage trained on the true positions | 31 | 610 (64%) | 401 | 162 | 47 | 821 |
| LoRetta (2026) | 96 | 445 (47%) | 297 | 135 | 13 | 708 |
| LightGlue + SuperPoint | | 309 (32%) | 187 | 121 | 1 | 524 |
| LightGlue + ALIKED | | 298 (31%) | 163 | 133 | 2 | 552 |

- Times are from two pictures in memory to matched points, one photo against one map square, all versions taking turns
  ([time_test.py](time_test.py), [time_results.json](time_results.json)). The map is read in advance for our versions. LoRetta can do that only in
  part: its network then takes 67 ms instead of 82, against 17 for ours. The first version of this page gave 97 ms for RoMa v2.
- "Original" is RoMa v2 at its setting "fast", which works at the same picture size as ours. The two slower settings were added later
  ([roma_settings_test.py](roma_settings_test.py)). RoMa v2 picks its points at random, so a repeat can differ by a photo or two.
- The 18 ms version located 258 photos that the original missed; the original located 7 that it missed. The difference
  is 26 points, 95% range 19 to 34.
- No accepted answer was more than 50 m off, for any version.
- **86 photos have wrong labels in the dataset.** No version located any of `06_0099` to `06_0184`. We later searched the map for all of
  them ([label_check.py](label_check.py)). The first 79 (`06_0099` to `06_0177`) each lie closest to the position recorded for the photo exactly six numbers later, at most 29 m from it. `06_0178` was
  not found reliably. The last six lie where the dataset has no record, and six camera file numbers (DSC_0093 to DSC_0098) are missing from its table right there. They stay in the table, because the rules were
  fixed before. Without them every count of located photos is the same, but out of 869: ours 69 to 71%, RoMa v2 42%, LoRetta 51%.
- **The two "wrong maps" were right.** Every photo was also shown a map from at least 400 m away. Almost every version accepted one for
  `06_0165.JPG`, and several also one for `06_0110.JPG`. Both photos are among the 86, and in all 12 versions we
  checked the accepted answers are within 15 m of the place six records later. No version accepted a map
  of the wrong place for any other photo.
- **Many good matches are refused.** The dataset's photos come already turned roughly north, but often 5 to 12 degrees off, and we did not correct that. The rule
  refuses more than 8 degrees or 8% of scale. This refused 141 strong matches within 50 m of the truth for RoMa v2 and 196 to 203 for ours, so all counts are lower than they could be.
- The gain is large where the ground changed since the map was made, and small in Zhuxi, where the map is about as old as the flight.

Per-photo errors are in [results.json](results.json).

![Three real drone photos laid on the map](../../docs/real_photos.jpg)

*From an earlier test on 77 photos in Ohio, which was used during development. Drawn by [figure.py](figure.py).*

## Other countries

165 drone surveys that were not used in training, each at least 2 km from any that was, on the country's own open aerial
photo. Rules in [world.py](world.py), fixed before any matching. "Located" means accepted and within 25 m.

| Version | Europe (94) | USA (71) | France on 2006-2010 maps (19) |
|---|---|---|---|
| Original RoMa v2, setting "fast" | 28 | 23 | 1 |
| Original RoMa v2, "base" | 31 | 26 | 1 |
| Original RoMa v2, "precise" | 29 | 27 | 1 |
| LightGlue + SuperPoint | 41 | 33 | 0 |
| LightGlue + ALIKED | 40 | 24 | 0 |
| LoRetta (2026) | 61 | 46 | 4 |
| Small encoder that only copied, equal training time | 34 | 27 | 1 |
| Fair copy: trained like ours, but on RoMa v2's answers | 36 | 28 | 2 |
| Big encoder, matching stage trained on the true positions | 88 | 66 | 14 |
| **Ours at 18 ms, three trainings** | 83, 83, 83 | 64, 64, 65 | 15, 12, 15 |

No version was more than 25 m off or accepted a wrong map. The surveys come from the same public collection as part of the
training data, so this shows new places, not a new kind of camera. Per-place errors are in
[world_results.json](world_results.json), and the people who flew the surveys are credited in [world_sources.csv](world_sources.csv).
Maps: PDOK (CC BY 4.0), PNOA (CC BY 4.0 scne.es), swisstopo, IGN France, CUZK, GURS, Digitaal Vlaanderen, USGS, and the survey
offices of Bavaria, Lower Saxony, Baden-Wuerttemberg, Hesse, Saxony and Berlin/Brandenburg.

## What was changed

1. **Slim** ([slim.py](slim.py)): the image encoder's last six layers are never used, so they are removed. The map is
   encoded before take-off. Weights are 16-bit. This alone changes almost nothing in the answers.
2. **A small encoder for the live picture** ([student.py](student.py)): DINOv2 ViT-S. It first learns to copy the big
   encoder ([train.py](train.py)), then learns from the true position of each training pair ([train_truth.py](train_truth.py)).
   The second lesson is what made it better than the original: the same training on RoMa v2's own answers gives 417 photos instead of 601. It does as much for the big encoder ([train_big.py](train_big.py)),
   so the small one brings speed, not extra accuracy. It includes pictures hanging over the map's edge and maps
   of lookalike places, where the right answer is "not here".
3. **Fewer matching layers** made it faster but more often wrong in simulated flights, so this was dropped.

Training: 4,230 places, each with two satellite photos from different dates, or a drone survey with a public aerial
photo or with itself. A little over two hours in total on one RTX 4080.

## Read this before quoting the numbers

- **What the true positions are worth.** The fair copy had the same start, kind of training pairs, black edges, views over the map's edge, lookalike maps and
  training time as our second training. Only the lesson differed: RoMa v2's own matches and confidence instead of the true positions and whether the
  answer is right. It located 417 photos, ours 601: 19 points more, 95% range 14 to 25. Elsewhere it located 64 of 165 places, ours 147. The rule for
  this comparison was [committed before the training](https://github.com/nzekenov/visnav/commit/bda3359e47d17a654358b0e513eaabf24e0c8eba). It was trained once and got through 7% fewer steps in the same time.
  It does not separate the lesson on position from the lesson on confidence.
- **The two other copying networks saw easier training pairs**: fewer real drone-to-aerial pairs (13% against 45%), no black edges, no views over the map's edge
  and no lookalike maps. With our harder pairs, loss and schedule, copying
  improves by only 4 points, from 381 to 417 photos.
- **It is specialised.** It was trained for looking down at a map; RoMa v2 and LightGlue were not. This does not show a
  better general matcher.
- **Three training runs.** The table shows the first. Two full repeats with other random starts, without the 79
  share-alike surveys, located 601 and 606 at 18 ms.
- **The acceptance rule was tuned with RoMa v2**, which is unfair to LightGlue. The last column avoids the rule.
- **The recorded positions are rough**, good to about 10 to 25 m, hence the 50 m limit. Within 25 m: 523 against 316.
- Photos were scaled before matching, using the overlap of neighbouring photos and GPS, as a drone could do with its height. The dataset had already
  turned them roughly north.
- Neighbouring photos overlap, so 955 photos are fewer than 955 independent tests.

## Run

```
python data.py; python drones.py                 # training photos
python train.py features 25
python train.py gentle 25 features 0.5 2e-5
python train_truth.py truth1 40 gentle 3e-5
python train_truth.py truth2 40 truth1 3e-5
TARGET=copy python train_truth.py fair1 40 gentle 3e-5   # the fair copy; then fair2 from fair1. Ours was run with SEED=1
python measure.py 512 8                          # time and memory
python links.py ~/Downloads/05.zip 05            # also 06 and 10, downloaded by hand from Zenodo
python final_test.py 512 8:truth2                # looks for the zip files in ~/Downloads
```

`512 8` is the picture side and the stage to stop at. The LightGlue rows need the setup of experiment 06.

## Data and licences

- Training: fMoW (DigitalGlobe, **non-commercial**), OpenAerialMap surveys ([credited here](photo_sources.csv)), USGS aerial photos (public
  domain). The network of the second training is published: [docs/MODEL.md](../../docs/MODEL.md).
- Test: UAV-VisLoc v3, CC BY 4.0. Its satellite tiles come from Google Earth, so none of its pictures are shown here.
