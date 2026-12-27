# The compact matcher: what it is, how good it is, and its licence

`visnav_compact_encoder.pt` (50 MB, 25 million parameters) reads the live drone view in place of RoMa v2's large image encoder.
The large encoder reads the map before take-off, and RoMa v2's own matching stage, unchanged, compares the two.

**Download:** [release compact-v1](https://github.com/nzekenov/visnav/releases/tag/compact-v1), or let `visnav.locate` fetch it.
**Use:** see [Locate your own photo](../README.md#locate-your-own-photo).

## Results of this exact network

Three trainings were done. This is the second, chosen for release before its results were known because it uses no share-alike
photos. It is not the best-scoring one.

| Test | This network | All three trainings | Original RoMa v2 | LoRetta (2026) |
|---|---|---|---|---|
| 955 real drone photos over China, located within 50 m | 601 (63%) | 601 to 613 | 362 (38%) | 445 (47%) |
| 165 unseen places in Europe and the USA, within 25 m | 147 (89%) | 147 to 148 | 51 (31%) | 107 (65%) |
| Wrong maps accepted | 0 | 0 | 0 | 0 |
| Time per photo and map square, RTX 4080 | 18 ms | 18 ms | 87 ms | 96 ms |

RoMa v2 was run at its setting "fast" (512 pixels). Its slower settings "base" and "precise" located 349 and 332 of the 955 photos
and 57 and 56 of the 165 places. The dataset gives 86 of the 955 photos a wrong position, so no version could locate them. Two accepted maps that first counted as wrong turned out to show the
right place of such photos. No accepted answer was further off than the limit in the table. Rules, every per-photo error and more comparisons are in
[experiment 08](../experiments/08_onboard_roma/README.md). These numbers were measured with the scripts there. `visnav.locate`
uses the same network and the same rule for accepting an answer, but searches a whole map.

## Limits

- Only for photos looking straight down (within about 10 degrees), with roughly known scale and heading, by day.
- `visnav.locate` gives the place in the middle of the photo, not the drone's position. On 24 located photos from Ohio, tilted by up to 14
  degrees, the median distance to the drone's GPS was 15 m, and 9 m after correcting for the tilt.
- Not tested on snow, night, fog or thermal cameras. Water, forest and bare fields are often refused.
- Trained for overhead photos only. It is not a better general matcher than RoMa v2.
- RoMa v2's large encoder improves as much when its matching stage gets the same training. The small one brings speed.
- Never flown on a real drone, and not timed on an onboard computer. Do not rely on it for safety.

## Training

DINOv2 ViT-S/14 with a small head. It first copies RoMa v2's features and answers, then learns from the true position of
each photo pair, including maps where the right answer is "not here". The data were fMoW satellite photos, OpenAerialMap drone surveys under CC BY and
CC BY-NC ([credited one by one](../experiments/08_onboard_roma/photo_sources.csv)) and USGS aerial photos.

## Licence

- What this project added: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit "Nurassyl Zekenov, visnav"
  with a link to this repository. Non-commercial, because fMoW allows only that.
- The network learned from RoMa v2, which contains DINOv3, so Meta's [DINOv3 License](DINOV3_LICENSE.md) applies too. It
  forbids, among other things, **military and warfare purposes**.
- It started from [DINOv2](https://github.com/facebookresearch/dinov2) (Apache-2.0, © Meta Platforms) and was modified by training.

## Citing

Please cite this project ([doi:10.5281/zenodo.25677390](https://doi.org/10.5281/zenodo.25677390)) and RoMa v2 ([arXiv:2511.15706](https://arxiv.org/abs/2511.15706)).
