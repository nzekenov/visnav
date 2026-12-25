# Can building outlines alone say where a photo was taken?

2026-12-25. Often, yes: with no starting position, 19 of 32 real photos were placed correctly in a 604 km² area
covering Astana, about 7 m off. When the search was confident (12 of 32) it was right every time.

The whole city as a 1 m building map is a 5 MB picture.

![Red: buildings found in the photo. Yellow: OpenStreetMap outlines at the true place.](figure.jpg)

Red is what the detector found, yellow is OpenStreetMap at the photo's true place, for some of the May photos.

## How

1. A ready-made network, [geobase/dinov3s-buildings](https://huggingface.co/geobase/dinov3s-buildings), marks
   buildings in the photo. It was not trained or adjusted for this test.
2. OpenStreetMap buildings are drawn as a picture.
3. The found pattern is slid over every place in the city, within 10° of the compass heading and 5 % of the known scale,
   and scored by normalised correlation. The five best places are refined at 1 m.
4. The answer counts as confident when it beats the second-best place by 0.1.

The photos are real fMoW satellite pictures of 16 places, each photographed in May and in September 2016. The simulator is
not used: its city is built from the same OpenStreetMap data, so testing there would prove nothing.

## Results

32 photos, round view, compass wrong by up to 8°. "Right" means within 50 m.

| Map | View | Search | First guess right | Typical error then | Confident | Confident but wrong | Confident on mirrored photos |
|---|---|---|---|---|---|---|---|
| today | 300 m | whole city | 19 | 6.7 m | 12 | 0 | 0 |
| today | 300 m | within 2 km | 23 | 7.3 m | 15 | 0 | 0 |
| today | 300 m | within 500 m | 23 | 7.3 m | 18 | 0 | 1 |
| today | 200 m | whole city | 13 | 5.9 m | 8 | 0 | 0 |
| today | 200 m | within 500 m | 16 | 6.4 m | 15 | 1 | 1 |
| Sept 2016 | 300 m | whole city | 22 | 8.6 m | 13 | 0 | 0 |
| Sept 2016 | 200 m | whole city | 14 | 9.4 m | 10 | 0 | 0 |

Mirrored photos are a control: the place they show does not exist, so any confident answer is false.

- It fails on leaning skyscrapers, building sites and large pale roofs that the detector misses.
- The city changed a lot in ten years (17 338 buildings mapped in 2016, 49 504 now), yet today's map is only a
  little worse for photos from 2016.

## Limits

- These are satellite photos seen from almost straight above, not drone video. From a low drone, walls show and
  buildings lean more.
- 32 photos of 16 places are few, and two photos of one place are not independent tests.
- The places are fMoW's: malls, hospitals, fountains. Residential blocks that look alike may be harder.
- The 0.1 limit was chosen after seeing a first run on these photos, so "never confidently wrong" is optimistic.
- It is not connected to the navigator.

## Run

    pip install onnxruntime
    curl -L -o data/models/dinov3s-buildings.onnx https://huggingface.co/geobase/dinov3s-buildings/resolve/main/onnx/model.onnx
    cd experiments/07_building_outlines
    python fetch.py; python fetch.py 2016-09-29
    python detect.py
    python locate.py now 300      # map date, view size in metres; needs a GPU
    python figure.py

Data: buildings © OpenStreetMap contributors, ODbL. Photos: fMoW, DigitalGlobe, non-commercial. Detector: CC-BY-4.0, with
a DINOv3 backbone under Meta's own licence.
