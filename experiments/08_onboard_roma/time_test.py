"""Time per photo of all matchers side by side, on one computer. Usage: time_test.py LORETTA_FOLDER WEIGHTS

"Whole" is from two pictures in memory to matched points, as used in the tests. "Network" leaves out preparing the pictures and
choosing points, which are not the methods' own. Versions take turns in random order, so that a warm card or a slow moment
does not favour one. LoRetta is also timed with its map features (DINOv3) computed in advance. Its other encoder (VGG) reads the map
after aligning it with the live picture, so that part cannot be.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from loretta_test import LoRettaMatcher
from slim import SlimMatcher

from visnav import matcher

ROUNDS, WARM = 40, 6


def main() -> None:
    folder, weights = sys.argv[1:3]
    sys.path.append(f"{folder}/src")
    om = matcher.OnboardMap()
    ref = om.crops[2][0]
    view = ref[200:1000, 200:1000].copy()
    rgb = [torch.from_numpy(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)).cuda().permute(2, 0, 1)[None].float() / 255 for i in (view, ref)]

    original = matcher.Matcher(om)
    versions = {"RoMa v2": (lambda: original._run(view, ref), lambda: original.model.match(*rgb))}
    for setting in ("base", "precise"):  # "RoMa v2" alone is its setting "fast"
        other = matcher.Matcher(om)
        other.model.apply_setting(setting)
        versions[f"RoMa v2 {setting}"] = (lambda o=other: o._run(view, ref), lambda o=other: o.model.match(*rgb))
    for name, finest, student in (("large encoder, map in advance, to stride 4", 4, ""), ("large encoder, map in advance", 8, ""),
                                  ("ours, to stride 4", 4, "s1truth2"), ("ours", 8, "s1truth2"),
                                  ("ours, half the matching layers", 8, "short2")):  # fmt: skip
        m = SlimMatcher(om, None, 512, finest, True, student)
        _, features = m.encode_map(ref)
        a, b, fb = m.picture(view), m.picture(ref), [f.cuda() for f in features]

        def net(m=m, a=a, b=b, fb=fb):
            with torch.autocast("cuda", torch.bfloat16):
                return m.warp(a, b, m.see(a), list(fb))

        versions[name] = (lambda m=m: m._run(view, ref), net)

    lo = LoRettaMatcher(weights)
    from loretta.inference.image import image_to_tensor
    from PIL import Image

    sensed, reference = (image_to_tensor(Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)), "cuda")[0] for i in (view, ref))
    extractor, forward = lo.net.dinov3_feature_extractor, lo.net.dinov3_feature_extractor.forward
    with torch.inference_mode():
        known = forward(lo.net._prepare_dinov3_images(reference, sensed)[0])

    def loretta(advance: bool):
        calls = iter((0, 1))  # the network reads the map first, then the live picture
        extractor.forward = (lambda x: known if next(calls) == 0 else forward(x)) if advance else forward
        batch = {"reference_image": reference, "sensed_image": sensed}
        lo.net(batch)
        return batch["warp_1"]

    def whole():
        extractor.forward = forward
        return lo._run(view, ref)

    versions["LoRetta"] = (whole, lambda: loretta(False))
    versions["LoRetta, map in advance"] = (None, lambda: loretta(True))

    times = {(n, k): [] for n, pair in versions.items() for k, f in zip(("whole", "network"), pair, strict=True) if f}
    rng = np.random.default_rng(0)
    with torch.inference_mode():
        print("LoRetta's answer changes with the map in advance by at most", float((loretta(False) - loretta(True)).abs().max()))
        for r in range(WARM + ROUNDS):
            for i in rng.permutation(len(times)):
                name, kind = key = list(times)[i]
                torch.cuda.synchronize()
                t = time.perf_counter()
                versions[name][kind == "network"]()
                torch.cuda.synchronize()
                if r >= WARM:
                    times[key].append(1000 * (time.perf_counter() - t))
    out = {}
    for (name, kind), t in times.items():
        q = np.percentile(t, [50, 10, 90])
        out.setdefault(name, {})[f"{kind}_ms"] = [round(float(x), 1) for x in q]
        print(f"{name:44}{kind:9}{q[0]:6.1f} ms  (middle 80%: {q[1]:.1f} to {q[2]:.1f})")
    out["about"] = f"median, 10th and 90th percentile of {ROUNDS} runs; {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}"
    (Path(__file__).parent / "time_results.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
