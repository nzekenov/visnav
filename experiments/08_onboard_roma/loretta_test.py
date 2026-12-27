"""LoRetta (Yu et al., TPAMI 2026) through the unchanged final test. Usage: loretta_test.py LORETTA_FOLDER WEIGHTS

Its code is Apache-2.0, its weights are under Meta's DINOv3 licence. It is used as its authors describe: the map is the
reference picture, the drone's view the sensed one, both at 512 pixels, points kept from a matchability of 0.5.
"""

import sys

import cv2
import final_test
import numpy as np
from check import make as _  # noqa: F401  puts the folder of `matchers` on the path

from visnav import matcher


class LoRettaMatcher(matcher.Matcher):
    def __init__(self, weights: str):
        super().__init__(None)
        from loretta.config import get_inference_config
        from loretta.inference.checkpoint import load_checkpoint, resolve_checkpoint
        from loretta.model import LoRetta

        self.net = LoRetta(get_inference_config(enable_amp=True))
        load_checkpoint(self.net, resolve_checkpoint(weights))
        self.net.eval().cuda()

    def _run(self, view, ref):
        import torch
        from loretta.inference.image import image_to_tensor
        from PIL import Image

        sensed, reference = (image_to_tensor(Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)), "cuda")[0] for i in (view, ref))
        batch = {"reference_image": reference, "sensed_image": sensed}
        with torch.inference_mode():
            self.net(batch)
        warp = batch["warp_1"][0].float().permute(1, 2, 0)[2::4, 2::4].reshape(-1, 2).cpu().numpy()
        conf = batch["matchability_1"][0, 0].float()[2::4, 2::4].reshape(-1).cpu().numpy()
        n = batch["matchability_1"].shape[-1]
        g = (np.arange(2, n, 4) + 0.5) / n
        b = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) * ref.shape[1]
        a = (warp + 1) / 2 * view.shape[1]
        keep = np.flatnonzero((conf >= 0.5) & (np.abs(warp).max(1) < 1))
        keep = np.random.default_rng(0).permutation(keep)
        return a[keep], b[keep], conf[keep]


if __name__ == "__main__":
    import matchers

    folder, weights = sys.argv[1:3]
    sys.path.append(f"{folder}/src")
    matchers.make = lambda name: LoRettaMatcher(weights)
    sys.argv = ["final_test.py", "lightglue", "loretta"]  # the test's own way to take another matcher
    final_test.main()
