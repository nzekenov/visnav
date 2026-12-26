"""Memory and time of one version. Usage: measure.py original | measure.py SIDE FINEST [memory limit in GB]"""

import sys
import time

import numpy as np
import torch

from visnav import matcher


def main() -> None:
    args = sys.argv[1:]
    if len(args) > 2:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(float(args[2]) * 1e9 / total)
    om = matcher.OnboardMap()
    if args[0] == "original":
        m = matcher.Matcher(om)
        m.model  # noqa: B018  loads it
    else:
        from slim import SlimMatcher

        m = SlimMatcher(om, side=int(args[0]), finest=int(args[1].split(":")[0]), student=args[1].partition(":")[2])
        for ref, *_ in om.crops:
            with torch.inference_mode():
                m.encode_map(ref)
    ref = om.crops[2][0]
    view = ref[200:1000, 200:1000].copy()
    load, rest = torch.cuda.max_memory_allocated() / 1e9, torch.cuda.memory_allocated() / 1e9
    for _ in range(3):
        a, b, c = m._run(view, ref)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(20):
        torch.cuda.synchronize()
        t = time.perf_counter()
        a, b, c = m._run(view, ref)
        times.append(time.perf_counter() - t)
    err = np.hypot(*(b - a - 200)[c > 0.3].T)
    print(f"{' '.join(args):18} loading peak {load:.2f} GB, at rest {rest:.2f}, peak in use {torch.cuda.max_memory_allocated() / 1e9:.2f}, "
          f"reserved {torch.cuda.max_memory_reserved() / 1e9:.2f}, {1000 * np.median(times):.0f} ms, "
          f"{(c > 0.3).sum()} points, median self-match error {np.median(err):.2f} px")  # fmt: skip


if __name__ == "__main__":
    main()
