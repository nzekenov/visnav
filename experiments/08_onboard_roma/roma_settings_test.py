"""The original RoMa v2 at its other official settings, through the unchanged tests.

"original" in all results is RoMa v2 at its setting "fast" (512 pixels). "base" uses 640 and "precise", its default, 800 and
1280 in both directions. Added on 2026-12-27, after the other results were known, because a slower setting could be better.
Usage: roma_settings_test.py final|world fast|base|precise
"""

import importlib
import sys

from check import make as _  # noqa: F401  puts the folder of `matchers` on the path

from visnav import matcher


class Setting(matcher.Matcher):
    def __init__(self, name: str):
        super().__init__(None)
        self.model.apply_setting(name)
        print(name, self.model.H_lr, self.model.H_hr, self.model.bidirectional, file=sys.stderr)


if __name__ == "__main__":
    test, name = sys.argv[1:3]
    module = importlib.import_module(f"{test}_test")
    import matchers

    matchers.make = lambda _name: Setting(name)
    sys.argv = [f"{test}_test.py", "lightglue", f"roma_{name}"]  # the tests' own way to take another matcher
    module.main()
