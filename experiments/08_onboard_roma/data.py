"""Download training photos: fMoW satellite pictures worldwide, two dates of each place, none from Kazakhstan.

Non-commercial licence, like the rest of the project's fMoW data. Each photo is cut to its middle and saved at 0.35 m
per pixel. Usage: data.py [places per category]
"""

import io
import json
import random
import re
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from visnav.area import ROOT

HOST = "https://spacenet-dataset.s3.amazonaws.com/"
BASE = "Hosted-Datasets/fmow/fmow-rgb/train/"
OUT = ROOT / "data/fmow_train"
GSD, SIDE = 0.35, 900
SKIP_COUNTRIES = {"KAZ"}


def get(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "visnav/0.1"}), timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
    raise AssertionError


def listing(prefix: str, after: str = "") -> list[tuple[str, int]]:
    q = {"list-type": 2, "prefix": prefix, "max-keys": 1000, **({"start-after": after} if after else {})}
    text = get(HOST + "?" + urllib.parse.urlencode(q)).decode()
    return [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", text)]


def category(name: str, places: int) -> int:
    """Take places from random parts of the category's list."""
    rng, done, tried = random.Random(name), 0, set()
    for _ in range(12):
        start = f"{BASE}{name}/{name}_{rng.randint(0, 999)}"
        sites = defaultdict(list)
        for k, size in listing(f"{BASE}{name}/", start):
            if k.endswith("_rgb.jpg") and 60_000 < size < 1_500_000:
                sites[k.rsplit("/", 2)[1]].append(k)
        for site, keys in list(sites.items())[1:-1]:
            if done == places:
                return done
            if site in tried or len(keys) < 2:
                continue
            tried.add(site)
            done += place(site, rng.sample(keys, len(keys)))
    return done


def place(site: str, keys: list[str]) -> bool:
    good = []
    for k in keys[:5]:
        meta = json.loads(get(HOST + urllib.parse.quote(k[:-3] + "json")))
        if meta.get("country_code") in SKIP_COUNTRIES:
            return False
        if meta["gsd"] < 0.62 and meta.get("cloud_cover", 0) < 10:
            good.append((k, meta))
        if len(good) == 2:
            break
    if len(good) < 2:
        return False
    images = []
    for k, meta in good:
        img = Image.open(io.BytesIO(get(HOST + urllib.parse.quote(k)))).convert("RGB")
        s = meta["gsd"] / GSD
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.BICUBIC)
        images.append(img)
    w = min(SIDE, *(i.width for i in images))
    h = min(SIDE, *(i.height for i in images))
    if min(w, h) < 560:
        return False
    for n, img in enumerate(images):
        x, y = (img.width - w) // 2, (img.height - h) // 2
        img.crop((x, y, x + w, y + h)).save(OUT / f"{site}_{n}.jpg", quality=90)
    return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    places = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    text = get(HOST + "?" + urllib.parse.urlencode({"list-type": 2, "delimiter": "/", "prefix": BASE})).decode()
    names = [p.rstrip("/").rsplit("/", 1)[1] for p in re.findall(r"<Prefix>([^<]+/train/[^<]+)</Prefix>", text)]
    with ThreadPoolExecutor(24) as pool:
        got = list(pool.map(lambda n: category(n, places), names))
    print(sum(got), "places,", len(list(OUT.glob("*.jpg"))), "photos;", dict(zip(names, got, strict=True)))


if __name__ == "__main__":
    main()
