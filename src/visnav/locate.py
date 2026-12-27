"""Say where a drone photo was taken, from the photo and a satellite or aerial map. Works on any place.

    from visnav.locate import Locator
    locator = Locator()
    area = locator.open_map("map.tif")                      # or an image with metres_per_pixel=0.3, north up
    fix = locator.locate("photo.jpg", area, width_m=130, heading=35)
    print(fix)                                              # None when unsure

The photo must look down (within about 10 degrees), and its width on the ground and compass heading must be roughly
known: within 8 % and 8 degrees. The answer is the place in the middle of the photo. A tilted camera looks beside the
drone, so correct for tilt to get the drone's own position. The network is the compact RoMa v2 of experiment 08.

Usage: python -m visnav.locate PHOTO MAP --width-m 130 --heading 35 [--metres-per-pixel 0.3] [--out picture.jpg]
"""

import argparse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from visnav.navigator import FIX_TOLERANCE_M, Navigator

NAME = "visnav_compact_encoder.pt"
URL = f"https://github.com/nzekenov/visnav/releases/download/compact-v1/{NAME}"
SIDE, GSD, VIEW_M, TILE_M, STEP_M = 512, 0.25, 150.0, 315.0, 110.0
USED_LAYERS = 18  # of RoMa v2's image encoder; the other six do nothing


@dataclass
class Fix:
    """The photo's middle on the map."""

    x: float  # map pixel, to the right
    y: float  # map pixel, down
    east: float  # metres from the map's middle
    north: float
    matches: int  # agreeing points
    turn_deg: float  # how far the given heading was off
    lat: float | None = None
    lon: float | None = None


@dataclass
class Area:
    """A north-up map, cut into overlapping squares that the network has already read."""

    image: np.ndarray
    metres: np.ndarray  # metres per pixel, east and north
    crs: object
    transform: object
    tiles: list  # middle east, middle north, small picture, features


class Locator:
    def __init__(self, weights: str | Path | None = None, device: str | None = None):
        import torch
        from romav2 import RoMaV2

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        half = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported(False) else torch.float16
        self.dtype = half if self.device == "cuda" else torch.float32
        net = RoMaV2()
        del net.f.blocks[USED_LAYERS:], net.refiners, net.refiner_features
        self.matcher, self.big = net.matcher.eval().to(self.device), net.f.eval().to(self.device, self.dtype)
        if self.device == "cuda":
            exact = {k: v.clone() for k, v in self.matcher.state_dict().items() if "omega" in k}
            self.matcher.to(self.dtype)
            for m in self.matcher.modules():
                if "Norm" in type(m).__name__:
                    m.float()
            for k, v in exact.items():  # position frequencies do not survive rounding
                owner, _, name = k.rpartition(".")
                getattr(self.matcher.get_submodule(owner), name).data = v
        self.small = _encoder(torch, weights or _download()).eval().to(self.device, self.dtype)

    def open_map(self, source, metres_per_pixel: float | None = None) -> Area:
        """source: GeoTIFF path, image path, or BGR array. Without metres_per_pixel the file must be georeferenced."""
        crs = transform = None
        if isinstance(source, np.ndarray):
            img = source
        elif metres_per_pixel is not None:
            img = _read(source)
        else:
            import rasterio

            with rasterio.open(source) as f:
                if f.crs is None or f.transform.b or f.transform.d:
                    raise ValueError("the map is not a north-up georeferenced file: give metres_per_pixel")
                img, crs, transform = np.dstack(f.read((3, 2, 1))), f.crs, f.transform
            if img.dtype != np.uint8:
                raise ValueError("the map must have 8-bit colours")
        if transform is not None:
            metres = _pixel_metres(crs, transform, img.shape)
        elif metres_per_pixel is not None:
            metres = np.full(2, float(metres_per_pixel))
        else:
            raise ValueError("give metres_per_pixel")
        size = np.array(img.shape[1::-1]) * metres
        # Squares lie close enough that the middle of any photo is at most 55 m from the middle of one.
        axes = [np.linspace(-r, r, int(np.ceil(2 * r / STEP_M)) + 1) if (r := (s - TILE_M) / 2) > 0 else [0.0] for s in size]
        area = Area(img, metres, crs, transform, [])
        for n in axes[1]:
            for e in axes[0]:
                area.tiles.append((float(e), float(n), *self._encode_map(self._square(area, e, n))))
        return area

    def locate(self, photo, area: Area, width_m: float, heading: float) -> Fix | None:
        """width_m: ground covered by the photo's width. heading: compass direction of the photo's top, in degrees."""
        torch, view = self.torch, view_of(photo, width_m, heading)
        found = None
        with torch.inference_mode():
            a = self._picture(view)
            fa = self.small(a.to(self.dtype))
            for east, north, b, fb in area.tiles:
                pa, pb, conf = self._match(a, b, fa, fb)
                pa, pb = (pa - 0.5) * VIEW_M * [1, -1], (pb - 0.5) * TILE_M * [1, -1] + [east, north]
                cv2.setRNGSeed(0)
                fix = Navigator._solve(None, pa.astype(np.float32), pb.astype(np.float32), conf)
                if fix is None:
                    continue
                (e, n), turn = fix
                cv2.setRNGSeed(0)  # the same fit again, to count the points that agree
                good = conf > 0.3
                _, inliers = cv2.estimateAffinePartial2D(pa[good].astype(np.float32), pb[good].astype(np.float32),
                                                         ransacReprojThreshold=FIX_TOLERANCE_M, maxIters=2000)  # fmt: skip
                agree = int(inliers.sum())
                if found is None or agree > found.matches:
                    x, y = np.array([e, -n]) / area.metres + np.array(area.image.shape[1::-1]) / 2
                    found = Fix(float(x), float(y), float(e), float(n), agree, -float(np.degrees(turn)))
        if found and area.transform is not None:
            from pyproj import Transformer

            to = Transformer.from_crs(area.crs, 4326, always_xy=True)
            found.lon, found.lat = to.transform(*(area.transform * (found.x, found.y)))
        return found

    def draw(self, photo, area: Area, fix: Fix, width_m: float, heading: float) -> np.ndarray:
        """The photo laid on the map, for checking by eye."""
        img, out = _read(photo), area.image.copy()
        h, w = img.shape[:2]
        t, s = np.radians(heading + fix.turn_deg), width_m / w
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) * s / area.metres[:, None]
        M = np.column_stack([R, [fix.x, fix.y] - R @ [w / 2, h / 2]])
        laid, on = (cv2.warpAffine(i, M, out.shape[1::-1], flags=cv2.INTER_AREA) for i in (img, np.full((h, w), 255, np.uint8)))
        out[on > 127] = laid[on > 127]
        edge = (np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ M[:, :2].T + M[:, 2]).round().astype(np.int32)
        return cv2.polylines(out, [edge], True, (0, 220, 255), max(2, out.shape[1] // 300), cv2.LINE_AA)

    # --- the network ------------------------------------------------------------------------

    def _square(self, area: Area, east: float, north: float) -> np.ndarray:
        n = round(TILE_M / GSD)
        k = GSD / area.metres
        mid = np.array([east, -north]) / area.metres + np.array(area.image.shape[1::-1]) / 2 - 0.5
        M = np.array([[k[0], 0, mid[0] - k[0] * (n - 1) / 2], [0, k[1], mid[1] - k[1] * (n - 1) / 2]])
        return cv2.warpAffine(area.image, M, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _picture(self, bgr):
        F = self.torch.nn.functional
        rgb = self.torch.from_numpy(bgr[:, :, ::-1].copy()).to(self.device).permute(2, 0, 1)[None].float() / 255
        return F.interpolate(rgb, size=(SIDE, SIDE), mode="bicubic", align_corners=False, antialias=True)

    def _encode_map(self, bgr):
        with self.torch.inference_mode():
            img = self._picture(bgr)
            return img, self.big(img.to(self.dtype))

    def _match(self, a, b, fa, fb):
        """Matched points as fractions of the two pictures, on a grid of 64 by 64, weakest left out."""
        torch = self.torch
        with torch.autocast(self.device, self.dtype, enabled=self.device == "cuda"):
            out = self.matcher(list(fa), list(fb), img_A=a, img_B=b, bidirectional=False)
        warp, conf = out["warp_AB"][0].float().cpu().numpy(), out["confidence_AB"][0, ..., 0].float().sigmoid().cpu().numpy()
        n = warp.shape[0]
        i = np.arange(n // 64 // 2, n, max(1, n // 64))
        w, c = warp[i][:, i].reshape(-1, 2), conf[i][:, i].reshape(-1)
        u, v = np.meshgrid((i + 0.5) / n, (i + 0.5) / n)
        keep = (c > 0.05) & (np.abs(w).max(1) < 1 - 1 / n)
        pa, pb, c = np.column_stack([u.ravel(), v.ravel()])[keep], ((w + 1) / 2)[keep], c[keep]
        order = np.random.default_rng(0).permutation(len(c))[:1500]
        return pa[order], pb[order], c[order]


def view_of(photo, width_m: float, heading: float) -> np.ndarray:
    """The photo turned north up at the network's scale, black around it."""
    img, n = _read(photo), round(VIEW_M / GSD)
    k = width_m / img.shape[1] / GSD
    if k < 1:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        k = width_m / img.shape[1] / GSD
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -heading, k)
    M[:, 2] += [(n - w) / 2, (n - h) / 2]
    return cv2.warpAffine(img, M, (n, n), flags=cv2.INTER_LINEAR)


def _read(source) -> np.ndarray:
    if isinstance(source, np.ndarray):
        return source
    img = cv2.imread(str(source))
    if img is None:
        raise FileNotFoundError(f"cannot read the picture {source}")
    return img


def _pixel_metres(crs, transform, shape) -> np.ndarray:
    """Size of a pixel in the middle of the map, whatever the file's own units are."""
    from pyproj import CRS, Geod, Transformer

    to, geod = Transformer.from_crs(CRS.from_user_input(crs), 4326, always_xy=True), Geod(ellps="WGS84")
    x, y = shape[1] / 2, shape[0] / 2
    at = [to.transform(*(transform * p)) for p in ((x - 50, y), (x + 50, y), (x, y - 50), (x, y + 50))]
    return np.array([geod.inv(*at[0], *at[1])[2], geod.inv(*at[2], *at[3])[2]]) / 100


def _download() -> Path:
    file = Path.home() / ".cache/visnav" / NAME
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.rename(file)
    return file


def _encoder(torch, weights):
    """DINOv2 ViT-S with a small head that gives the two feature maps RoMa v2's matcher expects."""
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.vit = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=False, verbose=False)
            self.vit.mask_token = None
            self.head = nn.Sequential(nn.Linear(3 * self.vit.embed_dim, 1024), nn.GELU(), nn.Linear(1024, 2048))
            self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
            self.register_buffer("std", torch.ones(1, 3, 1, 1))

        def forward(self, img):
            n = img.shape[-1] // 16
            x = nn.functional.interpolate(img.float(), size=(n * 14, n * 14), mode="bilinear", align_corners=False,
                                          antialias=True).to(img.dtype)  # fmt: skip
            out = self.vit.get_intermediate_layers((x - self.mean) / self.std, n=[5, 8, 11])
            y = self.head(torch.cat(out, -1)).reshape(len(img), n, n, 2048)
            return [y[..., :1024], y[..., 1024:]]

    net = Encoder()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net


def main() -> None:
    p = argparse.ArgumentParser(description="Say where a drone photo was taken, from the photo and a north-up map.")
    p.add_argument("photo")
    p.add_argument("map", help="GeoTIFF, or any picture together with --metres-per-pixel")
    p.add_argument("--width-m", type=float, required=True, help="ground covered by the photo's width, in metres")
    p.add_argument("--heading", type=float, required=True, help="compass direction of the photo's top, in degrees")
    p.add_argument("--metres-per-pixel", type=float)
    p.add_argument("--weights", help="the trained encoder; downloaded when left out")
    p.add_argument("--out", help="write a picture of the photo laid on the map")
    a = p.parse_args()
    locator = Locator(a.weights)
    area = locator.open_map(a.map, a.metres_per_pixel)
    fix = locator.locate(a.photo, area, a.width_m, a.heading)
    if fix is None:
        print("not sure: no answer")
        return
    print(f"{fix.lat:.6f}, {fix.lon:.6f}" if fix.lat is not None else f"map pixel {fix.x:.0f}, {fix.y:.0f}")
    print(f"{fix.east:+.0f} m east, {fix.north:+.0f} m north of the map's middle; {fix.matches} points agree")
    if a.out:
        cv2.imwrite(a.out, locator.draw(a.photo, area, fix, a.width_m, a.heading))


if __name__ == "__main__":
    main()
