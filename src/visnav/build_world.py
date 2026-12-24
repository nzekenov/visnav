"""Build the Gazebo world and the drone's onboard map.

Ground = real photos (world_date) where they exist, generated ground everywhere else.
Map    = real photos (map_date) only. The generated ground never enters the map, so a
         position fix can only ever come from real imagery taken on two different days.

Usage: python -m visnav.build_world
"""

import itertools
import json
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import mapbox_earcut
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely import make_valid
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from visnav.area import ASTANA, Area, Patch

GSD = 0.25  # metres per pixel
ROAD_WIDTH = {
    "primary": 16, "secondary": 14, "tertiary": 10, "secondary_link": 7, "residential": 7,
    "unclassified": 6, "service": 5, "pedestrian": 7, "footway": 2.5, "steps": 3,
}  # fmt: skip
PAVED = {"pedestrian", "footway", "steps"}


def load_osm(area: Area) -> tuple[list, list, list]:
    """Return (buildings [(polygon, height)], roads [(points, tags)], water [polygon])."""
    buildings, roads, water = [], [], []

    def ring(geometry):
        x, y = area.to_local([p["lat"] for p in geometry], [p["lon"] for p in geometry])
        return np.column_stack([x, y])

    for e in json.loads((area.dir / "osm.json").read_text())["elements"]:
        tags = e.get("tags", {})
        if e["type"] == "way":
            pts = ring(e["geometry"])
            if "highway" in tags:
                roads.append((pts, tags))
                continue
            shells, holes = [pts], []
        else:
            members = [m for m in e["members"] if m.get("geometry")]
            shells = [ring(m["geometry"]) for m in members if m["role"] != "inner"]
            holes = [ring(m["geometry"]) for m in members if m["role"] == "inner"]
        polys = [make_valid(Polygon(s)) for s in shells if len(s) >= 4]
        if not polys:
            continue
        shape = unary_union(polys)
        if holes:
            shape = shape.difference(unary_union([make_valid(Polygon(h)) for h in holes if len(h) >= 4]))
        if tags.get("natural") == "water" or tags.get("waterway") == "riverbank":
            water.append(shape)
        elif "building" in tags:
            buildings.append((shape, building_height(tags, shape.area)))
    return buildings, roads, water


def building_height(tags: dict, area_m2: float) -> float:
    """Mapped height if there is one, otherwise a guess from building type and size."""
    for key, scale in (("height", 1.0), ("building:levels", 3.2)):
        try:
            return float(tags[key].split()[0]) * scale
        except (KeyError, ValueError, IndexError):
            pass
    if tags["building"] == "apartments":
        return 28.0
    if tags["building"] == "house" or area_m2 < 150:
        return 5.0
    return 20.0 if area_m2 > 600 else 10.0


class Canvas:
    """The whole area as one BGR image, addressed in local metres."""

    def __init__(self, area: Area):
        self.area = area
        self.w = round((area.east - area.west) / GSD)
        self.h = round((area.north - area.south) / GSD)

    def px(self, pts) -> np.ndarray:
        """Local metres to pixels in OpenCV's 1/16-pixel fixed point."""
        p = np.asarray(pts, float)
        out = np.column_stack([p[:, 0] - self.area.west, self.area.north - p[:, 1]]) / GSD
        return np.round((out - 0.5) * 16).astype(np.int32)

    def fill(self, img, shape, value) -> None:
        for poly in polygons(shape):
            rings = [self.px(poly.exterior.coords)] + [self.px(r.coords) for r in poly.interiors]
            cv2.fillPoly(img, rings, value, cv2.LINE_AA, 4)

    def line(self, img, pts, width_m, value) -> None:
        thickness = max(1, round(width_m / GSD))
        cv2.polylines(img, [self.px(pts)], False, value, thickness, cv2.LINE_AA, 4)

    def warp(self, patch: Patch) -> tuple[np.ndarray, slice, slice]:
        """Resample a photo onto the canvas grid; returns image and its rows/columns."""
        c0 = math.ceil((patch.x0 - self.area.west) / GSD)
        c1 = math.floor((patch.x1 - self.area.west) / GSD)
        r0 = math.ceil((self.area.north - patch.y1) / GSD)
        r1 = math.floor((self.area.north - patch.y0) / GSD)
        src = cv2.imread(str(patch.file))
        sx = (patch.x1 - patch.x0) / src.shape[1]
        sy = (patch.y1 - patch.y0) / src.shape[0]
        # Pixel centres: canvas (c, r) -> metres -> photo pixel.
        m = np.array(
            [
                [GSD / sx, 0, ((c0 + 0.5) * GSD + self.area.west - patch.x0) / sx - 0.5],
                [0, GSD / sy, ((r0 + 0.5) * GSD - self.area.north + patch.y1) / sy - 0.5],
            ]
        )
        img = cv2.warpAffine(
            src, m, (c1 - c0, r1 - r0),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
        )  # fmt: skip
        return img, slice(r0, r1), slice(c0, c1)


def polygons(shape) -> list[Polygon]:
    if isinstance(shape, Polygon):
        return [] if shape.is_empty else [shape]
    if hasattr(shape, "geoms"):
        return [p for g in shape.geoms for p in polygons(g)]
    return []


def noise(rng, h: int, w: int, cell_m: float) -> np.ndarray:
    """Smooth random field with features about cell_m across."""
    k = max(1, cell_m / GSD)
    small = rng.standard_normal((int(h / k) + 2, int(w / k) + 2)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def generated_ground(area: Area, cv: Canvas, buildings, roads, water, photos) -> np.ndarray:
    """Real 10 m satellite colour, with street-map detail and random fine texture on top."""
    rng = np.random.default_rng(7)
    s2 = np.moveaxis(np.load(area.dir / "sentinel.npy"), 0, -1)[..., ::-1].astype(np.float32)
    # Match Sentinel-2 colours to the photos where both exist.
    under, over = [], []
    for img, rows, cols in photos:
        k = 8 / GSD
        block = s2[int(rows.start / k) + 1 : int(rows.stop / k), int(cols.start / k) + 1 : int(cols.stop / k)]
        under.append(block.reshape(-1, 3))
        over.append(cv2.resize(img, block.shape[1::-1], interpolation=cv2.INTER_AREA).reshape(-1, 3))
    under, over = np.concatenate(under), np.concatenate(over).astype(np.float32)
    s2 = (s2 - under.mean(0)) / under.std(0) * over.std(0) + over.mean(0)
    base = cv2.resize(s2, (cv.w, cv.h), interpolation=cv2.INTER_CUBIC)

    texture = sum(a * noise(rng, cv.h, cv.w, c) for a, c in ((9, 0.25), (8, 1), (8, 4), (6, 15)))
    img = np.clip(base + texture[..., None], 0, 255).astype(np.uint8)

    for shape in water:
        cv.fill(img, shape, (92, 84, 62))
    order = sorted(roads, key=lambda r: ROAD_WIDTH.get(r[1]["highway"], 5))
    for pts, tags in order:
        width = ROAD_WIDTH.get(tags["highway"], 5)
        if tags["highway"] not in PAVED:
            cv.line(img, pts, width + 1.0, (150, 152, 154))
    for pts, tags in order:
        width = ROAD_WIDTH.get(tags["highway"], 5)
        shade = int(rng.integers(-10, 10))
        colour = (128, 138, 148) if tags["highway"] in PAVED else (88, 86, 84)
        cv.line(img, pts, width, tuple(c + shade for c in colour))
        if width >= 10:
            cv.line(img, pts, 0.4, (215, 215, 215))
    # Cars, which are a large part of real texture on roads.
    for pts, tags in order:
        width = ROAD_WIDTH.get(tags["highway"], 5)
        if tags["highway"] in PAVED or len(pts) < 2:
            continue
        for a, b in itertools.pairwise(pts):
            length = float(np.hypot(*(b - a)))
            for t in rng.uniform(0, 1, rng.poisson(length / 35)):
                u = (b - a) / max(length, 1e-6)
                c = a + t * (b - a) + np.array([u[1], -u[0]]) * width * rng.choice([-0.25, 0.25])
                col = tuple(int(v) for v in rng.choice([[230] * 3, [40] * 3, [150] * 3, [50, 50, 160]]))
                cv.line(img, [c - 2 * u, c + 2 * u], 1.8, col)

    # Shadows, using a sun about 55 degrees up in the south-south-east as in the May photos.
    shade = np.zeros((cv.h, cv.w), np.uint8)
    for shape, height in buildings:
        reach = height * 0.6
        for f in np.linspace(0, 1, 8):
            for p in polygons(shape):
                moved = np.asarray(p.exterior.coords) + np.array([-0.35, 0.94]) * reach * f
                cv2.fillPoly(shade, [cv.px(moved)], 255, cv2.LINE_AA, 4)
    dark = 1 - 0.5 * (shade.astype(np.float32) / 255)
    img = (img * dark[..., None]).astype(np.uint8)

    roofs = np.array([[205, 208, 210], [150, 152, 155], [95, 110, 165], [170, 130, 85], [110, 150, 120]])
    for shape, _ in buildings:
        colour = roofs[rng.choice(5, p=[0.35, 0.3, 0.15, 0.1, 0.1])] + rng.integers(-12, 12)
        cv.fill(img, shape, tuple(int(v) for v in colour))
        for p in polygons(shape):
            cv.line(img, p.exterior.coords, 0.8, tuple(int(v * 0.75) for v in colour))
            x0, y0, x1, y1 = p.bounds
            for _ in range(rng.poisson(p.area / 120)):  # vents and stairwells
                q = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                if p.contains(Point(q).buffer(2)):
                    size = rng.uniform(0.5, 2)
                    cv.fill(img, box(*(q - size), *(q + size)), tuple(int(v * 0.6) for v in colour))
    return img


class Mesh:
    """Triangles sharing one tile texture."""

    def __init__(self, area: Area, i: int, j: int):
        self.x0, self.y0, self.size = area.west + i * area.tile, area.south + j * area.tile, area.tile
        self.v, self.n, self.f, self.count = [], [], [], 0

    def add(self, xyz, normal, faces) -> None:
        self.v.append(np.asarray(xyz, float))
        self.n.append(np.broadcast_to(normal, (len(xyz), 3)))
        self.f.append(np.asarray(faces) + self.count)
        self.count += len(xyz)

    def building(self, poly: Polygon, height: float) -> None:
        rings = [np.asarray(r.coords)[:-1, :2] for r in (poly.exterior, *poly.interiors)]
        flat = np.concatenate(rings)
        tri = mapbox_earcut.triangulate_float64(flat, np.cumsum([len(r) for r in rings]).astype(np.uint32))
        tri = np.asarray(tri, int).reshape(-1, 3)
        a, b, c = flat[tri[:, 0]], flat[tri[:, 1]], flat[tri[:, 2]]
        clockwise = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) < (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        tri[clockwise] = tri[clockwise][:, ::-1]
        self.add(np.column_stack([flat, np.full(len(flat), height)]), (0, 0, 1), tri)
        for r in rings:
            for p, q in zip(r, np.roll(r, -1, axis=0), strict=True):
                d = q - p
                if np.hypot(*d) < 0.05:
                    continue
                normal = np.array([d[1], -d[0], 0]) / np.hypot(*d)
                quad = [[*p, 0], [*q, 0], [*q, height], [*p, height]]
                self.add(quad, normal, [[0, 1, 2], [0, 2, 3], [2, 1, 0], [3, 2, 0]])

    def write(self, folder, name: str) -> None:
        v, n, f = np.concatenate(self.v), np.concatenate(self.n), np.concatenate(self.f) + 1
        uv = (v[:, :2] - [self.x0, self.y0]) / self.size
        with open(folder / f"{name}.obj", "w") as out:
            out.write(f"mtllib {name}.mtl\nusemtl {name}\n")
            np.savetxt(out, v, "v %.3f %.3f %.3f")
            np.savetxt(out, uv, "vt %.6f %.6f")
            np.savetxt(out, n, "vn %.3f %.3f %.3f")
            np.savetxt(out, np.repeat(f, 3, axis=1), "f %d/%d/%d %d/%d/%d %d/%d/%d")
        (folder / f"{name}.mtl").write_text(f"newmtl {name}\nKd 1 1 1\nKs 0 0 0\nmap_Kd {name}.jpg\n")


def world_sdf(area: Area, names: list[str]) -> str:
    visuals = "\n".join(
        f"""        <visual name="{n}">
          <cast_shadows>false</cast_shadows>
          <geometry><mesh><uri>model://{area.name}_terrain/{n}.obj</uri></mesh></geometry>
          <material>
            <ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular>
            <pbr><metal>
              <albedo_map>model://{area.name}_terrain/{n}.jpg</albedo_map>
              <metalness>0</metalness><roughness>1</roughness>
            </metal></pbr>
          </material>
        </visual>"""
        for n in names
    )
    # Shadows are painted into the ground, so the simulated sun casts none.
    # Elevation must stay 0: the simulated barometer reads 0 at start, and with a real altitude
    # here PX4 re-zeroes it mid-startup, rejects it from then on, and has no height without GPS.
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="{area.name}">
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <wind><linear_velocity>0 0 0</linear_velocity></wind>
    <magnetic_field>3.2858e-06 1.8584e-05 -5.4551e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene>
      <grid>false</grid>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.7 0.8 0.9 1</background>
      <shadows>false</shadows>
    </scene>
    <light name="sun" type="directional">
      <pose>0 0 500 0 0 0</pose>
      <cast_shadows>false</cast_shadows>
      <intensity>1</intensity>
      <direction>-0.2 0.5 -0.84</direction>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0 0 0 1</specular>
    </light>
    <model name="terrain">
      <static>true</static>
      <link name="link">
        <collision name="ground">
          <pose>0 0 -5 0 0 0</pose>
          <geometry><box><size>10000 10000 10</size></box></geometry>
        </collision>
{visuals}
      </link>
    </model>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>{area.home_lat:.9f}</latitude_deg>
      <longitude_deg>{area.home_lon:.9f}</longitude_deg>
      <elevation>0</elevation>
    </spherical_coordinates>
  </world>
</sdf>
"""


def write_map(area: Area, cv: Canvas) -> None:
    """The onboard map: RGBA, transparent wherever there is no real photo."""
    rgba = np.zeros((4, cv.h, cv.w), np.uint8)
    for patch in area.patches(area.map_date):
        img, rows, cols = cv.warp(patch)
        rgba[:3, rows, cols] = np.moveaxis(img[..., ::-1], -1, 0)
        rgba[3, rows, cols] = 255
    with rasterio.open(
        area.dir / "map.tif", "w", driver="GTiff", width=cv.w, height=cv.h, count=4,
        dtype="uint8", crs=area.crs, transform=from_origin(area.west, area.north, GSD, GSD),
        tiled=True, compress="deflate",
    ) as dst:  # fmt: skip
        dst.write(rgba)
        dst.update_tags(source="fMoW, DigitalGlobe, non-commercial", date=area.map_date)
    np.savez(  # the same map for tools that do not have rasterio
        area.dir / "map.npz", bgr=np.moveaxis(rgba[[2, 1, 0]], 0, -1), mask=rgba[3],
        west=area.west, north=area.north,
        patches=np.array([[p.x0, p.y0, p.x1, p.y1] for p in area.patches(area.map_date)]),
    )  # fmt: skip
    print(f"map covers {(rgba[3] > 0).mean():.1%} of the area")


def main(area: Area = ASTANA) -> None:
    folder = area.dir / f"{area.name}_terrain"
    folder.mkdir(parents=True, exist_ok=True)
    cv = Canvas(area)
    buildings, roads, water = load_osm(area)
    photos = [cv.warp(p) for p in area.patches(area.world_date)]
    img = generated_ground(area, cv, buildings, roads, water, photos)
    for photo, rows, cols in photos:
        img[rows, cols] = photo

    # Real photos already show their buildings, so 3D ones only go on generated ground.
    keep_out = unary_union(
        [box(p.x0, p.y0, p.x1, p.y1) for p in area.patches(area.world_date)] + [Point(0, 0).buffer(30)]
    )
    solid = [(s.difference(keep_out).simplify(0.2), h) for s, h in buildings]
    tree = STRtree([s for s, _ in solid])

    px = round(area.tile / GSD)
    names = []

    def tile(ij):
        i, j = ij
        name = f"t{i}_{j}"
        top = (area.tiles_y - 1 - j) * px
        crop = img[top : top + px, i * px : (i + 1) * px]
        cv2.imwrite(str(folder / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
        mesh = Mesh(area, i, j)
        x0, y0, s = mesh.x0, mesh.y0, mesh.size
        corners = [[x0, y0, 0], [x0 + s, y0, 0], [x0 + s, y0 + s, 0], [x0, y0 + s, 0]]
        mesh.add(corners, (0, 0, 1), [[0, 1, 2], [0, 2, 3]])
        cell = box(x0, y0, x0 + s, y0 + s)
        for k in tree.query(cell):
            for poly in polygons(solid[k][0].intersection(cell)):
                if poly.area > 4:
                    mesh.building(poly, solid[k][1])
        mesh.write(folder, name)
        return name

    cells = [(i, j) for j in range(area.tiles_y) for i in range(area.tiles_x)]
    with ThreadPoolExecutor(8) as pool:
        names = list(pool.map(tile, cells))
    (folder / "model.config").write_text(
        f"<?xml version='1.0'?><model><name>{area.name}_terrain</name></model>\n"
    )
    (area.dir / f"{area.name}.sdf").write_text(world_sdf(area, names))
    cv2.imwrite(str(area.dir / "preview.jpg"), cv2.resize(img, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA))
    write_map(area, cv)
    print(f"{len(buildings)} buildings, {len(roads)} roads, {len(names)} tiles ->", area.dir)


if __name__ == "__main__":
    main()
