"""Download every building outline in Astana from OpenStreetMap. Usage: fetch.py [2016-09-29]"""

import json
import sys
import urllib.parse
import urllib.request

from visnav.area import ASTANA

BOX = "(51.02,71.25,51.25,71.62)"  # about 26 x 26 km: the whole city

date = sys.argv[1] if len(sys.argv) > 1 else ""
when = f'[date:"{date}T00:00:00Z"]' if date else ""
query = f"[out:json][timeout:90]{when};(way[building]{BOX};relation[building]{BOX};);out geom;"
body = urllib.parse.urlencode({"data": query}).encode()
req = urllib.request.Request(
    "https://overpass-api.de/api/interpreter", body, {"User-Agent": "visnav/0.1"}
)
data = json.load(urllib.request.urlopen(req, timeout=110))
out = ASTANA.dir / "outlines" / f"osm_{date or 'now'}.json"
out.write_text(json.dumps(data))
print(out.name, len(data["elements"]), "buildings; database time", data["osm3s"])
