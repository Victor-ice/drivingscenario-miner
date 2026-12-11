"""Read a nuScenes map expansion JSON into Shapely layers (global coordinates)."""

import json
from functools import cache
from pathlib import Path

from shapely import STRtree
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid


class _Layer:
    """Polygons of one map layer plus a spatial index over them."""

    def __init__(self, records: list[dict], polygons: dict[str, Polygon]):
        records = sorted(records, key=lambda r: r["token"])
        self.tokens = [r["token"] for r in records]
        self.records = records
        self.geoms = [polygons[r["polygon_token"]] for r in records]
        self.tree = STRtree(self.geoms)

    def containing(self, x: float, y: float) -> list[int]:
        hits = self.tree.query(Point(x, y), predicate="intersects")
        return sorted(int(i) for i in hits)

    def near(self, x: float, y: float, radius: float) -> list[Polygon]:
        hits = self.tree.query(Point(x, y).buffer(radius), predicate="intersects")
        return [self.geoms[int(i)] for i in sorted(hits)]


def _build_polygon(poly: dict, nodes: dict[str, tuple[float, float]]) -> Polygon:
    exterior = [nodes[t] for t in poly["exterior_node_tokens"]]
    holes = [[nodes[t] for t in h["node_tokens"]] for h in poly.get("holes", [])]
    geom = Polygon(exterior, holes)
    # Some map polygons are self-touching; repair them so queries do not raise.
    return geom if geom.is_valid else make_valid(geom)


class CityMap:
    def __init__(self, data: dict):
        nodes = {n["token"]: (n["x"], n["y"]) for n in data["node"]}
        polygons = {p["token"]: _build_polygon(p, nodes) for p in data["polygon"]}
        self.connectivity: dict[str, dict] = data.get("connectivity", {})
        self._layers = {
            name: _Layer(data.get(name, []), polygons)
            for name in (
                "road_segment",
                "lane",
                "lane_connector",
                "ped_crossing",
                "stop_line",
                "carpark_area",
            )
        }
        segments = self._layers["road_segment"]
        self._intersections = _Layer(
            [r for r in segments.records if r.get("is_intersection")], polygons
        )

    @classmethod
    def from_file(cls, path: Path) -> "CityMap":
        return cls(json.loads(Path(path).read_text()))

    def in_intersection(self, x: float, y: float) -> bool:
        return bool(self._intersections.containing(x, y))

    def on_lane_connector(self, x: float, y: float) -> bool:
        return bool(self._layers["lane_connector"].containing(x, y))

    def lane_at(self, x: float, y: float) -> str | None:
        lanes = self._layers["lane"]
        hits = lanes.containing(x, y)
        return lanes.tokens[hits[0]] if hits else None

    def is_successor(self, lane_from: str, lane_to: str) -> bool:
        outgoing = self.connectivity.get(lane_from, {}).get("outgoing", [])
        if lane_to in outgoing:
            return True
        return any(
            lane_to in self.connectivity.get(mid, {}).get("outgoing", []) for mid in outgoing
        )

    def ped_crossings_near(self, x: float, y: float, radius: float) -> list[Polygon]:
        return self._layers["ped_crossing"].near(x, y, radius)

    def stop_lines_near(self, x: float, y: float, radius: float) -> list[Polygon]:
        return self._layers["stop_line"].near(x, y, radius)

    def in_carpark(self, x: float, y: float) -> bool:
        return bool(self._layers["carpark_area"].containing(x, y))


@cache
def load_city_map(maps_root: Path, location: str) -> CityMap | None:
    path = Path(maps_root) / "expansion" / f"{location}.json"
    return CityMap.from_file(path) if path.exists() else None
