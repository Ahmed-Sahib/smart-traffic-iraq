"""Validated camera lane regions in normalized image coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable


Point = tuple[float, float]


def point_in_polygon(point: Point, polygon: tuple[Point, ...]) -> bool:
    """Return True for points inside or on the boundary of a simple polygon."""
    x, y = point
    inside = False
    for i, (ax, ay) in enumerate(polygon):
        bx, by = polygon[(i + 1) % len(polygon)]
        cross = (x - ax) * (by - ay) - (y - ay) * (bx - ax)
        if abs(cross) < 1e-10 and min(ax, bx) - 1e-10 <= x <= max(ax, bx) + 1e-10 and min(ay, by) - 1e-10 <= y <= max(ay, by) + 1e-10:
            return True
        if (ay > y) != (by > y):
            intersect_x = (bx - ax) * (y - ay) / (by - ay) + ax
            if x < intersect_x:
                inside = not inside
    return inside


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Detect any non-adjacent segment intersection, including touching."""
    oa, ob = _orientation(a, b, c), _orientation(a, b, d)
    oc, od = _orientation(c, d, a), _orientation(c, d, b)
    if oa * ob < 0 and oc * od < 0:
        return True
    for p, q, r, orientation in ((a, b, c, oa), (a, b, d, ob), (c, d, a, oc), (c, d, b, od)):
        if abs(orientation) < 1e-10 and min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1]):
            return True
    return False


@dataclass(frozen=True)
class Lane:
    name: str
    polygon: tuple[Point, ...]
    capacity: int = 12

    def __post_init__(self) -> None:
        object.__setattr__(self, "polygon", tuple(tuple(float(v) for v in point) for point in self.polygon))
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 40:
            raise ValueError("Every lane needs a nonempty name of at most 40 characters.")
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int) or self.capacity < 1:
            raise ValueError("Lane capacity must be a positive whole number.")
        if not 3 <= len(self.polygon) <= 32 or any(len(p) != 2 for p in self.polygon):
            raise ValueError("Each lane polygon needs 3–32 [x, y] points.")
        if any(not isfinite(v) or not 0 <= v <= 1 for p in self.polygon for v in p):
            raise ValueError("Lane coordinates must be finite values between 0 and 1.")
        area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(self.polygon, self.polygon[1:] + self.polygon[:1]))) / 2
        if area < 0.0001:
            raise ValueError("Lane polygon has zero or negligible area.")
        n = len(self.polygon)
        if len(set(self.polygon)) != n:
            raise ValueError("Lane polygon cannot contain repeated points.")
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or (i == 0 and j == n - 1):
                    continue
                if _segments_cross(self.polygon[i], self.polygon[(i + 1) % n], self.polygon[j], self.polygon[(j + 1) % n]):
                    raise ValueError("Lane polygon edges cannot cross or touch themselves.")

    def to_dict(self) -> dict:
        return {"name": self.name, "polygon": [list(p) for p in self.polygon], "capacity": self.capacity}

    @classmethod
    def from_dict(cls, data: dict) -> "Lane":
        if not isinstance(data, dict):
            raise ValueError("Each lane configuration must be an object.")
        try:
            return cls(name=data["name"], polygon=tuple(tuple(p) for p in data["polygon"]), capacity=data.get("capacity", 12))
        except (KeyError, TypeError) as exc:
            raise ValueError("Each lane needs a name, polygon, and optional integer capacity.") from exc


def validate_lanes(lanes: Iterable[Lane]) -> list[Lane]:
    lanes = list(lanes)
    if not 1 <= len(lanes) <= 8:
        raise ValueError("Configure between one and eight lane regions.")
    if len({lane.name.strip().casefold() for lane in lanes}) != len(lanes):
        raise ValueError("Lane names must be unique.")
    return lanes


def default_lanes() -> list[Lane]:
    """Editable demonstration regions; users must align these with their camera."""
    return [Lane(f"Lane {i + 1}", ((i / 4, .25), ((i + 1) / 4, .25), ((i + 1) / 4, 1), (i / 4, 1))) for i in range(4)]


def lane_for_point(point: Point, lanes: Iterable[Lane]) -> Lane | None:
    """Overlaps and shared boundaries are resolved by configuration order."""
    return next((lane for lane in lanes if point_in_polygon(point, lane.polygon)), None)


def congestion_level(density: float) -> str:
    if density >= .7:
        return "High"
    if density >= .35:
        return "Moderate"
    return "Low"
