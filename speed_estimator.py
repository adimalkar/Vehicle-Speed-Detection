import math
from collections import deque
from collections.abc import Sequence
from typing import Any


class VehicleSpeedEstimator:
    """
    Computer Vision utility for estimating real-world vehicle velocities
    from frame-by-frame 2D centroid displacements.

    Converts pixel space coordinates into metric velocity (km/h / mph)
    using pixels-per-meter (PPM) scaling and rolling window trajectory smoothing.
    """

    def __init__(
        self,
        pixels_per_meter: float = 8.8,
        fps: float = 30.0,
        smoothing_window: int = 5,
        homography_matrix: list[list[float]] | None = None,
    ):
        """
        Args:
            pixels_per_meter (float): Calibration constant relating video pixel distance to meters.
            fps (float): Frame rate of the video source (must be positive).
            smoothing_window (int): Size of rolling average window to reduce trajectory jitter (>= 2).
            homography_matrix (list[list[float]] | None): 3x3 perspective transformation matrix to project image plane to flat bird's-eye view.
        """
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive finite number")
        if smoothing_window < 2:
            raise ValueError("smoothing_window must be at least 2")
        if homography_matrix is not None and (
            len(homography_matrix) != 3 or any(len(row) != 3 for row in homography_matrix)
        ):
            raise ValueError("homography_matrix must be a 3x3 matrix")

        self.ppm = max(pixels_per_meter, 0.001)
        self.fps = fps
        self.smoothing_window = smoothing_window
        self.H = homography_matrix
        # Map tracking ID -> deque of previous centroids
        self.tracks: dict[int, deque] = {}
        # Map tracking ID -> deque of frame timestamps (seconds)
        self._track_timestamps: dict[int, deque[float]] = {}
        # Map tracking ID -> last measured speed (m/s) for acceleration & limit checks
        self._last_speeds: dict[int, float] = {}
        # Monitored spatial speed zones
        self.zones: dict[str, dict[str, Any]] = {}
        # Active (track_id, zone_id) incidents to deduplicate continuous multi-frame violations
        self._active_zone_violations: dict[tuple[int, str], dict[str, Any]] = {}
        # Logged speeding violations
        self.violations: list[dict[str, Any]] = []
        # Aggregate speed samples for traffic flow analytics
        self.all_recorded_speeds: list[float] = []

    @staticmethod
    def _empty_telemetry(acceleration_mps2: float = 0.0) -> dict[str, Any]:
        return {
            "kmh": 0.0,
            "mph": 0.0,
            "pixels_per_sec": 0.0,
            "heading_deg": 0.0,
            "direction": "STATIONARY",
            "acceleration_mps2": acceleration_mps2,
        }

    def _project_point(self, pt: tuple[float, float]) -> tuple[float, float]:
        """Projects a 2D image point onto the flat road plane using the homography matrix."""
        if self.H is None:
            return float(pt[0]), float(pt[1])

        x, y = pt
        z = self.H[2][0] * x + self.H[2][1] * y + self.H[2][2]
        if abs(z) < 1e-9:
            return float(x), float(y)

        proj_x = (self.H[0][0] * x + self.H[0][1] * y + self.H[0][2]) / z
        proj_y = (self.H[1][0] * x + self.H[1][1] * y + self.H[1][2]) / z
        return proj_x, proj_y

    def update_track(
        self,
        track_id: int,
        centroid: tuple[float, float],
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """
        Updates the position history of a vehicle and computes its smoothed instantaneous speed.

        Args:
            track_id (int): Unique identifier for the tracked object.
            centroid (tuple[float, float]): Current (x, y) coordinates of the vehicle center.
            timestamp (float | None): Optional frame timestamp in seconds. When omitted, assumes
                constant 1/fps intervals from previous observations.

        Returns:
            dict[str, Any]: Calculated speeds in km/h, mph, pixels/sec, heading_deg, direction,
                and acceleration_mps2.
        """
        if timestamp is not None:
            current_ts = float(timestamp)
            if not math.isfinite(current_ts):
                raise ValueError("timestamp must be finite")
        else:
            current_ts = None

        if track_id not in self.tracks:
            self.tracks[track_id] = deque(maxlen=self.smoothing_window)
            self._track_timestamps[track_id] = deque(maxlen=self.smoothing_window)

        ts_history = self._track_timestamps[track_id]
        if current_ts is None:
            current_ts = ts_history[-1] + (1.0 / self.fps) if ts_history else 0.0
        elif ts_history and current_ts <= ts_history[-1]:
            raise ValueError("timestamp must be strictly greater than previous track timestamp")

        # Apply perspective transformation if homography matrix is provided
        projected_pt = self._project_point(centroid)
        history = self.tracks[track_id]
        history.append(projected_pt)
        ts_history.append(current_ts)

        if len(history) < 2:
            return self._empty_telemetry()

        # Calculate Euclidean displacement and actual elapsed time over the window
        start_pt = history[0]
        end_pt = history[-1]
        dx = end_pt[0] - start_pt[0]
        dy = end_pt[1] - start_pt[1]
        pixel_distance = math.hypot(dx, dy)

        elapsed_time = ts_history[-1] - ts_history[0]
        if elapsed_time <= 0:
            return self._empty_telemetry()

        # Raw velocity calculations
        pixels_per_sec = pixel_distance / elapsed_time
        meters_per_sec = pixels_per_sec / self.ppm
        kmh = meters_per_sec * 3.6
        mph = kmh * 0.621371

        # Heading & cardinal direction (image coordinates: Y increases downwards)
        if pixel_distance < 1e-9:
            heading_deg = 0.0
            cardinal = "STATIONARY"
        else:
            heading_deg = round(math.degrees(math.atan2(dy, dx)), 1)
            if -45 <= heading_deg < 45:
                cardinal = "EASTBOUND"
            elif 45 <= heading_deg < 135:
                cardinal = "SOUTHBOUND"
            elif -135 <= heading_deg < -45:
                cardinal = "NORTHBOUND"
            else:
                cardinal = "WESTBOUND"

        # Acceleration estimation (m/s^2) using actual inter-frame delta time
        dt = ts_history[-1] - ts_history[-2]
        last_speed = self._last_speeds.get(track_id)
        acceleration = 0.0
        if last_speed is not None and dt > 0:
            acceleration = round((meters_per_sec - last_speed) / dt, 2)
        self._last_speeds[track_id] = meters_per_sec
        self.all_recorded_speeds.append(kmh)

        return {
            "kmh": round(kmh, 2),
            "mph": round(mph, 2),
            "pixels_per_sec": round(pixels_per_sec, 2),
            "heading_deg": heading_deg,
            "direction": cardinal,
            "acceleration_mps2": acceleration,
        }

    def is_speeding(self, track_id: int, speed_limit_kmh: float = 60.0) -> bool:
        """Checks if the tracked vehicle's current velocity exceeds a specified speed limit."""
        last_speed_mps = self._last_speeds.get(track_id)
        if last_speed_mps is None:
            return False
        return (last_speed_mps * 3.6) > speed_limit_kmh

    @staticmethod
    def _classify_severity(excess_kmh: float) -> str:
        if excess_kmh >= 30.0:
            return "CRITICAL"
        if excess_kmh >= 15.0:
            return "MODERATE"
        return "MINOR"

    @staticmethod
    def _point_on_segment(
        pt: tuple[float, float],
        seg_start: tuple[float, float],
        seg_end: tuple[float, float],
        tol: float = 1e-9,
    ) -> bool:
        px, py = pt
        x1, y1 = seg_start
        x2, y2 = seg_end
        if not (
            min(x1, x2) - tol <= px <= max(x1, x2) + tol
            and min(y1, y2) - tol <= py <= max(y1, y2) + tol
        ):
            return False
        dx = x2 - x1
        dy = y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len <= tol:
            return math.hypot(px - x1, py - y1) <= tol
        perp_dist = abs((px - x1) * dy - (py - y1) * dx) / seg_len
        return perp_dist <= tol

    def _clear_active_zone_violations(
        self,
        *,
        track_id: int | None = None,
        zone_id: str | None = None,
    ) -> None:
        stale_keys = [
            key
            for key in self._active_zone_violations
            if (track_id is None or key[0] == track_id) and (zone_id is None or key[1] == zone_id)
        ]
        for key in stale_keys:
            self._active_zone_violations.pop(key, None)

    def define_speed_zone(
        self,
        zone_id: str,
        polygon_bounds: Sequence[tuple[float, float]],
        speed_limit_kmh: float,
        description: str = "",
    ) -> None:
        """
        Defines a spatial polygon speed enforcement zone.

        Args:
            zone_id (str): Unique zone identifier (e.g. 'school_zone_1', 'highway_fast_lane').
            polygon_bounds (Sequence[tuple[float, float]]): Vertices (>= 3) defining the zone polygon in pixel coordinates.
            speed_limit_kmh (float): Posted legal speed limit within this polygon (must be positive finite).
            description (str): Human-readable zone description.
        """
        if not isinstance(zone_id, str) or not zone_id.strip():
            raise ValueError("zone_id must be a non-empty string")
        if not math.isfinite(speed_limit_kmh) or speed_limit_kmh <= 0:
            raise ValueError("speed_limit_kmh must be a positive finite number")
        if len(polygon_bounds) < 3:
            raise ValueError("polygon_bounds must contain at least 3 vertices")

        validated_polygon: list[tuple[float, float]] = []
        for vertex in polygon_bounds:
            if len(vertex) != 2:
                raise ValueError("each polygon vertex must be a 2D (x, y) coordinate")
            vx, vy = float(vertex[0]), float(vertex[1])
            if not (math.isfinite(vx) and math.isfinite(vy)):
                raise ValueError("polygon vertex coordinates must be finite")
            validated_polygon.append((vx, vy))

        self._clear_active_zone_violations(zone_id=zone_id)
        self.zones[zone_id] = {
            "polygon": validated_polygon,
            "speed_limit_kmh": float(speed_limit_kmh),
            "description": description,
        }

    def _point_in_polygon(
        self,
        pt: tuple[float, float],
        polygon: Sequence[tuple[float, float]],
    ) -> bool:
        """
        Boundary-inclusive ray casting algorithm to determine if a 2D centroid lies inside or on polygon bounds.
        """
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        n = len(polygon)
        if n < 3:
            return False
        inside = False
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if self._point_on_segment((x, y), (p1x, p1y), (p2x, p2y)):
                return True
            if y > min(p1y, p2y) and y <= max(p1y, p2y) and x <= max(p1x, p2x):
                if p1y != p2y:
                    x_inters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                if p1x == p2x or x <= x_inters:
                    inside = not inside
            p1x, p1y = p2x, p2y
        return inside

    def check_zone_violation(
        self,
        track_id: int,
        centroid: tuple[float, float],
    ) -> dict[str, Any] | None:
        """
        Checks whether a vehicle centroid is within any defined speed zone and violating that zone's limit.

        When overlapping zones are violated simultaneously, selects the strictest violation
        (highest excess speed). Continuous multi-frame violations inside the same zone update the
        active incident's peak speed instead of appending duplicate records to `self.violations`.
        """
        last_speed_mps = self._last_speeds.get(track_id)
        if last_speed_mps is None:
            self._clear_active_zone_violations(track_id=track_id)
            return None

        current_kmh = last_speed_mps * 3.6
        violated_zones: list[tuple[str, float, float]] = []

        for zone_id, zone_data in self.zones.items():
            limit = zone_data["speed_limit_kmh"]
            if current_kmh > limit and self._point_in_polygon(centroid, zone_data["polygon"]):
                violated_zones.append((zone_id, limit, current_kmh - limit))
            else:
                self._active_zone_violations.pop((track_id, zone_id), None)

        if not violated_zones:
            return None

        best_zone_id, best_limit, best_delta = max(
            violated_zones,
            key=lambda item: (item[2], -item[1]),
        )
        rounded_speed = round(current_kmh, 2)
        active_key = (track_id, best_zone_id)
        existing = self._active_zone_violations.get(active_key)

        if existing is not None:
            if rounded_speed > existing["speed_kmh"]:
                existing["speed_kmh"] = rounded_speed
                existing["excess_kmh"] = round(best_delta, 2)
                existing["severity"] = self._classify_severity(best_delta)
            return existing

        violation = {
            "track_id": track_id,
            "zone_id": best_zone_id,
            "speed_kmh": rounded_speed,
            "speed_limit_kmh": round(best_limit, 2),
            "excess_kmh": round(best_delta, 2),
            "severity": self._classify_severity(best_delta),
        }
        self._active_zone_violations[active_key] = violation
        self.violations.append(violation)
        return violation

    def get_traffic_flow_analytics(self, reference_speed_limit_kmh: float = 60.0) -> dict[str, Any]:
        """
        Computes aggregate traffic engineering statistics:
        - Mean, median, and 85th-percentile velocity
        - Speeding compliance rate (% vehicles under posted speed limit)
        - Total violation incidents and peak recorded speed
        """
        if not self.all_recorded_speeds:
            return {
                "total_speed_samples": 0,
                "mean_speed_kmh": 0.0,
                "speed_85th_percentile_kmh": 0.0,
                "peak_speed_kmh": 0.0,
                "compliance_rate_pct": 100.0,
                "total_violations_logged": len(self.violations),
            }

        sorted_speeds = sorted(self.all_recorded_speeds)
        n = len(sorted_speeds)
        mean_speed = sum(sorted_speeds) / n
        idx_85 = min(math.ceil(0.85 * n) - 1, n - 1)
        speed_85th = sorted_speeds[max(0, idx_85)]
        peak_speed = sorted_speeds[-1]

        compliant_count = sum(1 for s in sorted_speeds if s <= reference_speed_limit_kmh)
        compliance_rate = (compliant_count / n) * 100.0

        return {
            "total_speed_samples": n,
            "mean_speed_kmh": round(mean_speed, 2),
            "speed_85th_percentile_kmh": round(speed_85th, 2),
            "peak_speed_kmh": round(peak_speed, 2),
            "compliance_rate_pct": round(compliance_rate, 2),
            "total_violations_logged": len(self.violations),
        }

    def purge_track(self, track_id: int) -> None:
        """Removes track history when a vehicle exits the frame."""
        self.tracks.pop(track_id, None)
        self._track_timestamps.pop(track_id, None)
        self._last_speeds.pop(track_id, None)
        self._clear_active_zone_violations(track_id=track_id)

