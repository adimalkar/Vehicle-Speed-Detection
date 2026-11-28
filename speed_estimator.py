import math
from collections import deque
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

    def define_speed_zone(
        self,
        zone_id: str,
        polygon_bounds: list[tuple[int, int]],
        speed_limit_kmh: float,
        description: str = "",
    ) -> None:
        """
        Defines a spatial polygon speed enforcement zone.

        Args:
            zone_id (str): Unique zone identifier (e.g. 'school_zone_1', 'highway_fast_lane').
            polygon_bounds (list[tuple[int, int]]): Vertices defining the convex/concave zone polygon in pixel coordinates.
            speed_limit_kmh (float): Posted legal speed limit within this polygon.
            description (str): Human-readable zone description.
        """
        self.zones[zone_id] = {
            "polygon": polygon_bounds,
            "speed_limit_kmh": speed_limit_kmh,
            "description": description,
        }

    def _point_in_polygon(self, pt: tuple[int, int], polygon: list[tuple[int, int]]) -> bool:
        """
        Standard ray casting algorithm to determine if a 2D centroid lies inside polygon boundaries.
        """
        x, y = pt
        n = len(polygon)
        if n < 3:
            return False
        inside = False
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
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
        centroid: tuple[int, int],
    ) -> dict[str, Any] | None:
        """
        Checks whether a vehicle centroid is within any defined speed zone and violating that zone's limit.
        """
        last_speed_mps = self._last_speeds.get(track_id)
        if last_speed_mps is None:
            return None

        current_kmh = last_speed_mps * 3.6

        for zone_id, zone_data in self.zones.items():
            if self._point_in_polygon(centroid, zone_data["polygon"]):
                limit = zone_data["speed_limit_kmh"]
                if current_kmh > limit:
                    delta = current_kmh - limit
                    violation = {
                        "track_id": track_id,
                        "zone_id": zone_id,
                        "speed_kmh": round(current_kmh, 2),
                        "speed_limit_kmh": round(limit, 2),
                        "excess_kmh": round(delta, 2),
                        "severity": "CRITICAL" if delta >= 30.0 else ("MODERATE" if delta >= 15.0 else "MINOR"),
                    }
                    self.violations.append(violation)
                    return violation
        return None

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

