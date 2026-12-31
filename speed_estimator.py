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

    # Relative tolerance for floating-point drift when comparing speeds to limits
    _SPEED_EPSILON = 1e-12

    def __init__(
        self,
        pixels_per_meter: float = 8.8,
        fps: float = 30.0,
        smoothing_window: int = 5,
        homography_matrix: Sequence[Sequence[float]] | None = None,
        max_speed_kmh: float | None = None,
        max_track_gap_sec: float | None = None,
    ):
        """
        Args:
            pixels_per_meter (float): Calibration constant relating video pixel distance to meters (must be positive finite).
            fps (float): Frame rate of the video source (must be positive finite).
            smoothing_window (int): Size of rolling average window to reduce trajectory jitter (>= 2).
            homography_matrix (Sequence[Sequence[float]] | None): 3x3 perspective transformation matrix to project image plane to flat bird's-eye view.
            max_speed_kmh (float | None): Optional physical speed ceiling (km/h) used to filter single-frame tracking glitches/teleportation.
            max_track_gap_sec (float | None): Optional maximum time gap (seconds) before a re-appearing track ID resets its trajectory history.
        """
        self.ppm = self._validate_positive_finite(pixels_per_meter, "pixels_per_meter")
        self.fps = self._validate_positive_finite(fps, "fps")
        if isinstance(smoothing_window, bool) or not isinstance(smoothing_window, int) or smoothing_window < 2:
            raise ValueError("smoothing_window must be at least 2")
        self.smoothing_window = smoothing_window
        self.H = self._validate_homography_matrix(homography_matrix)
        self.max_speed_kmh = (
            self._validate_positive_finite(max_speed_kmh, "max_speed_kmh")
            if max_speed_kmh is not None
            else None
        )
        self.max_track_gap_sec = (
            self._validate_positive_finite(max_track_gap_sec, "max_track_gap_sec")
            if max_track_gap_sec is not None
            else None
        )
        # Map tracking ID -> deque of previous centroids
        self.tracks: dict[int, deque] = {}
        # Map tracking ID -> deque of frame timestamps (seconds)
        self._track_timestamps: dict[int, deque[float]] = {}
        # Map tracking ID -> last measured speed (m/s) for acceleration & limit checks
        self._last_speeds: dict[int, float] = {}
        # Map tracking ID -> last valid telemetry snapshot (used when holding across rejected outliers)
        self._last_telemetry: dict[int, dict[str, Any]] = {}
        # Map tracking ID -> pending outlier (projected_pt, timestamp) awaiting 2-frame confirmation
        self._pending_outliers: dict[int, tuple[tuple[float, float], float]] = {}
        # Monitored spatial speed zones
        self.zones: dict[str, dict[str, Any]] = {}
        # Active (track_id, zone_id) incidents to deduplicate continuous multi-frame violations
        self._active_zone_violations: dict[tuple[int, str], dict[str, Any]] = {}
        # Logged speeding violations
        self.violations: list[dict[str, Any]] = []
        # Aggregate speed samples for traffic flow analytics
        self.all_recorded_speeds: list[float] = []

    @staticmethod
    def _validate_positive_finite(value: float, name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a positive finite number")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError(f"{name} must be a positive finite number")
        return numeric

    @classmethod
    def _within_speed_limit(cls, speed_kmh: float, limit_kmh: float) -> bool:
        return (speed_kmh - limit_kmh) <= (limit_kmh * cls._SPEED_EPSILON)

    @classmethod
    def _exceeds_speed_limit(cls, speed_kmh: float, limit_kmh: float) -> bool:
        return (speed_kmh - limit_kmh) > (limit_kmh * cls._SPEED_EPSILON)

    @staticmethod
    def _sequence_length(value: Any, error_msg: str) -> int:
        if isinstance(value, (str, bytes)):
            raise ValueError(error_msg)
        try:
            return len(value)
        except TypeError as exc:
            raise ValueError(error_msg) from exc

    @classmethod
    def _validate_point(cls, pt: Any, name: str = "centroid") -> tuple[float, float]:
        error_msg = f"{name} must be a 2D (x, y) coordinate"
        if cls._sequence_length(pt, error_msg) != 2:
            raise ValueError(error_msg)
        raw_x, raw_y = pt[0], pt[1]
        if isinstance(raw_x, bool) or isinstance(raw_y, bool):
            raise ValueError(f"{name} coordinates must be finite")
        x, y = float(raw_x), float(raw_y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{name} coordinates must be finite")
        return x, y

    @classmethod
    def _validate_homography_matrix(
        cls,
        homography_matrix: Sequence[Sequence[float]] | None,
    ) -> list[list[float]] | None:
        if homography_matrix is None:
            return None
        matrix_err = "homography_matrix must be a 3x3 matrix"
        if cls._sequence_length(homography_matrix, matrix_err) != 3:
            raise ValueError(matrix_err)
        validated: list[list[float]] = []
        for row in homography_matrix:
            if cls._sequence_length(row, matrix_err) != 3:
                raise ValueError(matrix_err)
            validated_row: list[float] = []
            for entry in row:
                if isinstance(entry, bool):
                    raise ValueError("homography_matrix entries must be finite numbers")
                val = float(entry)
                if not math.isfinite(val):
                    raise ValueError("homography_matrix entries must be finite numbers")
                validated_row.append(val)
            validated.append(validated_row)
        return validated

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

    def _held_telemetry(self, track_id: int) -> dict[str, Any]:
        prev = self._last_telemetry.get(track_id)
        if prev is None:
            return self._empty_telemetry()
        held = dict(prev)
        held["acceleration_mps2"] = 0.0
        return held

    def _segment_speed_kmh(
        self,
        pt_start: tuple[float, float],
        ts_start: float,
        pt_end: tuple[float, float],
        ts_end: float,
    ) -> float:
        dt = ts_end - ts_start
        if not math.isfinite(dt) or dt <= 0:
            return math.inf
        dist = math.hypot(pt_end[0] - pt_start[0], pt_end[1] - pt_start[1])
        return ((dist / dt) / self.ppm) * 3.6

    def _latest_track_timestamp(self, track_id: int) -> float | None:
        ts_history = self._track_timestamps.get(track_id)
        pending = self._pending_outliers.get(track_id)
        latest_ts = ts_history[-1] if ts_history else None
        if pending is not None and (latest_ts is None or pending[1] > latest_ts):
            return pending[1]
        return latest_ts

    def _handle_outlier_step(
        self,
        track_id: int,
        projected_pt: tuple[float, float],
        current_ts: float,
    ) -> tuple[str, tuple[tuple[float, float], float] | None]:
        """
        Checks an incoming observation against `max_speed_kmh`.
        Returns (action, anchor) where action is one of:
        - "accept": append observation onto existing track history
        - "reanchor": confirm 2-frame ID switch anchored at `anchor`
        - "hold": hold observation as a likely single-frame glitch
        - "reset": valid history expired past `max_track_gap_sec`; restart fresh
        """
        max_speed = self.max_speed_kmh
        if max_speed is None:
            return "accept", None

        history = self.tracks[track_id]
        ts_history = self._track_timestamps[track_id]
        valid_gap_expired = (
            self.max_track_gap_sec is not None
            and (current_ts - ts_history[-1]) > self.max_track_gap_sec
        )

        if not valid_gap_expired:
            step_kmh = self._segment_speed_kmh(
                history[-1], ts_history[-1], projected_pt, current_ts
            )
            if self._within_speed_limit(step_kmh, max_speed):
                return "accept", None

        pending = self._pending_outliers.get(track_id)
        if pending is not None:
            cand_pt, cand_ts = pending
            cand_speed = self._segment_speed_kmh(
                cand_pt, cand_ts, projected_pt, current_ts
            )
            if self._within_speed_limit(cand_speed, max_speed):
                return "reanchor", pending

        if valid_gap_expired:
            return "reset", None

        return "hold", None

    def _project_point(self, pt: tuple[float, float]) -> tuple[float, float]:
        """Projects a 2D image point onto the flat road plane using the homography matrix."""
        x, y = self._validate_point(pt, name="point")
        if self.H is None:
            return x, y

        z = self.H[2][0] * x + self.H[2][1] * y + self.H[2][2]
        if not math.isfinite(z) or abs(z) < 1e-9:
            return x, y

        proj_x = (self.H[0][0] * x + self.H[0][1] * y + self.H[0][2]) / z
        proj_y = (self.H[1][0] * x + self.H[1][1] * y + self.H[1][2]) / z
        if not (math.isfinite(proj_x) and math.isfinite(proj_y)):
            return x, y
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
        cx, cy = self._validate_point(centroid, name="centroid")

        if timestamp is not None:
            if isinstance(timestamp, bool):
                raise ValueError("timestamp must be finite")
            current_ts = float(timestamp)
            if not math.isfinite(current_ts):
                raise ValueError("timestamp must be finite")
        else:
            current_ts = None

        latest_ts = self._latest_track_timestamp(track_id)
        if current_ts is None:
            if latest_ts is not None:
                next_ts = latest_ts + (1.0 / self.fps)
                if not math.isfinite(next_ts) or next_ts <= latest_ts:
                    raise ValueError(
                        "cannot advance timestamp automatically; "
                        "provide an explicit timestamp"
                    )
                current_ts = next_ts
            else:
                current_ts = 0.0
        elif latest_ts is not None and current_ts <= latest_ts:
            raise ValueError("timestamp must be strictly greater than previous track timestamp")

        # Apply perspective transformation if homography matrix is provided
        projected_pt = self._project_point((cx, cy))

        # Reset stale track state if the observation gap exceeds max_track_gap_sec
        if (
            self.max_track_gap_sec is not None
            and latest_ts is not None
            and (current_ts - latest_ts) > self.max_track_gap_sec
        ):
            self.purge_track(track_id)

        history = self.tracks.get(track_id)
        ts_history = self._track_timestamps.get(track_id)
        if not history or not ts_history:
            self.tracks[track_id] = deque([projected_pt], maxlen=self.smoothing_window)
            self._track_timestamps[track_id] = deque(
                [current_ts], maxlen=self.smoothing_window
            )
            return self._empty_telemetry()

        action = "accept"
        reanchor_anchor: tuple[tuple[float, float], float] | None = None
        if self.max_speed_kmh is not None:
            if (
                self.max_track_gap_sec is None
                and not math.isfinite(current_ts - ts_history[-1])
            ):
                raise ValueError("elapsed time must be finite")
            action, reanchor_anchor = self._handle_outlier_step(
                track_id, projected_pt, current_ts
            )
            if action == "hold":
                self._pending_outliers[track_id] = (projected_pt, current_ts)
                return self._held_telemetry(track_id)
            if action == "reset":
                self.purge_track(track_id)
                self.tracks[track_id] = deque(
                    [projected_pt], maxlen=self.smoothing_window
                )
                self._track_timestamps[track_id] = deque(
                    [current_ts], maxlen=self.smoothing_window
                )
                return self._empty_telemetry()

        # Compute candidate window velocity before mutating track state
        if action == "reanchor" and reanchor_anchor is not None:
            start_pt, start_ts = reanchor_anchor
            prev_ts = start_ts
        elif len(history) == self.smoothing_window:
            start_pt = history[1]
            start_ts = ts_history[1]
            prev_ts = ts_history[-1]
        else:
            start_pt = history[0]
            start_ts = ts_history[0]
            prev_ts = ts_history[-1]

        end_pt = projected_pt
        dx = end_pt[0] - start_pt[0]
        dy = end_pt[1] - start_pt[1]
        pixel_distance = math.hypot(dx, dy)

        elapsed_time = current_ts - start_ts
        if not math.isfinite(elapsed_time):
            raise ValueError("elapsed time must be finite")
        if elapsed_time <= 0:
            return self._empty_telemetry()

        # Raw velocity calculations
        pixels_per_sec = pixel_distance / elapsed_time
        meters_per_sec = pixels_per_sec / self.ppm
        kmh = meters_per_sec * 3.6
        mph = kmh * 0.621371
        if not (
            math.isfinite(pixels_per_sec)
            and math.isfinite(meters_per_sec)
            and math.isfinite(kmh)
            and math.isfinite(mph)
        ):
            raise ValueError("computed velocity must be finite")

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

        # Commit validated observation and reset prior state on 2-frame re-anchor
        if action == "reanchor" and reanchor_anchor is not None:
            cand_pt, cand_ts = reanchor_anchor
            history.clear()
            ts_history.clear()
            history.append(cand_pt)
            ts_history.append(cand_ts)
            self._last_speeds.pop(track_id, None)
            self._last_telemetry.pop(track_id, None)
            self._pending_outliers.pop(track_id, None)
            self._clear_active_zone_violations(track_id=track_id)
        else:
            self._pending_outliers.pop(track_id, None)

        history.append(projected_pt)
        ts_history.append(current_ts)

        # Acceleration estimation (m/s^2) using actual inter-frame delta time
        dt = current_ts - prev_ts
        last_speed = self._last_speeds.get(track_id)
        acceleration = 0.0
        if last_speed is not None and dt > 0:
            raw_accel = (meters_per_sec - last_speed) / dt
            if math.isfinite(raw_accel):
                acceleration = round(raw_accel, 2)
        self._last_speeds[track_id] = meters_per_sec
        self.all_recorded_speeds.append(kmh)

        telemetry = {
            "kmh": round(kmh, 2),
            "mph": round(mph, 2),
            "pixels_per_sec": round(pixels_per_sec, 2),
            "heading_deg": heading_deg,
            "direction": cardinal,
            "acceleration_mps2": acceleration,
        }
        self._last_telemetry[track_id] = dict(telemetry)
        return telemetry

    def is_speeding(self, track_id: int, speed_limit_kmh: float = 60.0) -> bool:
        """Checks if the tracked vehicle's current velocity exceeds a specified speed limit."""
        limit = self._validate_positive_finite(speed_limit_kmh, "speed_limit_kmh")
        last_speed_mps = self._last_speeds.get(track_id)
        if last_speed_mps is None:
            return False
        return self._exceeds_speed_limit(last_speed_mps * 3.6, limit)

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
        pdx = px - x1
        pdy = py - y1
        if not (
            math.isfinite(dx)
            and math.isfinite(dy)
            and math.isfinite(pdx)
            and math.isfinite(pdy)
        ):
            dx = x2 * 0.5 - x1 * 0.5
            dy = y2 * 0.5 - y1 * 0.5
            pdx = px * 0.5 - x1 * 0.5
            pdy = py * 0.5 - y1 * 0.5
            tol *= 0.5
        max_d = max(abs(dx), abs(dy))
        if max_d <= tol:
            seg_len = math.hypot(dx, dy)
            if seg_len <= tol:
                return math.hypot(pdx, pdy) <= tol
        nx = dx / max_d
        ny = dy / max_d
        seg_len = math.hypot(nx, ny)
        ux = nx / seg_len
        uy = ny / seg_len
        perp_dist = abs(pdx * uy - pdy * ux)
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
        validated_limit = self._validate_positive_finite(speed_limit_kmh, "speed_limit_kmh")
        bounds_err = "polygon_bounds must contain at least 3 vertices"
        if self._sequence_length(polygon_bounds, bounds_err) < 3:
            raise ValueError(bounds_err)

        validated_polygon: list[tuple[float, float]] = [
            self._validate_point(vertex, name="polygon vertex") for vertex in polygon_bounds
        ]

        self._clear_active_zone_violations(zone_id=zone_id)
        self.zones[zone_id] = {
            "polygon": validated_polygon,
            "speed_limit_kmh": validated_limit,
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
        centroid_err = "centroid must be a 2D (x, y) coordinate"
        if self._sequence_length(pt, centroid_err) != 2:
            raise ValueError(centroid_err)
        if isinstance(pt[0], bool) or isinstance(pt[1], bool):
            return False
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
                    dy = p2y - p1y
                    if math.isfinite(dy):
                        t = (y - p1y) / dy
                    else:
                        t = (y * 0.5 - p1y * 0.5) / (p2y * 0.5 - p1y * 0.5)
                    dx = p2x - p1x
                    if math.isfinite(dx):
                        x_inters = p1x + t * dx
                    else:
                        x_inters = p1x * (1.0 - t) + p2x * t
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
        centroid_err = "centroid must be a 2D (x, y) coordinate"
        if self._sequence_length(centroid, centroid_err) != 2:
            raise ValueError(centroid_err)

        raw_x, raw_y = centroid[0], centroid[1]
        parsed_pt: tuple[float, float] | None = None
        if not (isinstance(raw_x, bool) or isinstance(raw_y, bool)):
            cx, cy = float(raw_x), float(raw_y)
            if math.isfinite(cx) and math.isfinite(cy):
                parsed_pt = (cx, cy)

        last_speed_mps = self._last_speeds.get(track_id)
        if last_speed_mps is None or parsed_pt is None:
            self._clear_active_zone_violations(track_id=track_id)
            return None

        current_kmh = last_speed_mps * 3.6
        violated_zones: list[tuple[str, float, float]] = []

        for zone_id, zone_data in self.zones.items():
            limit = zone_data["speed_limit_kmh"]
            if self._exceeds_speed_limit(current_kmh, limit) and self._point_in_polygon(
                parsed_pt, zone_data["polygon"]
            ):
                violated_zones.append((zone_id, limit, current_kmh - limit))
            else:
                self._active_zone_violations.pop((track_id, zone_id), None)

        if not violated_zones:
            return None

        rounded_speed = round(current_kmh, 2)
        for zone_id, _limit, delta in violated_zones:
            active_violation = self._active_zone_violations.get((track_id, zone_id))
            if (
                active_violation is not None
                and rounded_speed > active_violation["speed_kmh"]
            ):
                rounded_zone_excess = round(delta, 2)
                active_violation["speed_kmh"] = rounded_speed
                active_violation["excess_kmh"] = rounded_zone_excess
                active_violation["severity"] = self._classify_severity(
                    rounded_zone_excess
                )

        best_zone_id, best_limit, best_delta = max(
            violated_zones,
            key=lambda item: (item[2], -item[1]),
        )
        active_key = (track_id, best_zone_id)
        existing = self._active_zone_violations.get(active_key)
        if existing is not None:
            return existing

        rounded_excess = round(best_delta, 2)
        violation = {
            "track_id": track_id,
            "zone_id": best_zone_id,
            "speed_kmh": rounded_speed,
            "speed_limit_kmh": round(best_limit, 2),
            "excess_kmh": rounded_excess,
            "severity": self._classify_severity(rounded_excess),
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
        ref_limit = self._validate_positive_finite(reference_speed_limit_kmh, "reference_speed_limit_kmh")
        if not self.all_recorded_speeds:
            return {
                "total_speed_samples": 0,
                "mean_speed_kmh": 0.0,
                "median_speed_kmh": 0.0,
                "speed_85th_percentile_kmh": 0.0,
                "peak_speed_kmh": 0.0,
                "compliance_rate_pct": 100.0,
                "total_violations_logged": len(self.violations),
            }

        sorted_speeds = sorted(self.all_recorded_speeds)
        n = len(sorted_speeds)
        raw_mean = sum(sorted_speeds) / n
        mean_speed = (
            raw_mean
            if math.isfinite(raw_mean)
            else sum(s / n for s in sorted_speeds)
        )
        mid = n // 2
        if n % 2 == 1:
            median_speed = sorted_speeds[mid]
        else:
            lo, hi = sorted_speeds[mid - 1], sorted_speeds[mid]
            median_speed = lo + (hi - lo) / 2.0
        idx_85 = min(math.ceil(0.85 * n) - 1, n - 1)
        speed_85th = sorted_speeds[max(0, idx_85)]
        peak_speed = sorted_speeds[-1]

        compliant_count = sum(
            1 for s in sorted_speeds if self._within_speed_limit(s, ref_limit)
        )
        compliance_rate = (compliant_count / n) * 100.0

        return {
            "total_speed_samples": n,
            "mean_speed_kmh": round(mean_speed, 2),
            "median_speed_kmh": round(median_speed, 2),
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
        self._last_telemetry.pop(track_id, None)
        self._pending_outliers.pop(track_id, None)
        self._clear_active_zone_violations(track_id=track_id)

    def purge_stale_tracks(self, current_timestamp: float, max_age_sec: float) -> list[int]:
        """Removes tracks whose latest observation is older than `max_age_sec`."""
        if isinstance(current_timestamp, bool) or not math.isfinite(float(current_timestamp)):
            raise ValueError("current_timestamp must be finite")
        if isinstance(max_age_sec, bool) or not math.isfinite(float(max_age_sec)) or float(max_age_sec) < 0:
            raise ValueError("max_age_sec must be a non-negative finite number")

        now_ts = float(current_timestamp)
        max_age = float(max_age_sec)
        stale_ids: list[int] = []
        for track_id in list(self.tracks):
            latest_ts = self._latest_track_timestamp(track_id)
            if latest_ts is None or (now_ts - latest_ts) > max_age:
                stale_ids.append(track_id)

        for track_id in stale_ids:
            self.purge_track(track_id)
        return stale_ids

