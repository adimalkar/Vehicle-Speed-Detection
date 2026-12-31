import math
import sys
import unittest

from speed_estimator import VehicleSpeedEstimator


class TestVehicleSpeedEstimator(unittest.TestCase):
    def setUp(self):
        # 10 pixels per meter, 30 FPS, window 5
        self.estimator = VehicleSpeedEstimator(pixels_per_meter=10.0, fps=30.0, smoothing_window=5)

    def test_speed_calculation(self):
        # Move vehicle across 5 frames: 10 pixels per frame
        # Total displacement = 40 pixels across 4 frame intervals = 4/30 = 0.1333s
        # Speed = 40 / 0.1333 = 300 pixels/sec = 30 m/s = 108 km/h
        for i in range(5):
            res = self.estimator.update_track(1, (100 + i * 10, 200))

        self.assertAlmostEqual(res["kmh"], 108.0, places=1)
        self.assertAlmostEqual(res["pixels_per_sec"], 300.0, places=1)
        self.assertEqual(res["direction"], "EASTBOUND")
        self.assertTrue(self.estimator.is_speeding(1, speed_limit_kmh=60.0))

    def test_initial_frame_schema_and_stationary_direction(self):
        first = self.estimator.update_track(1, (100, 200))
        self.assertEqual(
            set(first.keys()),
            {"kmh", "mph", "pixels_per_sec", "heading_deg", "direction", "acceleration_mps2"},
        )
        self.assertEqual(first["kmh"], 0.0)
        self.assertEqual(first["direction"], "STATIONARY")
        self.assertEqual(first["heading_deg"], 0.0)
        self.assertEqual(first["acceleration_mps2"], 0.0)

        # Stationary across subsequent frames must remain STATIONARY (not EASTBOUND)
        second = self.estimator.update_track(1, (100, 200))
        self.assertEqual(second["kmh"], 0.0)
        self.assertEqual(second["direction"], "STATIONARY")
        self.assertEqual(second["heading_deg"], 0.0)

    def test_cardinal_directions(self):
        # Northbound (decreasing Y)
        self.estimator.update_track(1, (100, 200))
        north = self.estimator.update_track(1, (100, 190))
        self.assertEqual(north["direction"], "NORTHBOUND")
        self.assertAlmostEqual(north["heading_deg"], -90.0, places=1)

        # Southbound (increasing Y)
        self.estimator.update_track(2, (100, 200))
        south = self.estimator.update_track(2, (100, 210))
        self.assertEqual(south["direction"], "SOUTHBOUND")
        self.assertAlmostEqual(south["heading_deg"], 90.0, places=1)

        # Westbound (decreasing X)
        self.estimator.update_track(3, (100, 200))
        west = self.estimator.update_track(3, (90, 200))
        self.assertEqual(west["direction"], "WESTBOUND")
        self.assertAlmostEqual(west["heading_deg"], 180.0, places=1)

    def test_variable_timestamps_and_frame_drops(self):
        # Vehicle moves at constant 300 px/s = 30 m/s = 108 km/h despite dropped frames
        self.estimator.update_track(1, (100, 200), timestamp=0.0)
        r1 = self.estimator.update_track(1, (130, 200), timestamp=0.1)  # 30px / 0.1s = 300 px/s
        r2 = self.estimator.update_track(1, (190, 200), timestamp=0.3)  # 90px / 0.3s = 300 px/s

        self.assertAlmostEqual(r1["kmh"], 108.0, places=2)
        self.assertAlmostEqual(r2["kmh"], 108.0, places=2)
        self.assertAlmostEqual(r2["acceleration_mps2"], 0.0, places=2)

        # Vehicle accelerates: over next 0.2s moves extra 100px -> total (290-100)=190px / 0.5s = 380 px/s = 38 m/s
        # Acceleration = (38.0 - 30.0) / 0.2 = 40.0 m/s^2
        r3 = self.estimator.update_track(1, (290, 200), timestamp=0.5)
        self.assertAlmostEqual(r3["pixels_per_sec"], 380.0, places=2)
        self.assertAlmostEqual(r3["acceleration_mps2"], 40.0, places=2)

    def test_invalid_timestamps_rejected_without_corrupting_track(self):
        self.estimator.update_track(1, (100, 200), timestamp=1.0)
        self.estimator.update_track(1, (130, 200), timestamp=1.1)

        with self.assertRaises(ValueError):
            self.estimator.update_track(1, (140, 200), timestamp=1.1)  # duplicate
        with self.assertRaises(ValueError):
            self.estimator.update_track(1, (140, 200), timestamp=0.9)  # out-of-order
        with self.assertRaises(ValueError):
            self.estimator.update_track(1, (140, 200), timestamp=math.nan)

        # Valid subsequent frame still computes accurately using uncorrupted history
        res = self.estimator.update_track(1, (160, 200), timestamp=1.2)
        self.assertAlmostEqual(res["pixels_per_sec"], 300.0, places=2)
        self.assertAlmostEqual(res["kmh"], 108.0, places=2)

    def test_homography_projection_and_near_zero_z_guard(self):
        # Scale X by 2x via homography
        h_scale = [
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        est = VehicleSpeedEstimator(pixels_per_meter=10.0, fps=10.0, smoothing_window=3, homography_matrix=h_scale)
        est.update_track(1, (10, 0), timestamp=0.0)
        res = est.update_track(1, (20, 0), timestamp=0.1)
        # Projected x moves from 20 to 40 -> 20 px / 0.1 s = 200 px/s = 20 m/s = 72 km/h
        self.assertAlmostEqual(res["kmh"], 72.0, places=2)

        # Near-zero homogeneous denominator should fall back safely instead of exploding/ZeroDivisionError
        h_singular = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1e-12],
        ]
        est_singular = VehicleSpeedEstimator(homography_matrix=h_singular)
        self.assertEqual(est_singular._project_point((50, 60)), (50.0, 60.0))

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            VehicleSpeedEstimator(fps=0.0)
        with self.assertRaises(ValueError):
            VehicleSpeedEstimator(fps=-30.0)
        with self.assertRaises(ValueError):
            VehicleSpeedEstimator(fps=math.inf)
        with self.assertRaises(ValueError):
            VehicleSpeedEstimator(smoothing_window=1)
        with self.assertRaises(ValueError):
            VehicleSpeedEstimator(homography_matrix=[[1.0, 0.0], [0.0, 1.0]])

    def test_zone_violation_detection(self):
        # Define a square zone around x: [100, 300], y: [100, 300] with 50 km/h limit
        zone_bounds = [(100, 100), (300, 100), (300, 300), (100, 300)]
        self.estimator.define_speed_zone("school_zone", zone_bounds, speed_limit_kmh=50.0)

        # Vehicle traveling at 108 km/h inside the zone
        for i in range(5):
            self.estimator.update_track(1, (150 + i * 10, 200))

        violation = self.estimator.check_zone_violation(1, (190, 200))
        self.assertIsNotNone(violation)
        self.assertEqual(violation["zone_id"], "school_zone")
        self.assertGreater(violation["speed_kmh"], 50.0)
        self.assertEqual(violation["severity"], "CRITICAL")  # Excess > 30 km/h

        # Point outside zone should not trigger violation
        outside_violation = self.estimator.check_zone_violation(1, (50, 50))
        self.assertIsNone(outside_violation)

    def test_traffic_flow_analytics(self):
        # Empty state analytics
        empty_stats = self.estimator.get_traffic_flow_analytics()
        self.assertEqual(empty_stats["total_speed_samples"], 0)
        self.assertEqual(empty_stats["compliance_rate_pct"], 100.0)

        # Feed multiple tracks
        # Track 1: 54 km/h (5 px/frame)
        for i in range(5):
            self.estimator.update_track(1, (100 + i * 5, 100))
        # Track 2: 108 km/h (10 px/frame)
        for i in range(5):
            self.estimator.update_track(2, (100 + i * 10, 200))

        stats = self.estimator.get_traffic_flow_analytics(reference_speed_limit_kmh=60.0)
        self.assertGreater(stats["total_speed_samples"], 0)
        self.assertGreater(stats["mean_speed_kmh"], 0)
        self.assertGreater(stats["speed_85th_percentile_kmh"], 0)
        self.assertLessEqual(stats["compliance_rate_pct"], 100.0)

    def test_purge_track(self):
        self.estimator.update_track(9, (100, 100), timestamp=0.0)
        self.estimator.update_track(9, (110, 100), timestamp=0.1)
        self.assertIn(9, self.estimator.tracks)
        self.estimator.purge_track(9)
        self.assertNotIn(9, self.estimator.tracks)
        self.assertNotIn(9, self.estimator._track_timestamps)
        self.assertNotIn(9, self.estimator._last_speeds)
        self.assertFalse(self.estimator.is_speeding(9))

        # Re-using purged track ID starts fresh without timestamp conflict
        res = self.estimator.update_track(9, (200, 200), timestamp=0.0)
        self.assertEqual(res["kmh"], 0.0)
        self.assertEqual(res["direction"], "STATIONARY")

    def test_zone_violation_deduplication_and_peak_update(self):
        zone_bounds = [(100, 100), (400, 100), (400, 300), (100, 300)]
        self.estimator.define_speed_zone("school_zone", zone_bounds, speed_limit_kmh=50.0)

        # Frame 0 -> 1: 20 px in 0.1s = 200 px/s = 20 m/s = 72 km/h (MODERATE: +22 km/h)
        self.estimator.update_track(1, (150, 200), timestamp=0.0)
        self.estimator.update_track(1, (170, 200), timestamp=0.1)
        v1 = self.estimator.check_zone_violation(1, (170, 200))
        self.assertIsNotNone(v1)
        self.assertEqual(v1["severity"], "MODERATE")
        self.assertEqual(len(self.estimator.violations), 1)

        # Still inside zone at same speed -> no duplicate violation logged
        self.estimator.update_track(1, (190, 200), timestamp=0.2)
        v2 = self.estimator.check_zone_violation(1, (190, 200))
        self.assertIsNotNone(v2)
        self.assertEqual(len(self.estimator.violations), 1)

        # Accelerates inside zone: window [0.0..0.3] -> 100 px / 0.3s = 333.33 px/s = 120 km/h (CRITICAL)
        self.estimator.update_track(1, (250, 200), timestamp=0.3)
        v3 = self.estimator.check_zone_violation(1, (250, 200))
        self.assertIsNotNone(v3)
        self.assertEqual(len(self.estimator.violations), 1)
        self.assertEqual(v3["severity"], "CRITICAL")
        self.assertAlmostEqual(v3["speed_kmh"], 120.0, places=1)

        # Slight deceleration while still speeding keeps peak speed of the incident
        self.estimator.update_track(1, (265, 200), timestamp=0.4)
        v4 = self.estimator.check_zone_violation(1, (265, 200))
        self.assertIsNotNone(v4)
        self.assertAlmostEqual(v4["speed_kmh"], 120.0, places=1)
        self.assertEqual(len(self.estimator.violations), 1)

        # Exit zone -> clears active state; re-entering while speeding logs a second incident
        self.assertIsNone(self.estimator.check_zone_violation(1, (450, 200)))
        v5 = self.estimator.check_zone_violation(1, (270, 200))
        self.assertIsNotNone(v5)
        self.assertEqual(len(self.estimator.violations), 2)

        # Purging track also clears active incident so re-using track ID logs a fresh incident
        self.estimator.purge_track(1)
        self.estimator.update_track(1, (150, 200), timestamp=1.0)
        self.estimator.update_track(1, (170, 200), timestamp=1.1)
        self.assertIsNotNone(self.estimator.check_zone_violation(1, (170, 200)))
        self.assertEqual(len(self.estimator.violations), 3)

    def test_overlapping_zones_selects_strictest_violation(self):
        # Define broader corridor (80 km/h) before nested school zone (40 km/h)
        self.estimator.define_speed_zone(
            "corridor",
            [(0, 0), (500, 0), (500, 500), (0, 500)],
            speed_limit_kmh=80.0,
        )
        self.estimator.define_speed_zone(
            "school_zone",
            [(100, 100), (300, 100), (300, 300), (100, 300)],
            speed_limit_kmh=40.0,
        )

        # 25 px / 0.1s = 250 px/s = 25 m/s = 90 km/h
        self.estimator.update_track(1, (50, 200), timestamp=0.0)
        self.estimator.update_track(1, (75, 200), timestamp=0.1)

        # First inside corridor only -> MINOR (+10 km/h)
        v_corridor = self.estimator.check_zone_violation(1, (75, 200))
        self.assertEqual(v_corridor["zone_id"], "corridor")
        self.assertEqual(v_corridor["severity"], "MINOR")

        # Enters nested school_zone -> selects strictest zone (CRITICAL: +50 km/h)
        v_school = self.estimator.check_zone_violation(1, (200, 200))
        self.assertEqual(v_school["zone_id"], "school_zone")
        self.assertEqual(v_school["severity"], "CRITICAL")
        self.assertEqual(len(self.estimator.violations), 2)

        # Exits school_zone back into corridor without leaving corridor -> still 2 logged incidents
        v_back = self.estimator.check_zone_violation(1, (350, 200))
        self.assertEqual(v_back["zone_id"], "corridor")
        self.assertEqual(len(self.estimator.violations), 2)

    def test_polygon_boundary_and_concave_containment(self):
        square = [(100, 100), (300, 100), (300, 300), (100, 300)]
        self.estimator.define_speed_zone("square", square, speed_limit_kmh=50.0)
        for pt in [(100, 200), (300, 200), (200, 100), (200, 300), (100, 100), (300, 300)]:
            self.assertTrue(self.estimator._point_in_polygon(pt, square), f"Expected boundary point {pt} inside")
        for pt in [(99, 200), (301, 200), (200, 99), (200, 301), (math.nan, 200)]:
            self.assertFalse(self.estimator._point_in_polygon(pt, square), f"Expected point {pt} outside")

        # Concave L-shaped polygon
        l_shape = [(0, 0), (200, 0), (200, 100), (100, 100), (100, 200), (0, 200)]
        self.assertTrue(self.estimator._point_in_polygon((50, 50), l_shape))
        self.assertTrue(self.estimator._point_in_polygon((150, 50), l_shape))
        self.assertTrue(self.estimator._point_in_polygon((100, 100), l_shape))
        self.assertFalse(self.estimator._point_in_polygon((150, 150), l_shape))

    def test_define_speed_zone_validation_and_redefinition(self):
        with self.assertRaises(ValueError):
            self.estimator.define_speed_zone("   ", [(0, 0), (10, 0), (10, 10)], speed_limit_kmh=50.0)
        with self.assertRaises(ValueError):
            self.estimator.define_speed_zone("z1", [(0, 0), (10, 0)], speed_limit_kmh=50.0)
        with self.assertRaises(ValueError):
            self.estimator.define_speed_zone("z1", [(0, 0), (10, math.inf), (10, 10)], speed_limit_kmh=50.0)
        with self.assertRaises(ValueError):
            self.estimator.define_speed_zone("z1", [(0, 0), (10, 0), (10, 10)], speed_limit_kmh=0.0)
        with self.assertRaises(ValueError):
            self.estimator.define_speed_zone("z1", [(0, 0), (10, 0), (10, 10)], speed_limit_kmh=math.nan)

        # Defensive copy prevents external mutation of stored zone polygon
        bounds = [(0, 0), (200, 0), (200, 200), (0, 200)]
        self.estimator.define_speed_zone("z1", bounds, speed_limit_kmh=40.0)
        bounds.clear()
        self.assertEqual(len(self.estimator.zones["z1"]["polygon"]), 4)

        # Redefining a zone resets active incident state for that zone
        self.estimator.update_track(1, (50, 50), timestamp=0.0)
        self.estimator.update_track(1, (70, 50), timestamp=0.1)
        self.assertIsNotNone(self.estimator.check_zone_violation(1, (70, 50)))
        self.assertEqual(len(self.estimator.violations), 1)
        self.estimator.define_speed_zone("z1", [(0, 0), (200, 0), (200, 200), (0, 200)], speed_limit_kmh=30.0)
        v_redefined = self.estimator.check_zone_violation(1, (70, 50))
        self.assertEqual(v_redefined["speed_limit_kmh"], 30.0)
        self.assertEqual(len(self.estimator.violations), 2)

    def test_extended_constructor_validation_and_homography_copy(self):
        for bad_ppm in (0.0, -5.0, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                VehicleSpeedEstimator(pixels_per_meter=bad_ppm)
        for bad_limit in (0.0, -10.0, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                VehicleSpeedEstimator(max_speed_kmh=bad_limit)
            with self.assertRaises(ValueError):
                VehicleSpeedEstimator(max_track_gap_sec=bad_limit)
        with self.assertRaises(ValueError):
            VehicleSpeedEstimator(fps=True)
        with self.assertRaises(ValueError):
            VehicleSpeedEstimator(smoothing_window=True)
        with self.assertRaises(ValueError):
            VehicleSpeedEstimator(
                homography_matrix=[[1.0, 0.0, 0.0], [0.0, math.nan, 0.0], [0.0, 0.0, 1.0]]
            )

        # Mutating caller's homography matrix after construction must not alter projections
        h_matrix = [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        est = VehicleSpeedEstimator(homography_matrix=h_matrix)
        h_matrix[0][0] = 99.0
        self.assertEqual(est._project_point((10, 5)), (20.0, 5.0))

        # Overflowing projection falls back cleanly to finite input coordinates
        h_overflow = [[1e308, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1e-8]]
        est_overflow = VehicleSpeedEstimator(homography_matrix=h_overflow)
        self.assertEqual(est_overflow._project_point((10.0, 20.0)), (10.0, 20.0))

    def test_invalid_centroids_rejected_atomically_without_poisoning_state(self):
        # Malformed or non-finite centroids on a brand-new track must not leak empty deques
        for bad_pt in ((math.nan, 200.0), (100.0, math.inf), (100.0,), "12", (True, 200.0)):
            with self.assertRaises(ValueError):
                self.estimator.update_track(99, bad_pt, timestamp=0.0)
            self.assertNotIn(99, self.estimator.tracks)
            self.assertNotIn(99, self.estimator._track_timestamps)

        # Valid track remains uncorrupted when a bad centroid arrives mid-stream
        self.estimator.update_track(1, (100.0, 200.0), timestamp=0.0)
        self.estimator.update_track(1, (110.0, 200.0), timestamp=0.1)
        with self.assertRaises(ValueError):
            self.estimator.update_track(1, (math.nan, 200.0), timestamp=0.2)

        res = self.estimator.update_track(1, (120.0, 200.0), timestamp=0.2)
        self.assertAlmostEqual(res["kmh"], 36.0, places=2)
        self.assertTrue(all(math.isfinite(s) for s in self.estimator.all_recorded_speeds))

        # Invalid speed limit parameters in query/analytics methods are rejected
        with self.assertRaises(ValueError):
            self.estimator.is_speeding(1, speed_limit_kmh=math.nan)
        with self.assertRaises(ValueError):
            self.estimator.get_traffic_flow_analytics(reference_speed_limit_kmh=0.0)

        # Zone checks reject malformed coordinates cleanly and clear on non-finite centroids
        self.estimator.define_speed_zone("z1", [(0, 0), (300, 0), (300, 300), (0, 300)], speed_limit_kmh=20.0)
        self.assertIsNotNone(self.estimator.check_zone_violation(1, (120.0, 200.0)))
        with self.assertRaises(ValueError):
            self.estimator.check_zone_violation(1, (120.0,))
        self.assertIn((1, "z1"), self.estimator._active_zone_violations)
        self.assertIsNone(self.estimator.check_zone_violation(1, (math.nan, 200.0)))
        self.assertNotIn((1, "z1"), self.estimator._active_zone_violations)

    def test_outlier_rejection_and_two_frame_reanchor(self):
        est = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=5,
            max_speed_kmh=180.0,
        )
        # Steady 36 km/h (10 px per 0.1s)
        est.update_track(1, (100.0, 200.0), timestamp=0.0)
        r1 = est.update_track(1, (110.0, 200.0), timestamp=0.1)
        self.assertAlmostEqual(r1["kmh"], 36.0, places=2)

        # Single-frame teleportation glitch (500 px in 0.1s = 1800 km/h) is held, not recorded
        r_glitch = est.update_track(1, (610.0, 200.0), timestamp=0.2)
        self.assertAlmostEqual(r_glitch["kmh"], 36.0, places=2)
        self.assertEqual(r_glitch["acceleration_mps2"], 0.0)
        self.assertEqual(len(est.all_recorded_speeds), 1)

        # Monotonicity still respects the timestamp of the rejected observation
        with self.assertRaises(ValueError):
            est.update_track(1, (120.0, 200.0), timestamp=0.2)

        # Next valid frame resumes cleanly from (110, 200) -> (130, 200) over 0.3s = 36 km/h
        r_resume = est.update_track(1, (130.0, 200.0), timestamp=0.3)
        self.assertAlmostEqual(r_resume["kmh"], 36.0, places=2)
        self.assertEqual(len(est.all_recorded_speeds), 2)

        # Two consecutive consistent detections at a new location (ID switch) re-anchor the track
        est.define_speed_zone("z", [(0, 0), (1000, 0), (1000, 1000), (0, 1000)], speed_limit_kmh=20.0)
        self.assertIsNotNone(est.check_zone_violation(1, (130.0, 200.0)))
        r_switch_1 = est.update_track(1, (800.0, 200.0), timestamp=0.4)
        self.assertAlmostEqual(r_switch_1["kmh"], 36.0, places=2)
        r_switch_2 = est.update_track(1, (815.0, 200.0), timestamp=0.5)
        self.assertAlmostEqual(r_switch_2["kmh"], 54.0, places=2)
        self.assertEqual(r_switch_2["acceleration_mps2"], 0.0)
        # Active zone incident was reset during re-anchoring
        self.assertNotIn((1, "z"), est._active_zone_violations)

    def test_max_track_gap_reset_and_purge_stale_tracks(self):
        est = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=5,
            max_track_gap_sec=1.0,
        )
        est.define_speed_zone("z", [(0, 0), (500, 0), (500, 500), (0, 500)], speed_limit_kmh=20.0)

        est.update_track(1, (100.0, 100.0), timestamp=0.0)
        est.update_track(1, (120.0, 100.0), timestamp=0.1)  # 72 km/h
        self.assertIsNotNone(est.check_zone_violation(1, (120.0, 100.0)))

        # Track 1 disappears for 2.0s (> max_track_gap_sec=1.0) and re-appears elsewhere
        reset_res = est.update_track(1, (400.0, 400.0), timestamp=2.1)
        self.assertEqual(reset_res["kmh"], 0.0)
        self.assertEqual(reset_res["direction"], "STATIONARY")
        self.assertNotIn((1, "z"), est._active_zone_violations)
        self.assertFalse(est.is_speeding(1, speed_limit_kmh=20.0))

        # Track 2 is fresh at t=2.0, Track 1 is at t=2.1 -> purge stale older than 0.5s at t=2.6
        est.update_track(2, (50.0, 50.0), timestamp=2.0)
        purged = est.purge_stale_tracks(current_timestamp=2.6, max_age_sec=0.5)
        self.assertEqual(purged, [2])
        self.assertNotIn(2, est.tracks)
        self.assertIn(1, est.tracks)

        with self.assertRaises(ValueError):
            est.purge_stale_tracks(current_timestamp=math.nan, max_age_sec=1.0)
        with self.assertRaises(ValueError):
            est.purge_stale_tracks(current_timestamp=3.0, max_age_sec=-0.1)

    def test_zone_severity_matches_rounded_excess_and_analytics_median(self):
        # Empty analytics includes median_speed_kmh = 0.0
        self.assertEqual(self.estimator.get_traffic_flow_analytics()["median_speed_kmh"], 0.0)

        # 20.8325 px in 0.1s = 208.325 px/s = 20.8325 m/s = 74.997 km/h
        # Against 60.0 km/h limit: raw delta=14.997, rounded excess=15.00 -> MODERATE
        self.estimator.define_speed_zone("z_mod", [(0, 0), (500, 0), (500, 500), (0, 500)], speed_limit_kmh=60.0)
        self.estimator.update_track(1, (100.0, 100.0), timestamp=0.0)
        self.estimator.update_track(1, (120.8325, 100.0), timestamp=0.1)
        violation = self.estimator.check_zone_violation(1, (120.8325, 100.0))
        self.assertEqual(violation["excess_kmh"], 15.0)
        self.assertEqual(violation["severity"], "MODERATE")

        # Add 2 more samples to verify median calculation on odd (3) and even (4) sample counts
        self.estimator.update_track(2, (0.0, 0.0), timestamp=0.0)
        self.estimator.update_track(2, (10.0, 0.0), timestamp=0.1)  # 36.0 km/h
        self.estimator.update_track(3, (0.0, 0.0), timestamp=0.0)
        self.estimator.update_track(3, (25.0, 0.0), timestamp=0.1)  # 90.0 km/h
        stats_odd = self.estimator.get_traffic_flow_analytics()
        self.assertAlmostEqual(stats_odd["median_speed_kmh"], 75.0, places=2)

        self.estimator.update_track(4, (0.0, 0.0), timestamp=0.0)
        self.estimator.update_track(4, (15.0, 0.0), timestamp=0.1)  # 54.0 km/h
        # Sorted speeds: [36.0, 54.0, 74.997, 90.0] -> median = (54.0 + 74.997) / 2 = 64.50
        stats_even = self.estimator.get_traffic_flow_analytics()
        self.assertAlmostEqual(stats_even["median_speed_kmh"], 64.5, places=2)

    def test_exact_speed_threshold_not_falsely_flagged_by_float_precision(self):
        # 15 px in 0.1s at 9.0 ppm = (150 / 9.0) * 3.6 = 60.0 km/h exactly,
        # which evaluates to 60.00000000000001 in IEEE 754 float arithmetic.
        est = VehicleSpeedEstimator(
            pixels_per_meter=9.0,
            fps=10.0,
            smoothing_window=2,
            max_speed_kmh=60.0,
        )
        est.define_speed_zone(
            "z60", [(0, 0), (500, 0), (500, 500), (0, 500)], speed_limit_kmh=60.0
        )
        est.update_track(1, (0.0, 100.0), timestamp=0.0)
        res = est.update_track(1, (15.0, 100.0), timestamp=0.1)
        self.assertEqual(res["kmh"], 60.0)
        self.assertFalse(est.is_speeding(1, speed_limit_kmh=60.0))
        self.assertIsNone(est.check_zone_violation(1, (15.0, 100.0)))
        analytics = est.get_traffic_flow_analytics(reference_speed_limit_kmh=60.0)
        self.assertEqual(analytics["compliance_rate_pct"], 100.0)

    def test_pending_outlier_reanchor_respects_latest_timestamp_for_gap(self):
        est = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=5,
            max_speed_kmh=180.0,
            max_track_gap_sec=0.5,
        )
        est.update_track(1, (100.0, 200.0), timestamp=0.0)
        est.update_track(1, (110.0, 200.0), timestamp=0.1)

        # First ID-switch observation at t=0.5 (0.4s after t=0.1 <= 0.5s gap)
        held = est.update_track(1, (800.0, 200.0), timestamp=0.5)
        self.assertAlmostEqual(held["kmh"], 36.0, places=2)

        # Confirming observation at t=0.7 is only 0.2s after pending outlier,
        # so it must confirm the 2-frame re-anchor rather than purging the track.
        reanchored = est.update_track(1, (815.0, 200.0), timestamp=0.7)
        self.assertAlmostEqual(reanchored["kmh"], 27.0, places=2)
        self.assertEqual(reanchored["direction"], "EASTBOUND")

        # Exceeding max_track_gap_sec past the pending outlier timestamp purges cleanly
        est.update_track(1, (100.0, 200.0), timestamp=0.8)
        reset = est.update_track(1, (110.0, 200.0), timestamp=1.5)
        self.assertEqual(reset["kmh"], 0.0)
        self.assertEqual(reset["direction"], "STATIONARY")

    def test_non_sequence_homography_and_zone_bounds_raise_value_error(self):
        for bad_matrix in (123, [1, 2, 3], "bad"):
            with self.assertRaises(ValueError):
                VehicleSpeedEstimator(homography_matrix=bad_matrix)
        for bad_bounds in (None, 123, "abc"):
            with self.assertRaises(ValueError):
                self.estimator.define_speed_zone(
                    "bad", bad_bounds, speed_limit_kmh=50.0
                )

    def test_auto_timestamp_precision_loss_raises_without_corrupting_track(self):
        for max_speed in (None, 180.0):
            est = VehicleSpeedEstimator(
                pixels_per_meter=10.0,
                fps=30.0,
                max_speed_kmh=max_speed,
            )
            est.update_track(1, (0.0, 0.0), timestamp=1e16)
            with self.assertRaises(ValueError):
                est.update_track(1, (10.0, 0.0))
            self.assertEqual(list(est._track_timestamps[1]), [1e16])

        est = VehicleSpeedEstimator(pixels_per_meter=10.0, fps=30.0)
        est.update_track(1, (0.0, 0.0), timestamp=1e16)
        with self.assertRaises(ValueError):
            est.update_track(1, (10.0, 0.0))
        # Explicit strictly increasing timestamp still works on uncorrupted state
        res = est.update_track(1, (10.0, 0.0), timestamp=1e16 + 2.0)
        self.assertAlmostEqual(res["pixels_per_sec"], 5.0, places=2)
        self.assertEqual(est._segment_speed_kmh((0.0, 0.0), 1.0, (10.0, 0.0), 1.0), math.inf)

    def test_non_finite_velocity_rejected_atomically_without_poisoning_analytics(self):
        est = VehicleSpeedEstimator(pixels_per_meter=10.0, fps=10.0, smoothing_window=3)
        est.update_track(1, (0.0, 0.0), timestamp=0.0)
        with self.assertRaises(ValueError):
            est.update_track(1, (10.0, 0.0), timestamp=1e-320)

        self.assertEqual(list(est._track_timestamps[1]), [0.0])
        self.assertNotIn(1, est._last_speeds)
        self.assertEqual(est.all_recorded_speeds, [])
        self.assertEqual(est.get_traffic_flow_analytics()["total_speed_samples"], 0)

        # Track still accepts a valid observation afterward
        res = est.update_track(1, (10.0, 0.0), timestamp=0.1)
        self.assertAlmostEqual(res["kmh"], 36.0, places=2)
        self.assertTrue(math.isfinite(est.get_traffic_flow_analytics()["mean_speed_kmh"]))

        # Overflowing acceleration falls back safely to 0.0 with finite telemetry
        est_acc = VehicleSpeedEstimator(pixels_per_meter=1.0, fps=10.0, smoothing_window=2)
        est_acc.update_track(2, (0.0, 0.0), timestamp=0.0)
        est_acc.update_track(2, (1e305, 0.0), timestamp=1.0)
        res_acc = est_acc.update_track(2, (1e305, 0.0), timestamp=1.0 + 1e-10)
        self.assertEqual(res_acc["acceleration_mps2"], 0.0)
        self.assertTrue(math.isfinite(res_acc["kmh"]))

    def test_check_zone_violation_validates_centroid_atomically(self):
        # Empty zones and unknown track still reject malformed non-numeric centroids
        with self.assertRaises(ValueError):
            self.estimator.check_zone_violation(1, ("bad", 50.0))

        # High-limit zone before active zone must not be popped when centroid is invalid
        self.estimator.define_speed_zone(
            "z_high", [(0, 0), (500, 0), (500, 500), (0, 500)], speed_limit_kmh=50.0
        )
        self.estimator.define_speed_zone(
            "z_low", [(0, 0), (500, 0), (500, 500), (0, 500)], speed_limit_kmh=20.0
        )
        self.estimator.update_track(1, (10.0, 10.0), timestamp=0.0)
        self.estimator.update_track(1, (20.0, 10.0), timestamp=0.1)  # 36 km/h
        self.assertIsNotNone(self.estimator.check_zone_violation(1, (50.0, 50.0)))
        self.assertIn((1, "z_low"), self.estimator._active_zone_violations)

        with self.assertRaises(ValueError):
            self.estimator.check_zone_violation(1, ("bad", 50.0))
        self.assertIn((1, "z_low"), self.estimator._active_zone_violations)

        # Bool and non-finite centroids still clear active violations and return None
        self.assertIsNone(self.estimator.check_zone_violation(1, (True, 50.0)))
        self.assertNotIn((1, "z_low"), self.estimator._active_zone_violations)

    def test_pending_outlier_cannot_bypass_max_track_gap_on_resume_or_chain(self):
        est = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=5,
            max_speed_kmh=180.0,
            max_track_gap_sec=0.5,
        )
        est.define_speed_zone(
            "z", [(0, 0), (1000, 0), (1000, 1000), (0, 1000)], speed_limit_kmh=20.0
        )
        est.update_track(1, (100.0, 200.0), timestamp=0.0)
        est.update_track(1, (110.0, 200.0), timestamp=0.1)  # 36 km/h
        self.assertIsNotNone(est.check_zone_violation(1, (110.0, 200.0)))

        # Hold an outlier at t=0.5 (gap from valid t=0.1 is 0.4s <= 0.5s)
        held = est.update_track(1, (800.0, 200.0), timestamp=0.5)
        self.assertAlmostEqual(held["kmh"], 36.0, places=2)

        # Returning near old track at t=0.9 (0.8s after valid t=0.1 > 0.5s) resets
        resumed = est.update_track(1, (120.0, 200.0), timestamp=0.9)
        self.assertEqual(resumed["kmh"], 0.0)
        self.assertEqual(resumed["direction"], "STATIONARY")
        self.assertEqual(list(est._track_timestamps[1]), [0.9])
        self.assertNotIn(1, est._pending_outliers)
        self.assertNotIn((1, "z"), est._active_zone_violations)

        # Chained unconfirmed outliers cannot pin stale history forever
        est2 = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=5,
            max_speed_kmh=180.0,
            max_track_gap_sec=0.5,
        )
        est2.update_track(1, (100.0, 200.0), timestamp=0.0)
        est2.update_track(1, (110.0, 200.0), timestamp=0.1)
        est2.update_track(1, (800.0, 200.0), timestamp=0.5)  # pending at 0.5
        reset = est2.update_track(1, (1800.0, 200.0), timestamp=0.9)  # unconfirmed, 0.8s > 0.5s
        self.assertEqual(reset["kmh"], 0.0)
        self.assertEqual(list(est2._track_timestamps[1]), [0.9])
        self.assertNotIn(1, est2._pending_outliers)

        # Pending confirmation still wins over stale history when valid gap expired
        est3 = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=5,
            max_speed_kmh=180.0,
            max_track_gap_sec=0.5,
        )
        est3.update_track(1, (100.0, 200.0), timestamp=0.0)
        est3.update_track(1, (110.0, 200.0), timestamp=0.1)
        est3.update_track(1, (200.0, 200.0), timestamp=0.2)  # 324 km/h -> pending
        reanchored = est3.update_track(1, (205.0, 200.0), timestamp=0.7)  # 0.5s after 0.2, 0.6s after 0.1
        self.assertAlmostEqual(reanchored["kmh"], 3.6, places=2)
        self.assertEqual(list(est3._track_timestamps[1]), [0.2, 0.7])

    def test_overlapping_zone_updates_active_outer_zone_peak_speed(self):
        est = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=2,
        )
        est.define_speed_zone(
            "corridor",
            [(0, 0), (500, 0), (500, 500), (0, 500)],
            speed_limit_kmh=80.0,
        )
        est.define_speed_zone(
            "school_zone",
            [(100, 100), (300, 100), (300, 300), (100, 300)],
            speed_limit_kmh=40.0,
        )

        # Enter outer corridor at 90 km/h (MINOR: +10 km/h)
        est.update_track(1, (50.0, 200.0), timestamp=0.0)
        est.update_track(1, (75.0, 200.0), timestamp=0.1)
        v_corridor = est.check_zone_violation(1, (75.0, 200.0))
        self.assertIsNotNone(v_corridor)
        self.assertEqual(v_corridor["zone_id"], "corridor")
        self.assertEqual(v_corridor["severity"], "MINOR")

        # Accelerate to 120 km/h while entering nested school zone (still in corridor)
        est.update_track(1, (108.3333, 200.0), timestamp=0.2)
        v_school = est.check_zone_violation(1, (200.0, 200.0))
        self.assertIsNotNone(v_school)
        self.assertEqual(v_school["zone_id"], "school_zone")
        self.assertEqual(v_school["severity"], "CRITICAL")
        self.assertEqual(len(est.violations), 2)

        # Slow back to 90 km/h and exit school zone back into corridor:
        # outer corridor incident retains the 120 km/h peak (CRITICAL: +40 km/h)
        est.update_track(1, (133.3333, 200.0), timestamp=0.3)
        v_back = est.check_zone_violation(1, (350.0, 200.0))
        self.assertIsNotNone(v_back)
        self.assertEqual(v_back["zone_id"], "corridor")
        self.assertAlmostEqual(v_back["speed_kmh"], 120.0, places=1)
        self.assertAlmostEqual(v_back["excess_kmh"], 40.0, places=1)
        self.assertEqual(v_back["severity"], "CRITICAL")
        self.assertEqual(len(est.violations), 2)

    def test_numeric_overflow_guards_for_projection_elapsed_segment_and_analytics(self):
        # Homography denominator overflow falls back to input point, not (0.0, 0.0)
        h_z_overflow = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1e308, 0.0, 1.0]]
        est_h = VehicleSpeedEstimator(homography_matrix=h_z_overflow)
        self.assertEqual(est_h._project_point((10.0, 20.0)), (10.0, 20.0))

        # Infinite elapsed_time is rejected atomically without recording 0.0 km/h
        est_dt = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=2,
        )
        est_dt.update_track(1, (0.0, 0.0), timestamp=-1e308)
        with self.assertRaises(ValueError):
            est_dt.update_track(1, (10.0, 0.0), timestamp=1e308)
        self.assertEqual(list(est_dt._track_timestamps[1]), [-1e308])
        self.assertNotIn(1, est_dt._last_speeds)
        self.assertEqual(est_dt.all_recorded_speeds, [])

        # Large-coordinate collinear boundary check does not overflow cross product
        self.assertTrue(
            est_dt._point_on_segment(
                (0.0, 0.0),
                (-1e200, -1e200),
                (1e200, 1e200),
            )
        )
        self.assertFalse(
            est_dt._point_on_segment(
                (0.0, 1e190),
                (-1e200, -1e200),
                (1e200, 1e200),
            )
        )

        # Analytics mean and median remain finite when summing large finite speeds
        est_big = VehicleSpeedEstimator(
            pixels_per_meter=1.0,
            fps=10.0,
            smoothing_window=2,
        )
        est_big.update_track(1, (0.0, 0.0), timestamp=0.0)
        est_big.update_track(1, (4e306, 0.0), timestamp=0.1)
        est_big.update_track(2, (0.0, 0.0), timestamp=0.0)
        est_big.update_track(2, (4e306, 0.0), timestamp=0.1)
        stats = est_big.get_traffic_flow_analytics()
        self.assertTrue(math.isfinite(stats["mean_speed_kmh"]))
        self.assertTrue(math.isfinite(stats["median_speed_kmh"]))
        self.assertAlmostEqual(stats["mean_speed_kmh"], 1.44e308, delta=1e305)
        self.assertAlmostEqual(stats["median_speed_kmh"], 1.44e308, delta=1e305)

    def test_polygon_raycast_and_segment_overflow_safety(self):
        # Negative-slope diagonal x + y = 0: (-1e190, 0) is strictly inside
        poly_neg = [(-1e200, -1e200), (1e200, -1e200), (-1e200, 1e200)]
        self.assertTrue(self.estimator._point_in_polygon((-1e190, 0.0), poly_neg))
        self.assertFalse(self.estimator._point_in_polygon((1e190, 0.0), poly_neg))

        # Positive-slope diagonal x = y: (1e190, 0) is strictly outside
        poly_pos = [(-1e200, -1e200), (1e200, 1e200), (-1e200, 1e200)]
        self.assertFalse(self.estimator._point_in_polygon((1e190, 0.0), poly_pos))
        self.assertTrue(self.estimator._point_in_polygon((-1e190, 0.0), poly_pos))

        # Extreme coordinates spanning [-1.5e308, 1.5e308] (dx, dy, hypot overflow)
        poly_extreme = [
            (-1.5e308, -1.5e308),
            (1.5e308, -1.5e308),
            (-1.5e308, 1.5e308),
        ]
        self.assertTrue(self.estimator._point_in_polygon((-0.5e308, 0.0), poly_extreme))
        self.assertFalse(self.estimator._point_in_polygon((0.5e308, 0.0), poly_extreme))
        self.assertTrue(
            self.estimator._point_on_segment(
                (0.0, 0.0), (-1.5e308, -1.5e308), (1.5e308, 1.5e308)
            )
        )
        self.assertTrue(
            self.estimator._point_on_segment(
                (1.5e308, 1.5e308), (-1.5e308, -1.5e308), (1.5e308, 1.5e308)
            )
        )
        self.assertFalse(
            self.estimator._point_on_segment(
                (0.0, 1e295), (-1.5e308, -1.5e308), (1.5e308, 1.5e308)
            )
        )

        # Tiny segment near tol boundary preserves exact Euclidean length check
        self.assertTrue(
            self.estimator._point_on_segment(
                (8e-10, 8e-10), (0.0, 0.0), (8e-10, 8e-10)
            )
        )
        self.assertFalse(
            self.estimator._point_on_segment(
                (0.0, 2e-9), (0.0, 0.0), (8e-10, 8e-10)
            )
        )

        # Non-sequence point raises ValueError consistently with other APIs
        for bad_pt in (123, None, "ab"):
            with self.assertRaises(ValueError):
                self.estimator._point_in_polygon(bad_pt, poly_neg)

    def test_infinite_segment_dt_rejected_without_poisoning_pending_outlier(self):
        est = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=2,
            max_speed_kmh=180.0,
        )
        # Direct helper never returns 0.0 or nan for overflowing dt
        self.assertEqual(
            est._segment_speed_kmh((0.0, 0.0), -1e308, (1e308, 0.0), 1e308),
            math.inf,
        )
        self.assertEqual(
            est._segment_speed_kmh((-1e308, 0.0), -1e308, (1e308, 0.0), 1e308),
            math.inf,
        )

        # update_track rejects infinite dt atomically instead of holding as outlier
        est.update_track(1, (-1e308, 0.0), timestamp=-1e308)
        with self.assertRaises(ValueError):
            est.update_track(1, (1e308, 0.0), timestamp=1e308)
        self.assertEqual(list(est._track_timestamps[1]), [-1e308])
        self.assertNotIn(1, est._pending_outliers)
        self.assertEqual(est.all_recorded_speeds, [])

        # With max_track_gap_sec enabled, infinite dt still resets cleanly
        est_gap = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=2,
            max_speed_kmh=180.0,
            max_track_gap_sec=1.0,
        )
        est_gap.update_track(1, (-1e308, 0.0), timestamp=-1e308)
        reset = est_gap.update_track(1, (1e308, 0.0), timestamp=1e308)
        self.assertEqual(reset["kmh"], 0.0)
        self.assertEqual(reset["direction"], "STATIONARY")
        self.assertEqual(list(est_gap._track_timestamps[1]), [1e308])

    def test_speed_threshold_tolerance_scales_across_small_and_large_limits(self):
        # Small limit (1e-10 km/h): 3.6x limit must not be masked by a fixed 1e-9 eps
        est_small = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=2,
            max_speed_kmh=1e-10,
        )
        est_small.update_track(1, (0.0, 0.0), timestamp=0.0)
        est_small.update_track(1, (1e-10, 0.0), timestamp=0.1)  # 3.6e-10 km/h
        self.assertEqual(est_small.all_recorded_speeds, [])
        self.assertIn(1, est_small._pending_outliers)

        # Without outlier ceiling, small-limit speeding is detected everywhere
        est_small_open = VehicleSpeedEstimator(
            pixels_per_meter=10.0,
            fps=10.0,
            smoothing_window=2,
        )
        est_small_open.define_speed_zone(
            "z_small",
            [(0, 0), (100, 0), (100, 100), (0, 100)],
            speed_limit_kmh=1e-10,
        )
        est_small_open.update_track(1, (0.0, 0.0), timestamp=0.0)
        est_small_open.update_track(1, (1e-10, 0.0), timestamp=0.1)
        self.assertTrue(est_small_open.is_speeding(1, speed_limit_kmh=1e-10))
        self.assertIsNotNone(est_small_open.check_zone_violation(1, (10.0, 10.0)))
        small_stats = est_small_open.get_traffic_flow_analytics(
            reference_speed_limit_kmh=1e-10
        )
        self.assertEqual(small_stats["compliance_rate_pct"], 0.0)

        # Exact small-limit motion with 1-ULP drift remains compliant
        dx_small_exact = (1e-10 * 9.0 * 0.1) / 3.6
        est_small_exact = VehicleSpeedEstimator(
            pixels_per_meter=9.0,
            fps=10.0,
            smoothing_window=2,
            max_speed_kmh=1e-10,
        )
        est_small_exact.update_track(1, (0.0, 0.0), timestamp=0.0)
        est_small_exact.update_track(1, (dx_small_exact, 0.0), timestamp=0.1)
        self.assertEqual(len(est_small_exact.all_recorded_speeds), 1)
        self.assertFalse(est_small_exact.is_speeding(1, speed_limit_kmh=1e-10))

        # Large exact limit (1e9 km/h): 250_000_000 px / 0.1s at 9 ppm evaluates to
        # 1e9 + 1.19e-7 km/h in float64 (> 1e9 + 1e-9), yet must remain compliant.
        est_big = VehicleSpeedEstimator(
            pixels_per_meter=9.0,
            fps=10.0,
            smoothing_window=2,
            max_speed_kmh=1e9,
        )
        est_big.define_speed_zone(
            "z_big",
            [(0, 0), (1e10, 0), (1e10, 1e10), (0, 1e10)],
            speed_limit_kmh=1e9,
        )
        est_big.update_track(1, (0.0, 0.0), timestamp=0.0)
        est_big.update_track(1, (250_000_000.0, 0.0), timestamp=0.1)
        self.assertEqual(len(est_big.all_recorded_speeds), 1)
        self.assertFalse(est_big.is_speeding(1, speed_limit_kmh=1e9))
        self.assertIsNone(est_big.check_zone_violation(1, (10.0, 10.0)))
        big_stats = est_big.get_traffic_flow_analytics(
            reference_speed_limit_kmh=1e9
        )
        self.assertEqual(big_stats["compliance_rate_pct"], 100.0)

        # Genuinely exceeding 1e9 by 0.5 km/h is still flagged (not swallowed)
        dx_big_over = ((1e9 + 0.5) * 9.0 * 0.1) / 3.6
        est_big_over = VehicleSpeedEstimator(
            pixels_per_meter=9.0,
            fps=10.0,
            smoothing_window=2,
        )
        est_big_over.update_track(1, (0.0, 0.0), timestamp=0.0)
        est_big_over.update_track(1, (dx_big_over, 0.0), timestamp=0.1)
        self.assertTrue(est_big_over.is_speeding(1, speed_limit_kmh=1e9))

        # Pending-outlier 2-frame reanchor also uses scaled tolerance at 1e9 km/h
        est_reanchor = VehicleSpeedEstimator(
            pixels_per_meter=9.0,
            fps=10.0,
            smoothing_window=2,
            max_speed_kmh=1e9,
        )
        est_reanchor.update_track(1, (0.0, 0.0), timestamp=0.0)
        est_reanchor.update_track(1, (1e9, 0.0), timestamp=0.1)  # held outlier
        self.assertIn(1, est_reanchor._pending_outliers)
        reanchored = est_reanchor.update_track(
            1, (1e9 + 250_000_000.0, 0.0), timestamp=0.2
        )
        self.assertEqual(reanchored["kmh"], 1e9)
        self.assertNotIn(1, est_reanchor._pending_outliers)

        # Helper boundary safety for inf, nan, and float max
        fmax = sys.float_info.max
        self.assertTrue(VehicleSpeedEstimator._within_speed_limit(fmax, fmax))
        self.assertFalse(VehicleSpeedEstimator._exceeds_speed_limit(fmax, fmax))
        self.assertFalse(VehicleSpeedEstimator._within_speed_limit(math.inf, 100.0))
        self.assertTrue(VehicleSpeedEstimator._exceeds_speed_limit(math.inf, 100.0))
        self.assertFalse(VehicleSpeedEstimator._within_speed_limit(math.nan, 100.0))
        self.assertFalse(VehicleSpeedEstimator._exceeds_speed_limit(math.nan, 100.0))


if __name__ == "__main__":
    unittest.main()
