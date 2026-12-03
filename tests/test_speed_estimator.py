import math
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


if __name__ == "__main__":
    unittest.main()
