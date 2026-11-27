# -*- coding: utf-8 -*-
"""quality.py: the junk-track filter and the per-track numbers"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import quality  # noqa: E402


def track(n, sure, move=0.0, seed=0):
    """n frames; `sure` joints with a high score; move = how much the pose itself changes"""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 200, (17, 2))
    K = np.zeros((n, 17, 3))
    for f in range(n):
        K[f, :, :2] = base + 30 * f + move * 40 * np.sin(f / 3.0 + np.arange(17))[:, None]   # walks across + moves
        K[f, :sure, 2] = 0.9
        K[f, sure:, 2] = 0.1
    return list(range(n)), K


class TestJunk(unittest.TestCase):
    def test_short_and_unclear_is_junk(self):
        fs, K = track(16, 5)
        self.assertIsNotNone(quality.junk_reason(quality.track_stats(fs, K, 30.0)))

    def test_long_unclear_person_is_kept(self):                 # a far, half-hidden person seen the whole shot
        fs, K = track(129, 5)
        self.assertIsNone(quality.junk_reason(quality.track_stats(fs, K, 25.0)))

    def test_short_clear_person_is_kept(self):                  # someone walking in at the end of the shot
        fs, K = track(16, 15)
        self.assertIsNone(quality.junk_reason(quality.track_stats(fs, K, 30.0)))

    def test_persistent_track_is_kept_and_junk_is_reported(self):
        fs, K = track(16, 5)
        self.assertIn(7, quality.drop_junk({7: (fs, K)}, {"_persistent_tracks": True}, 30.0))   # SAM 3 tracks
        c = {}
        self.assertEqual(quality.drop_junk({7: (fs, K)}, c, 30.0), {})
        self.assertEqual(c["_junk"][0]["track"], 7)

    def test_filter_can_be_switched_off(self):
        fs, K = track(16, 5)
        self.assertIn(7, quality.drop_junk({7: (fs, K)}, {"junk_filter": False}, 30.0))


class TestStats(unittest.TestCase):
    def test_rigid_pose_scores_lower_than_moving(self):
        still = quality.track_stats(*track(60, 17, move=0.0), fps=30.0)["pose_change"]
        moving = quality.track_stats(*track(60, 17, move=1.0), fps=30.0)["pose_change"]
        self.assertLess(still, quality.LIMITS["pose_change"])
        self.assertGreater(moving, quality.LIMITS["pose_change"])

    def test_feet_seen(self):
        self.assertEqual(quality.track_stats(*track(30, 17), fps=30.0)["feet_seen"], 1.0)
        self.assertEqual(quality.track_stats(*track(30, 11), fps=30.0)["feet_seen"], 0.0)

class TestMotion(unittest.TestCase):
    """the character's motion on screen judged against the detected joints"""

    @staticmethod
    def person(n, arm, noise=0.0, seed=0):
        """n frames of a standing person whose right forearm points at angle arm(f) (deg), joints jittered by noise px"""
        rng = np.random.default_rng(seed); out = {}
        for f in range(n):
            P = np.zeros((17, 3)); P[:, 2] = 0.9
            P[:, :2] = [[500, 100]] * 17
            P[5, :2], P[6, :2] = [470, 150], [530, 150]; P[7, :2], P[9, :2] = [460, 220], [455, 290]
            P[11, :2], P[12, :2] = [480, 280], [520, 280]; P[13, :2], P[14, :2] = [478, 380], [522, 380]
            P[15, :2], P[16, :2] = [476, 480], [524, 480]
            a = np.radians(arm(f)); P[8, :2] = [540, 220]; P[10, :2] = P[8, :2] + 70 * np.array([np.cos(a), np.sin(a)])
            P[:, :2] += rng.normal(0, noise, (17, 2)) if noise else 0
            out[f] = P
        return out

    def test_a_character_smoother_than_the_video_passes(self):
        wave = lambda f: 90 + 40 * np.sin(f / 4.0)
        det = self.person(60, wave, noise=2.0)
        rig = {f: P[:, :2] for f, P in self.person(60, wave).items()}
        row = quality.motion(det, rig)
        self.assertLess(row["shake_deg"], row["video_shake_deg"])
        self.assertIsNone(quality.shaky(row))
        self.assertGreater(row["follow_speed"], 0.9)                     # follows the wave at full speed

    def test_a_flailing_arm_is_flagged(self):
        det = self.person(60, lambda f: 90.0, noise=1.0)                  # the person holds still
        rig = {f: P[:, :2] for f, P in self.person(60, lambda f: 90 + (35 if f % 2 else -35)).items()}
        row = quality.motion(det, rig)
        self.assertIn("shakes more", quality.shaky(row))
        self.assertTrue(row["shake_frames"])

    def test_damped_fast_motion_is_reported(self):
        fast = lambda f: 90 + 60 * np.sin(f / 3.0)
        det = self.person(60, fast)
        rig = {f: P[:, :2] for f, P in self.person(60, lambda f: 90 + 0.4 * (fast(f) - 90)).items()}
        self.assertLess(quality.motion(det, rig)["follow_speed"], quality.LIMITS["follow_speed"])

    def test_unsure_limbs_give_no_numbers(self):
        det = self.person(30, lambda f: 90.0)
        for P in det.values():
            P[:, 2] = 0.1
        row = quality.motion(det, {f: P[:, :2] for f, P in det.items()})
        self.assertIsNone(row["shake_deg"]); self.assertIsNone(row["follow_speed"]); self.assertIsNone(quality.shaky(row))


class TestFloorShift(unittest.TestCase):
    def setUp(self):
        self._gap = quality.foot_gap

    def tearDown(self):
        quality.foot_gap = self._gap

    def test_half_body_people_get_the_floor_under_them(self):
        quality.foot_gap = lambda ch: -0.28                     # feet 28 cm under the guessed floor
        fs, K = track(60, 11)                                   # ankles never seen
        self.assertAlmostEqual(quality.floor_shift({"P1": {"track_id": 2}}, {2: (fs, K)}), 0.28)

    def test_seen_feet_keep_the_floor(self):
        quality.foot_gap = lambda ch: -0.28
        half, full = track(60, 11), track(60, 17)
        self.assertIsNone(quality.floor_shift({"P1": {"track_id": 2}, "P2": {"track_id": 3}}, {2: half, 3: full}))

    def test_small_gap_is_left_alone(self):
        quality.foot_gap = lambda ch: 0.02
        self.assertIsNone(quality.floor_shift({"P1": {"track_id": 2}}, {2: track(60, 11)}))


class TestLens(unittest.TestCase):
    def test_fov_to_lens(self):
        import lens_auto
        self.assertAlmostEqual(lens_auto.lens_from_fov(90.0), 18.0, places=3)        # 36 mm sensor, 90 deg -> 18 mm
        self.assertAlmostEqual(lens_auto.lens_from_fov(54.6), 34.9, places=0)        # the old fixed lens

    def test_three_frames_a_shot(self):
        import lens_auto
        self.assertEqual(lens_auto.sample_frames([(0, 100), (100, 140)]), [[25, 50, 75], [110, 120, 130]])

    def test_clip_lens_is_the_median_and_differing_shots_are_reported(self):
        import lens_auto
        lens, info = lens_auto.summarise([[50.0, 55.0, 60.0]])
        self.assertEqual(lens, 55.0); self.assertNotIn("warning", info)
        lens, info = lens_auto.summarise([[20.0, 21.0, 22.0], [50.0, 50.0, 50.0], [80.0, 85.0, 90.0]])
        self.assertEqual(lens, 50.0); self.assertIn("warning", info)
        self.assertIsNone(lens_auto.summarise([[]])[0])


if __name__ == "__main__":
    unittest.main()
