# -*- coding: utf-8 -*-
"""camera_travel.py: a dolly is found as travel (not as a zoom), a camera that stays put stays put"""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import camera_travel  # noqa: E402
from common import Camera  # noqa: E402

W, H, F = 640, 360, 500.0
NEAR, FAR = 3.0, 9.0


def texture(seed, size=2048):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 3)
    return cv2.normalize(t, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


TEX = {NEAR: texture(1), FAR: texture(2)}


def picture(C):
    """two fronto-parallel textured planes (a far wall, a near panel on the left half) seen from C (x right, y down,
    z forward), camera looking along +z without turning"""
    img = np.zeros((H, W), np.uint8); depth = np.zeros((H, W), np.float32)
    for Z in (FAR, NEAR):
        # a world point (X, Y, Z) on the plane is texture pixel (X * 100 + 1024, Y * 100 + 1024)
        d = Z - C[2]
        s = F / d                                          # picture px per world unit
        A = np.array([[100.0 / s, 0, 1024 + 100 * (C[0] - W / 2 / s)],
                      [0, 100.0 / s, 1024 + 100 * (C[1] - H / 2 / s)]])
        warped = cv2.warpAffine(TEX[Z], A, (W, H), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        if Z == FAR:
            img[:] = warped; depth[:] = d
        else:
            xs = (np.arange(W) - W / 2) / s + C[0]         # the panel: world x < -0.3
            m = np.broadcast_to(xs < -0.3, (H, W))
            img[m] = warped[m]; depth[m] = d
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), depth


class TestCameraTravel(unittest.TestCase):
    def run_path(self, path):
        pics = [picture(C) for C in path]
        frames = [p for p, _ in pics]
        cam = Camera(W, H, F / W * 36.0)
        kf = camera_travel.keyframes(len(frames))

        def depths(images, fovs, work, tag):
            d = np.asarray([cv2.resize(pics[k][1], (images.shape[2], images.shape[1]), interpolation=cv2.INTER_NEAREST)
                            for k in kf])
            return d, np.ones(d.shape, bool)
        with tempfile.TemporaryDirectory() as tmp, patch.object(camera_travel, "_depths", side_effect=depths):
            return camera_travel.solve(frames, cam, 0, [np.eye(3)] * len(frames), np.ones(len(frames)), None, tmp)

    def test_a_dolly_back_is_travel(self):
        N = 25
        path = [np.array([0.0, 0.0, -0.04 * i]) for i in range(N)]     # 0.96 back
        r = self.run_path(path)
        self.assertEqual(r["how"], "travel")
        T = np.asarray(r["travel"])
        self.assertAlmostEqual(T[-1, 2], -0.96, delta=0.1)
        self.assertLess(np.abs(T[-1, :2]).max(), 0.06)

    def test_a_sideways_track(self):
        N = 17
        r = self.run_path([np.array([0.03 * i, 0.0, 0.0]) for i in range(N)])
        self.assertIn(r["how"], ("travel", "travel+zoom"))
        self.assertAlmostEqual(np.asarray(r["travel"])[-1, 0], 0.48, delta=0.06)

    def test_a_still_camera_stays_still(self):
        r = self.run_path([np.zeros(3)] * 12)
        self.assertEqual(r["how"], "still")
        self.assertEqual(np.abs(np.asarray(r["travel"])).max(), 0.0)
        self.assertIsNone(r["zoom"])


if __name__ == "__main__":
    unittest.main()
