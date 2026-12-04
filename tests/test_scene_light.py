# -*- coding: utf-8 -*-
"""scene_light.py: a dark video darkens the environment, a bright one keeps the card"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import scene_light  # noqa: E402


def picture(level, person=None, h=90, w=160):
    img = np.full((h, w, 3), level, np.uint8)
    if person is not None:
        img[20:80, 60:100] = person                          # a bright person in a dark room
    return img


def pose_with_person(frames):
    k = np.zeros((17, 3)); k[:, 2] = 0.9
    k[:, 0] = np.linspace(65, 95, 17); k[:, 1] = np.linspace(25, 75, 17)
    return {"people": [{"frames": {str(f): k.tolist() for f in frames}}]}


class TestSceneLight(unittest.TestCase):
    def test_factor(self):
        self.assertEqual(scene_light.factor_of(0.6), 1.0)             # daylight: the card as it is
        self.assertEqual(scene_light.factor_of(0.38), 1.0)            # nearly bright: unchanged
        self.assertAlmostEqual(scene_light.factor_of(0.2), 0.5)
        self.assertEqual(scene_light.factor_of(0.02), scene_light.DARKEST)   # never black

    def test_people_are_not_the_scene(self):
        frames = [picture(25, person=250) for _ in range(30)]
        r = scene_light.measure(frames, [(0, 29)], pose_with_person(range(30)), 0, 90)
        self.assertLess(r["shots"][0]["key"], 0.12)                   # the dark room, not the bright person
        self.assertEqual(r["shots"][0]["factor"], scene_light.DARKEST)

    def test_each_shot_on_its_own(self):
        frames = [picture(200) for _ in range(20)] + [picture(40) for _ in range(20)]
        r = scene_light.measure(frames, [(0, 19), (20, 39)], {"people": []}, 0, 90)
        self.assertEqual([s["factor"] for s in r["shots"]][0], 1.0)
        self.assertLess(r["shots"][1]["factor"], 0.5)
        self.assertEqual(scene_light.factor_at(r, 25), r["shots"][1]["factor"])
        self.assertEqual(scene_light.factor_at(None, 25), 1.0)

    def test_only_the_frames_looked_at_are_needed(self):
        want = scene_light.picks(0, 99)
        self.assertLessEqual(len(want), scene_light.LOOKS)
        r = scene_light.measure({f: picture(30) for f in want}, [(0, 99)], {"people": []}, 0, 90)
        self.assertLess(r["shots"][0]["factor"], 1.0)

    def test_switched_off(self):
        data = {"scene_light": {"shots": []}}
        self.assertIsNone(scene_light.attach(data, "v.mp4", ".", {"scene_light": False}))
        self.assertNotIn("scene_light", data)


if __name__ == "__main__":
    unittest.main()
