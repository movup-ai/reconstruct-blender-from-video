# -*- coding: utf-8 -*-
"""real_people.py (statues, pictures, mirrors, blobs left out) and fit_people's automatic sitting"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import real_people  # noqa: E402
import fit_people  # noqa: E402

NAMES = ["wall", "floor", "person", "painting", "mirror", "sculpture", "vase"]


def scene(under, around, h=120, w=160):
    """a label map: a 40 x 80 px figure named `under`, inside a 70 x 110 px frame named `around`, on a wall"""
    lab = np.zeros((h, w), np.int16)
    lab[5:115, 45:115] = NAMES.index(around)
    mask = np.zeros((h, w), bool); mask[20:100, 60:100] = True
    lab[mask] = NAMES.index(under)
    return mask, lab


class TestRealPeople(unittest.TestCase):
    def judge(self, under, around, n=5):
        mask, lab = scene(under, around)
        return real_people.judge([real_people.measure(mask, lab, NAMES)] * n)

    def test_a_person_in_the_room_is_kept(self):
        self.assertIsNone(self.judge("person", "wall"))

    def test_a_blob_mask2former_does_not_call_a_person_is_left_out(self):
        self.assertIn("not a person", self.judge("vase", "wall"))
        self.assertIn("not a person", self.judge("wall", "wall"))

    def test_statues_and_mirror_images(self):
        self.assertIn("statue", self.judge("sculpture", "wall"))
        self.assertIn("inside a picture", self.judge("person", "painting"))
        self.assertIn("inside a picture", self.judge("person", "mirror"))

    def test_too_few_looks_keep_the_track(self):
        self.assertIsNone(self.judge("vase", "wall", n=2))
        mask, lab = scene("vase", "wall"); tiny = np.zeros_like(mask); tiny[50:55, 70:75] = True
        self.assertIsNone(real_people.measure(tiny, lab, NAMES))        # 25 px say nothing

    def test_drop_reports_the_track(self):
        import tempfile
        mask, lab = scene("sculpture", "wall")
        packed = np.packbits(mask.ravel())
        with tempfile.TemporaryDirectory() as d:
            np.savez(os.path.join(d, "sam3_masks.npz"), shape=np.array(mask.shape), frames=np.array([10, 11, 12, 10, 11, 12]),
                     ids=np.array([1, 1, 1, 2, 2, 2]), packed=np.stack([packed] * 6))
            person, _ = scene("person", "wall")
            bundle = {"label_frames": np.array([10, 11, 12]), "labels": np.stack([lab] * 3), "names": np.array(NAMES)}
            c = {}
            out = real_people.drop({1: ([0, 1, 2], None), 2: ([0, 1, 2], None)}, d, bundle, 10, 13, c)
            self.assertEqual(out, {})                                   # both tracks are the statue's mask here
            self.assertEqual([j["track"] for j in c["_junk"]], [1, 2])
            self.assertEqual(c["_junk"][0]["frames"], [10, 12])         # clip frames
            real = np.zeros_like(mask); real[20:100, 2:40] = True       # a real person beside the statue
            lab2 = lab.copy(); lab2[real] = NAMES.index("person")
            bundle["labels"] = np.stack([lab2] * 3)
            np.savez(os.path.join(d, "sam3_masks.npz"), shape=np.array(mask.shape), frames=np.array([10, 11, 12, 10, 11, 12]),
                     ids=np.array([1, 1, 1, 2, 2, 2]), packed=np.stack([packed] * 3 + [np.packbits(real.ravel())] * 3))
            c = {}                                                      # pose.json numbers by size: P1 is SAM 3's 2
            out = real_people.drop({1: ([0, 1, 2], None), 2: ([0, 1, 2], None)}, d, bundle, 10, 13, c, None, {1: 2, 2: 1})
            self.assertEqual(list(out), [1]); self.assertEqual(c["_junk"][0]["track"], 2)
            c2 = {"real_people_filter": False}
            self.assertEqual(len(real_people.drop({1: ([0], None)}, d, bundle, 10, 13, c2)), 1)


def body(thigh_deg, knee_deg):
    """COCO 17 joints of a person (y up) with both thighs thigh_deg off the torso line and knees bent knee_deg"""
    X = np.zeros((17, 3))
    X[5], X[6] = [-0.2, 1.4, 0], [0.2, 1.4, 0]; X[11], X[12] = [-0.1, 0.9, 0], [0.1, 0.9, 0]
    t, k = np.radians(thigh_deg), np.radians(thigh_deg - knee_deg)
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        X[knee] = X[hip] + 0.45 * np.array([0, -np.cos(t), np.sin(t)])
        X[ankle] = X[knee] + 0.42 * np.array([0, -np.cos(k), np.sin(k)])
    return X


class TestFeetToFloor(unittest.TestCase):
    def keys(self, pz, hip, knee, n=3):
        from rig import JOINTS
        rot = {j: [[0.0, 0.0, 0.0]] * n for j in JOINTS}
        for sd in "LR":
            rot["hip_" + sd] = [[hip, 0.0, 0.0]] * n; rot["knee_" + sd] = [[knee, 0.0, 0.0]] * n
        return {"root": [[0, 0, 0.0, 0]] * n, "pelvis_z": [pz] * n, "rot": {j: [list(v) for v in r] for j, r in rot.items()}}

    def ankle_z(self, k, f=1):
        from rig import Rig, JOINTS
        rig = Rig(1.75); r = k["root"][f]
        return rig.fk(r[:3], r[3], {j: k["rot"][j][f] for j in JOINTS}, k["pelvis_z"][f])["ankle_L"][1][2] - rig.sole

    def test_a_high_seat_bends_the_knees_down(self):
        k = self.keys(0.74, 98.0, -105.0)                       # the couch: feet 0.4 m up
        self.assertGreater(self.ankle_z(k), 0.3)
        self.assertEqual(fit_people.feet_to_floor(k, 1.75, [1]), 2)
        self.assertLess(abs(self.ankle_z(k)), 0.03)
        self.assertEqual(k["rot"]["hip_L"][0], [98.0, 0.0, 0.0])   # other frames untouched

    def test_too_high_for_the_knee_alone_lowers_the_thigh(self):
        k = self.keys(0.82, 95.0, -90.0)                       # straight legs reach 0.88 m
        fit_people.feet_to_floor(k, 1.75, [1])
        self.assertLess(abs(self.ankle_z(k)), 0.03)
        self.assertLess(k["rot"]["hip_L"][1][0], 95.0)
        k = self.keys(1.4, 95.0, -90.0)                        # out of reach (a bar stool, a saddle): left as fitted
        self.assertEqual(fit_people.feet_to_floor(k, 1.75, [1]), 0)

    def test_feet_on_the_floor_stay(self):
        k = self.keys(0.5, 85.0, -85.0)
        before = [list(v) for v in k["rot"]["knee_L"]]
        self.assertEqual(fit_people.feet_to_floor(k, 1.75, [0, 1, 2]), 0)
        self.assertEqual(k["rot"]["knee_L"], before)


class TestSitting(unittest.TestCase):
    def test_standing_is_not_seated(self):
        frames = list(range(0, 60, 2))
        self.assertEqual(fit_people.seated_ranges(frames, [body(8, 15)] * len(frames), 30.0), [])

    def test_sitting_down_gives_a_range(self):
        frames = list(range(0, 90, 2))
        J = [body(8, 15) if f < 40 else body(85, 85) for f in frames]
        r = fit_people.seated_ranges(frames, J, 30.0)
        self.assertEqual(len(r), 1)
        a, b, th, kn = r[0]
        self.assertTrue(38 <= a <= 46 and b == 88, r)
        self.assertAlmostEqual(th, 85, delta=1); self.assertAlmostEqual(kn, 85, delta=1)

    def test_one_odd_look_neither_starts_nor_breaks_a_range(self):
        frames = list(range(0, 60, 2))
        J = [body(85, 85)] * len(frames); J[10] = body(8, 15)
        self.assertEqual(len(fit_people.seated_ranges(frames, J, 30.0)), 1)
        J = [body(8, 15)] * len(frames); J[10] = body(85, 85)
        self.assertEqual(fit_people.seated_ranges(frames, J, 30.0), [])

    def test_a_kick_or_a_forward_lean_is_not_a_seat(self):
        frames = list(range(0, 60, 2)); down = [[0, -1, 0]] * len(frames)
        kick = body(8, 15); kick[13] = kick[11] + [0, 0, 0.45]; kick[15] = kick[13] + [0, -0.3, 0.3]   # one thigh level
        self.assertEqual(fit_people.seated_ranges(frames, [kick] * len(frames), 30.0, down=down), [])
        lean = body(8, 45); lean[5] += [0, -0.3, 0.35]; lean[6] += [0, -0.3, 0.35]                     # torso 45 deg forward
        self.assertTrue(fit_people.seated_ranges(frames, [lean] * len(frames), 30.0))                 # torso line: wrong
        self.assertEqual(fit_people.seated_ranges(frames, [lean] * len(frames), 30.0, down=down), [])  # the floor's down
        self.assertTrue(fit_people.seated_ranges(frames, [body(85, 85)] * len(frames), 30.0, down=down))

    def test_seat_hint(self):
        K = np.zeros((60, 17, 3)); K[:, :, 2] = 0.9                   # the whole body in the picture
        h = fit_people.seat_hint({"foot_contact": True}, [[20, 59, 80.0, 90.0]], [[f, 0.5] for f in range(60)],
                                 list(range(60)), K, list(range(60)))
        self.assertEqual(h["legs"], [[20, 59, "seated"]])            # before: the picture decides
        self.assertEqual(h["leg_pose"], [[20, 59, {"hip": 80.0, "knee": -90.0}]])
        self.assertEqual(h["seat_height"], [[20, 59, 0.5]])
        K[:, 13:17, 2] = 0.0                                         # legs out of the picture: hidden outside the seat
        h = fit_people.seat_hint({}, [[20, 39, 80.0, 90.0]], None, list(range(60)), K, list(range(60)))
        self.assertEqual(h["legs"], [[0, 19, "hidden"], [20, 39, "seated"], [40, 59, "hidden"]])
        self.assertEqual(h["seat_height"], [[20, 39, 0.55]])         # no SAM 3D Body hips: a chair

if __name__ == "__main__":
    unittest.main()
