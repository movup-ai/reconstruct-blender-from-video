# -*- coding: utf-8 -*-
"""a source video replaced under the same name is tracked again (run_pipeline.marks_video_changed)"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import run_pipeline as RP  # noqa: E402
from common import video_sig  # noqa: E402


class TestVideoChanged(unittest.TestCase):
    def test_marks_follow_the_video_file(self):
        with tempfile.TemporaryDirectory() as d:
            video = os.path.join(d, "clip.mp4")
            with open(video, "wb") as fh:
                fh.write(b"first video")
            with open(os.path.join(d, "video.json"), "w") as fh:
                json.dump({"sha256": video_sig(video)}, fh)
            self.assertFalse(RP.marks_video_changed({"frames": 10}, d, video))
            with open(video, "wb") as fh:                     # the same name, another video
                fh.write(b"second video")
            self.assertTrue(RP.marks_video_changed({"frames": 10}, d, video))


if __name__ == "__main__":
    unittest.main()
