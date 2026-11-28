"""agent/portable.py: a copied app folder points its environments and settings at its new place."""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent"))
import portable  # noqa: E402


class PortableTests(unittest.TestCase):
    def test_paths_inside_the_old_folder_move(self):
        old, new = r"D:\Shared\app", r"E:\Blender Agent"
        self.assertEqual(portable.moved(r"D:\Shared\app\models\sam3\sam3.pt", old, new), r"E:\Blender Agent\models\sam3\sam3.pt")
        self.assertEqual(portable.moved("d:/shared/APP/SOURCE", old, new), r"E:\Blender Agent\SOURCE", "any slash style or case")
        self.assertEqual(portable.moved(r"D:\Shared\app", old, new), new)
        self.assertEqual(portable.moved(r"D:\Shared\app2\x", old, new), r"D:\Shared\app2\x", "a sibling folder is not inside")
        self.assertEqual(portable.moved(r"F:\videos", old, new), r"F:\videos")
        self.assertEqual(portable.moved(34.9, old, new), 34.9)

    def test_old_folder_comes_from_the_worker_environment(self):
        with tempfile.TemporaryDirectory() as root:
            env = os.path.join(root, "downloads", "da3-venv"); os.makedirs(env)
            with open(os.path.join(env, "pyvenv.cfg"), "w") as fh:
                fh.write("home = D:\\old place\\downloads\\python\\cpython-3.12.16-windows-x86_64-none\nversion_info = 3.12.16\n")
            with patch.object(portable, "MARK", os.path.join(root, "none.txt")), \
                 patch.object(portable, "ENVS", ((os.path.join(root, ".venv"), "3.13"), (env, "3.12"))):
                self.assertEqual(portable.old_root(), r"D:\old place")

    def test_config_follows_the_folder(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "config.json"), "w") as fh:
                json.dump({"source_root": r"D:\old\SOURCE", "submit_root": r"F:\out", "parallel": 1}, fh)
            with patch.object(portable, "ROOT", root):
                self.assertEqual(len(portable.fix_config(r"D:\old", root)), 1)
                self.assertEqual(portable.fix_config(root, root), [], "same place: nothing to do")
            with open(os.path.join(root, "config.json")) as fh:
                c = json.load(fh)
            self.assertEqual(c, {"source_root": os.path.join(root, "SOURCE"), "submit_root": r"F:\out", "parallel": 1})


if __name__ == "__main__":
    unittest.main()
