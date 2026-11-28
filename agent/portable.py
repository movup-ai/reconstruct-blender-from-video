# -*- coding: utf-8 -*-
"""Make the app folder run from wherever it is (another drive, another PC, no internet).

Run by Start_Blender_Agent.bat with the Python bundled in downloads\\python, before the app starts; standard library
only, because the app's own environments may still point at the old place.

  .venv              -> downloads\\python\\cpython-3.13.*  (home in .venv\\pyvenv.cfg)
  downloads\\da3-venv -> downloads\\python\\cpython-3.12.*  (SAM 3 / SAM 3D Body worker)
  SAM 3's editable install, config.json: paths inside the old folder now point inside this one.

The folder the paths were last fixed for is kept in downloads\\app_root.txt.  Usage: python agent\\portable.py"""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHONS = os.path.join(ROOT, "downloads", "python")
MARK = os.path.join(ROOT, "downloads", "app_root.txt")
ENVS = ((os.path.join(ROOT, ".venv"), "3.13"), (os.path.join(ROOT, "downloads", "da3-venv"), "3.12"))


def bundled_python(minor):
    """the newest downloads\\python\\cpython-<minor>.<patch>-... folder that has python.exe, or None"""
    found = [d for d in glob.glob(os.path.join(PYTHONS, "cpython-%s.*-windows-x86_64-none" % minor))
             if os.path.isfile(os.path.join(d, "python.exe"))]
    patch = lambda d: int(re.search(r"cpython-\d+\.\d+\.(\d+)", d).group(1))
    return max(found, key=patch) if found else None


def read_cfg(env):
    path = os.path.join(env, "pyvenv.cfg")
    if not os.path.isfile(path):
        return path, None
    with open(path, encoding="utf-8") as fh:
        return path, [line.rstrip("\n") for line in fh]


def old_root():
    """the folder the paths point at now: downloads\\app_root.txt, else found from the worker's pyvenv.cfg home
    (...\\downloads\\python\\...), else this folder"""
    try:
        with open(MARK, encoding="utf-8") as fh:
            root = fh.read().strip()
        if root:
            return root
    except OSError:
        pass
    for env, _ in ENVS:
        _, lines = read_cfg(env)
        for line in lines or []:
            key, _, value = line.partition("=")
            m = re.match(r"(.+?)[\\/]downloads[\\/]python[\\/]", value.strip(), re.I)
            if key.strip() == "home" and m:
                return m.group(1)
    return ROOT


def moved(path, old, new):
    """path with the old folder at its start replaced by the new one (any slash style, any letter case)"""
    if not isinstance(path, str):
        return path
    norm = lambda p: p.replace("/", "\\").rstrip("\\").lower()
    p = path.replace("/", "\\")
    if norm(p) == norm(old):
        return new
    if p.lower().startswith(norm(old) + "\\"):
        return new + p[len(norm(old)):]
    return path


def fix_env(env, minor, old, new):
    """point the environment's pyvenv.cfg at the bundled Python; rewrite editable-install paths"""
    path, lines = read_cfg(env)
    if lines is None:
        return []
    done = []
    base = bundled_python(minor)
    if base:
        out = []
        for line in lines:
            key, sep, value = line.partition("=")
            k = key.strip()
            if sep and k == "home":
                line = "home = " + base
            elif sep and k == "executable":
                line = "executable = " + os.path.join(base, "python.exe")
            elif sep and k == "command":
                continue                                    # how it was made, on the first PC: not needed to run
            out.append(line)
        if out != lines:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(out) + "\n")
            done.append(path)
    if os.path.normcase(old) != os.path.normcase(new):
        for finder in glob.glob(os.path.join(env, "Lib", "site-packages", "__editable__*finder.py")):
            with open(finder, encoding="utf-8") as fh:
                text = fh.read()
            fixed = text
            for o, n in ((old, new), (old.replace("\\", "\\\\"), new.replace("\\", "\\\\")),
                         (old.replace("\\", "/"), new.replace("\\", "/"))):
                fixed = re.sub(re.escape(o), lambda _m: n, fixed, flags=re.I)
            if fixed != text:
                with open(finder, "w", encoding="utf-8") as fh:
                    fh.write(fixed)
                done.append(finder)
    return done


def fix_config(old, new):
    path = os.path.join(ROOT, "config.json")
    if os.path.normcase(old) == os.path.normcase(new) or not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        c = json.load(fh)
    fixed = {k: moved(v, old, new) for k, v in c.items()}
    if fixed == c:
        return []
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(fixed, fh, ensure_ascii=False, indent=2)
    return [path]


def main():
    old, new = old_root(), ROOT
    done = []
    for env, minor in ENVS:
        done += fix_env(env, minor, old, new)
    done += fix_config(old, new)
    if os.path.normcase(old) != os.path.normcase(new) or not os.path.isfile(MARK):
        with open(MARK, "w", encoding="utf-8") as fh:
            fh.write(new)
    if done:
        print("Blender Agent folder: %s (was %s); updated %d file(s)" % (new, old, len(done)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
