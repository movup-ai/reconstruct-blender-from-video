# -*- coding: utf-8 -*-
"""How bright each shot of the video is, outside the people, and how much the white model's environment darkens.

The environment (floor, sky, placed objects) follows the video: a night street or a dark room gives a dark floor,
dark objects and a dark sky; a daylight shot keeps the colour card as it is.  The characters keep their exact card
colours and lamp objects stay white (#F5F5F5), so only the set darkens.

  key     the median brightness (sRGB luma, 0..1) of the picture outside the people, over a few frames of the shot
  factor  key / BRIGHT, between DARKEST and 1; the environment's card colours (sRGB) are multiplied by it.
          Shots at BRIGHT or above keep factor 1 (no change); FULL_ABOVE keeps nearly-bright shots unchanged.

data["scene_light"] = {"shots": [{"frames": [a, b], "key": .., "factor": ..}, ...]}; blender_build.py keys the
environment materials and the world colour per shot.  config.json "scene_light": false switches it off."""
import numpy as np
import cv2

BRIGHT = 0.40                 # an evenly lit room or daylight: median sRGB ~102 outside the people
DARKEST = 0.25                # the darkest the environment gets (it must still be readable)
FULL_ABOVE = 0.9              # factors this close to 1 are 1 (a small difference is not worth a change)
LOOKS = 12                    # frames looked at per shot
SIDE = 160                    # the picture is measured at this width


def people_free(shape, keypoints, scale):
    """True outside a generous box round every person (17 COCO joints in picture pixels, scaled by `scale`)"""
    h, w = shape
    free = np.ones((h, w), bool)
    for k in keypoints:
        k = np.asarray(k, float)
        if k.shape != (17, 3):
            continue
        k = k[k[:, 2] > 0.15]
        if len(k) < 2:
            continue
        xy = k[:, :2] * scale
        lo, hi = xy.min(0), xy.max(0)
        m = np.maximum([6.0, 8.0], (hi - lo) * [0.4, 0.25])
        x0, y0 = np.maximum(0, np.floor(lo - m)).astype(int)
        x1, y1 = np.minimum([w, h], np.ceil(hi + m)).astype(int)
        free[y0:y1, x0:x1] = False
    return free


def luma(frame_bgr):
    """sRGB luma 0..1 (Rec. 709 weights on the gamma-encoded values: what the eye calls bright)"""
    return frame_bgr.astype(np.float32) @ np.array([0.0722, 0.7152, 0.2126], np.float32) / 255.0


def factor_of(key):
    f = float(np.clip(key / BRIGHT, DARKEST, 1.0))
    return 1.0 if f >= FULL_ABOVE else round(f, 3)


def picks(a, b):
    """the frames looked at in the shot a..b"""
    return [int(f) for f in np.unique(np.linspace(a, b, min(LOOKS, b - a + 1)).round().astype(int))]


def measure(frames, shots, pose, y0, height):
    """frames: the clip's pictures (BGR, full height; a list, or {frame: picture} with at least picks()); shots:
    [(first, last)] -> {"shots": [...]}"""
    out = []
    tracks = pose.get("people", [])
    for a, b in shots:
        keys = []
        for f in picks(a, b):
            try:
                pic = frames[f]
            except (IndexError, KeyError):
                continue
            if pic is None:
                continue
            pic = pic[y0:y0 + height]
            sw = SIDE; sh = max(1, int(round(pic.shape[0] * SIDE / pic.shape[1])))
            small = cv2.resize(pic, (sw, sh), interpolation=cv2.INTER_AREA)
            kp = [t.get("frames", {}).get(str(int(f))) for t in tracks]
            kp = [np.asarray(k, float) - [0, y0, 0] for k in kp if k is not None and np.shape(k) == (17, 3)]
            free = people_free((sh, sw), kp, sw / pic.shape[1])
            if free.mean() < 0.15:                          # people fill the picture: the whole picture
                free[:] = True
            keys.append(float(np.median(luma(small)[free])))
        key = float(np.median(keys)) if keys else BRIGHT
        out.append({"frames": [int(a), int(b)], "key": round(key, 4), "factor": factor_of(key)})
    return {"shots": out, "bright": BRIGHT, "darkest": DARKEST,
            "source": "median sRGB luma of the video outside the people, per shot"}


def factor_at(light, frame):
    """the environment factor at a clip frame (1 without a measure)"""
    for s in (light or {}).get("shots", []):
        if s["frames"][0] <= frame <= s["frames"][1]:
            return float(s["factor"])
    return 1.0


def attach(data, video, work, config, pose=None, info=None, frames=None, log=None):
    """measure the clip (cached in work/scene_light.json) and put it in data["scene_light"]"""
    if config.get("scene_light", True) is False:
        data.pop("scene_light", None)
        return None
    import os
    from pathlib import Path
    from common import jload, read_frames_at
    import validation as V
    if info is None:
        info = jload(os.path.join(work, "clip_info.json"))
    if pose is None:
        from run_pipeline import marks_dir
        pp = os.path.join(marks_dir(video, config), "pose.json")
        pose = jload(pp) if os.path.isfile(pp) else {"people": []}   # no marks: the whole picture is measured
    shots = [tuple(s["frames"]) for s in data.get("shots", [])] or [(0, data["frames"] - 1)]
    key = V.digest({"video": V.file_digest(video), "tracks": [p.get("frames", {}) for p in pose.get("people", [])],
                    "crop": [info["y0"], info["Hpic"]], "shots": shots,
                    "implementation": V.implementation(("scene_light.py",))})

    def compute():
        pics = frames if frames is not None else read_frames_at(video, [f for a, b in shots for f in picks(a, b)])
        return measure(pics, shots, pose, info["y0"], info["Hpic"])
    try:
        light = V.cached_report(Path(work) / "scene_light.json", key, compute)
    except Exception as e:                                  # the light never stops a clip: the card colours as they are
        data.pop("scene_light", None)
        if log:
            log("  scene light not measured (%s): environment in the card colours" % str(e)[:120])
        return None
    light = {k: v for k, v in light.items() if k != "cache_hit"}
    data["scene_light"] = light
    if log:
        log("  scene light: " + ", ".join("shot %d key %.2f -> environment x%.2f" % (i + 1, s["key"], s["factor"])
                                          for i, s in enumerate(light["shots"])))
    return light
