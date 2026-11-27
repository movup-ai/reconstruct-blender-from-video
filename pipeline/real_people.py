# -*- coding: utf-8 -*-
"""Which SAM 3 person tracks are not real people, from Mask2Former's name for every pixel (ade_find.py).

SAM 3 tracks anything person-shaped.  On the frames Mask2Former looked at, each track's mask is compared with the
names under it and in a ring round it:
  not a person     Mask2Former calls almost none of the mask "person" (a shadow, a bit of wall, a vase, a blob
                   seen through a window): under NOT_PERSON of the mask on most frames
  statue / screen  most of the mask is a sculpture, painting, poster, screen, television or mirror
  in a picture     the ring round the person is mostly a painting, poster, screen, television or mirror: someone
                   inside a picture, on a screen or in a mirror
A track needs MIN_FRAMES looked-at frames with a mask before it can be judged; with fewer it is kept.  The tracks
left out are listed in report.json "left_out" with the reason.  config.json "real_people_filter": false keeps every
track."""
import numpy as np
import cv2

FAKE = ("sculpture", "painting", "poster", "screen", "crt screen", "television receiver", "monitor", "mirror")
NOT_PERSON = 0.2              # share of the mask Mask2Former calls "person"
FAKE_INSIDE = 0.4             # share of the mask that is a statue / picture / screen / mirror
FAKE_RING = 0.6               # share of the ring round the mask that is a picture / screen / mirror
MIN_FRAMES = 3
MIN_PX = 200                  # mask pixels at the label map's size; smaller masks say nothing


def measure(mask, labels, names):
    """one frame: (share 'person' under the mask, share FAKE under it, share FAKE in the ring round it), or None"""
    n = int(mask.sum())
    if n < MIN_PX:
        return None
    fake = np.isin(labels, [i for i, nm in enumerate(names) if nm in FAKE])
    person = labels == (names.index("person") if "person" in names else -1)
    ys = np.flatnonzero(mask.any(1)); r = max(3, int(0.08 * (ys[-1] - ys[0] + 1)))
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool) & ~mask
    return (float(person[mask].mean()), float(fake[mask].mean()), float(fake[ring].mean()) if ring.any() else 0.0)


def judge(rows):
    """the per-frame measures of one track -> why it is not a real person, or None"""
    rows = [r for r in rows if r is not None]
    if len(rows) < MIN_FRAMES:
        return None
    p, fi, fr = (np.array(x) for x in zip(*rows))
    if np.median(fi) >= FAKE_INSIDE:
        return "a statue, picture, screen or mirror image (Mask2Former: %.0f%% of it)" % (100 * np.median(fi))
    if np.mean(fr >= FAKE_RING) > 0.5:
        return "inside a picture, screen or mirror (%.0f%% of the frames)" % (100 * np.mean(fr >= FAKE_RING))
    if np.mean(p < NOT_PERSON) > 0.5:
        return "not a person to Mask2Former (%.0f%% of it is 'person')" % (100 * np.median(p))
    return None


def not_real(ids, masks, label_at, frames):
    """{track id: why} for the tracks ids that are not real people.
      masks: sam3_tracking.read_masks bundle; label_at(f, w, h) -> name map or None; frames: the clip frames to look at
      (the shot's), with names from label_at.names"""
    from sam3_tracking import mask_at
    h, w = (int(v) for v in masks["shape"])
    rows = {pid: [] for pid in ids}
    for f in frames:
        idx = [i for i in np.flatnonzero(masks["frames"] == f) if int(masks["ids"][i]) in rows]
        if not idx:
            continue
        lab = label_at(int(f), w, h)
        if lab is None:
            continue
        for i in idx:
            rows[int(masks["ids"][i])].append(measure(mask_at(masks, int(i), w, h), lab, label_at.names))
    out = {}
    for pid, r in rows.items():
        why = judge(r)
        if why:
            out[pid] = why
    return out


ANIMAL = ("animal", "horse")
ON_ANIMAL = 0.15              # share of the ring round the person that is an animal (a horse under its rider)


def on_animal(ids, masks, label_at, frames):
    """the track ids whose ring is mostly-enough an animal on most looked-at frames: riders"""
    from sam3_tracking import mask_at
    h, w = (int(v) for v in masks["shape"])
    share = {pid: [] for pid in ids}
    for f in frames:
        idx = [i for i in np.flatnonzero(masks["frames"] == f) if int(masks["ids"][i]) in share]
        lab = label_at(int(f), w, h) if idx else None
        if lab is None:
            continue
        animal = np.isin(lab, [i for i, nm in enumerate(label_at.names) if nm in ANIMAL])
        for i in idx:
            m = mask_at(masks, int(i), w, h)
            if m.sum() < MIN_PX:
                continue
            ys = np.flatnonzero(m.any(1)); r = max(3, int(0.08 * (ys[-1] - ys[0] + 1)))
            ring = cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool) & ~m
            share[int(masks["ids"][i])].append(float(animal[ring].mean()) if ring.any() else 0.0)
    return {pid for pid, v in share.items() if len(v) >= MIN_FRAMES and np.mean(np.array(v) >= ON_ANIMAL) > 0.5}


def drop(people, marks, bundle, s0, s1, c, log=None, sam3_ids=None):
    """people {track id: (shot frames, K)} of the shot s0..s1 without the tracks that are not real people; what was
    left out is added to c["_junk"] (report.json "left_out").
      sam3_ids: {track id: its id in sam3_masks.npz} (pose.json numbers people by size, "sam3_id" is the mask's)"""
    import os
    c["_on_animal"] = set()                                   # this shot's riders (none until measured)
    if c.get("real_people_filter", True) is False or not people:
        return people
    mp = os.path.join(marks, "sam3_masks.npz")
    if not os.path.isfile(mp):
        return people
    import ade_find
    from sam3_tracking import read_masks
    label_at = lambda f, w, h: ade_find.labels_at(bundle, f, w, h)
    label_at.names = [str(x) for x in bundle["names"]]
    frames = [int(f) for f in bundle["label_frames"] if s0 <= f < s1]
    mid = {pid: (sam3_ids or {}).get(pid, pid) for pid in people}
    masks = read_masks(mp)
    bad_m = not_real(sorted(set(mid.values())), masks, label_at, frames)
    bad = {pid: bad_m[m] for pid, m in mid.items() if m in bad_m}
    riders = on_animal(sorted(set(mid.values())), masks, label_at, frames)
    c["_on_animal"] = {pid for pid, m in mid.items() if m in riders and pid not in bad}   # fit_people: feet hang
    if log and c["_on_animal"]:
        log("    on an animal (riding): track %s" % ", ".join(str(p) for p in sorted(c["_on_animal"])))
    keep = {}
    for pid, (fs, K) in people.items():
        if pid in bad:
            c.setdefault("_junk", []).append({"track": pid, "frames": [int(min(fs)) + s0, int(max(fs)) + s0], "why": bad[pid]})
            if log:
                log("    track %s left out: %s" % (pid, bad[pid]))
            continue
        keep[pid] = (fs, K)
    return keep
