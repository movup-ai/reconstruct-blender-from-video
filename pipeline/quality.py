# -*- coding: utf-8 -*-
"""Quality of a fitted clip in numbers, and the filter for tracks that are not worth fitting.

  python pipeline\\quality.py <clip name>        print the numbers of a fitted clip (Work_auto\\<clip>)

Every fit writes the same numbers to report.json ("quality") and adds the flags to its warnings:
  fit_error_pct   how far the character's joints are from the detected joints, % of the body height
  shake_deg       how much the character's limbs jump on screen from frame to frame (90th percentile, deg), next to
                  video_shake_deg, the same for the joints detected in the video (they shake too: detector noise);
                  body_shake_pct / video_body_shake_pct the same for the body's position, % of its height.  Flagged
                  only when the character shakes clearly more than the video's own joints (LIMITS shake_*)
  follow_speed    how fast the character's limbs turn where the video's limbs clearly turn (1 = as fast; under
                  LIMITS follow_speed the fast motion is damped: the character lags)
  feet_seen       share of the frames in which an ankle was detected
  foot_gap_m      lowest foot above (+) / below (-) the floor, median
  pose_change     how much the pose itself changes (0 = rigid: a statue, a poster, a picture)

Junk tracks (junk_reason): a track that is BOTH short (under junk_seconds, default 1 s) and weak (fewer than
junk_joints sure joints a frame, default 8) is left out before the camera, the ground and the fit use it.
config.json "junk_filter": false switches the filter off; SAM 3 persistent tracks (the current tracker) are kept as they are."""
import os, sys
import numpy as np

SURE = 0.5                                     # a joint the pose model was sure of
LIMITS = {"fit_error_pct": 8.0, "foot_gap_m": 0.10, "feet_seen": 0.5, "pose_change": 0.03,
          "shake_vs_video": 1.2, "shake_min_deg": 3.0, "shake_min_pct": 1.0, "follow_speed": 0.6}


def track_stats(fs, K, fps=30.0):
    """one track: frames fs, K (n, 17, 3) COCO px + score -> its numbers"""
    K = np.asarray(K, float).reshape(len(fs), 17, 3)
    conf = K[:, :, 2]
    out = {"frames": int(len(fs)), "seconds": round(len(fs) / float(fps or 30.0), 2),
           "sure_joints": round(float((conf > SURE).sum(1).mean()), 1) if len(fs) else 0.0,
           "feet_seen": round(float((conf[:, 15:17] > SURE).any(1).mean()), 2) if len(fs) else 0.0,
           "pose_change": None}
    use = (conf > SURE).mean(0) >= 0.8                     # joints seen in most frames
    if len(fs) >= 4 and use.sum() >= 6:
        Y = K[:, use, :2] - K[:, use, :2].mean(1, keepdims=True)          # position and size taken out
        Y = Y / np.maximum(np.sqrt((Y ** 2).sum((1, 2), keepdims=True)), 1e-9)
        out["pose_change"] = round(float(np.sqrt(((Y - Y.mean(0)) ** 2).sum(2)).mean()), 4)
    return out


def junk_reason(st, c=None):
    """why a track is not fitted (None = it is)"""
    c = c or {}
    if st["seconds"] < float(c.get("junk_seconds", 1.0)) and st["sure_joints"] < float(c.get("junk_joints", 8)):
        return "short and unclear (%.1f s, %.0f sure joints a frame)" % (st["seconds"], st["sure_joints"])
    return None


def drop_junk(people, c, fps, log=None):
    """people {id: (frames, K)} without the junk tracks; what was left out is added to c["_junk"]"""
    if c.get("junk_filter", True) is False or c.get('_persistent_tracks'):
        return people
    keep = {}
    for pid, (fs, K) in people.items():
        why = junk_reason(track_stats(fs, K, fps), c) if len(fs) else None
        if why:
            c.setdefault("_junk", []).append({"track": pid, "frames": [int(min(fs)), int(max(fs))], "why": why})
            if log:
                log("    track %s left out: %s" % (pid, why))
            continue
        keep[pid] = (fs, K)
    return keep


LIMBS = {"upper arm L": (5, 7), "forearm L": (7, 9), "upper arm R": (6, 8), "forearm R": (8, 10),
         "thigh L": (11, 13), "shin L": (13, 15), "thigh R": (12, 14), "shin R": (14, 16)}      # COCO joint pairs


def _runs(fs):
    """consecutive frame runs of sorted frames fs"""
    out, cur = [], []
    for f in fs:
        if cur and f != cur[-1] + 1:
            out.append(cur); cur = []
        cur.append(f)
    if cur:
        out.append(cur)
    return out


def motion(det, rig, min_px=15.0):
    """The motion on screen, the character's against the person's in the video.
      det: {frame: (17, 3) detected COCO joints, px + score, same pixels as rig}; rig: {frame: (17, 2) the character's
      joints projected}.  Only the frames both have, and limbs whose two ends were detected surely.
    shake = how much a limb's screen angle jumps from frame to frame (|second difference|, deg), the body's position
    jump in % of its height on screen; the detected joints shake too (detector noise), so the character is judged
    against them: a character that shakes more than the video's own joints is shaky.
    follow = how far the character's limbs turn, over 6 frames, where the video's limbs clearly turn (20 deg or
    more; the net turn, so detector noise mostly cancels), 1 = as far."""
    cs, vs, cb, vb, frames = [], [], [], [], set()
    ch_speed = vid_speed = 0.0; moving = 0
    for a, b in LIMBS.values():
        fs = [f for f in sorted(det) if f in rig and det[f][a, 2] > SURE and det[f][b, 2] > SURE
              and np.linalg.norm(det[f][b, :2] - det[f][a, :2]) >= min_px]
        for run in _runs(fs):
            if len(run) < 3:
                continue
            ang = lambda P: np.degrees(np.unwrap([np.arctan2(*(P[f][b, :2] - P[f][a, :2])[::-1]) for f in run]))
            A_c, A_v = ang(rig), ang(det)
            c2, v2 = np.abs(np.diff(A_c, 2)), np.abs(np.diff(A_v, 2))
            cs += list(c2); vs += list(v2)
            frames |= {run[i + 1] for i in np.where((c2 > 6.0) & (c2 > v2))[0]}
            w = 6                                               # net turn over w frames: detector noise mostly cancels
            if len(run) > w:
                dc, dv = np.abs(A_c[w:] - A_c[:-w]), np.abs(A_v[w:] - A_v[:-w])
                m = dv >= 20.0                                  # the video's limb clearly turning
                ch_speed += float(dc[m].sum()); vid_speed += float(dv[m].sum()); moving += int(m.sum())
    for run in _runs([f for f in sorted(det) if f in rig and (det[f][[11, 12], 2] > SURE).all()]):
        if len(run) < 3:
            continue
        h = np.array([max(40.0, float(np.ptp(det[f][det[f][:, 2] > 0.3, 1]))) for f in run])
        P_c = np.array([rig[f][[11, 12]].mean(0) for f in run]); P_v = np.array([det[f][[11, 12], :2].mean(0) for f in run])
        cb += list(np.linalg.norm(np.diff(P_c, 2, axis=0), axis=1) / h[1:-1] * 100)
        vb += list(np.linalg.norm(np.diff(P_v, 2, axis=0), axis=1) / h[1:-1] * 100)
    p90 = lambda x: round(float(np.percentile(x, 90)), 2) if len(x) >= 8 else None
    return {"shake_deg": p90(cs), "video_shake_deg": p90(vs), "body_shake_pct": p90(cb), "video_body_shake_pct": p90(vb),
            "follow_speed": round(ch_speed / vid_speed, 2) if moving >= 10 and vid_speed > 0 else None,
            "shake_frames": sorted(int(f) for f in frames)}


def screen_motion(ch, track, cam, y0, frames):
    """motion() of one fitted character against its track"""
    from compare import rig_uv
    from body_constraints import image_keys
    det, rig = {}, {}
    for f in range(frames):
        k = track["frames"].get(str(f))
        if k is None or f >= len(ch["visible"]) or not ch["visible"][f]:
            continue
        k = image_keys(k, cam.W, cam.H, y0).copy(); k[:, 1] -= y0
        det[f] = k; rig[f] = np.asarray(rig_uv(ch, cam, f), float)
    return motion(det, rig)


def shaky(row):
    """why the motion is flagged, or None"""
    for c, v, least, what in (("shake_deg", "video_shake_deg", "shake_min_deg", "limbs %.1f deg vs %.1f"),
                              ("body_shake_pct", "video_body_shake_pct", "shake_min_pct", "body %.1f%% vs %.1f%% of its height")):
        if row.get(c) is not None and row.get(v) is not None and row[c] > LIMITS[least] \
                and row[c] > LIMITS["shake_vs_video"] * row[v]:
            return "shakes more than the person in the video (" + what % (row[c], row[v]) + " a frame)"
    return None


def foot_gap(ch):
    """median height of the lowest foot over the floor (m), visible frames"""
    from rig import Rig, JOINTS
    rig = Rig(ch["height"], ch.get("style", "sample")); gaps = []
    for f, r in enumerate(ch["root"]):
        if ch.get("visible") and not ch["visible"][f]:
            continue
        W = rig.fk(r[:3], r[3], {j: ch["rot"][j][f] for j in JOINTS}, ch["pelvis_z"][f])
        gaps.append(min(W["ankle_L"][1][2], W["ankle_R"][1][2]) - rig.sole - r[2])
    return float(np.median(gaps)) if gaps else None


def floor_shift(chars, people, min_shift=0.05, max_shift=1.5):
    """Half-body shots: nobody's feet are in the picture, so nothing in the picture says where the floor is, and the
    people come out standing above or sinking into a guessed floor.  Returns how far to RAISE the camera over the
    floor (m) so that they stand on it: minus the median foot gap of the fitted people.  None when any fitted person
    shows their feet (those feet are the floor) or the gap is small.
      chars: fit_all's characters of one shot; people: {track id: (frames, K)} of the same shot"""
    gaps = []
    for ch in chars.values():
        fs, K = people.get(ch.get("track_id"), ([], []))
        if len(fs) and track_stats(fs, K)["feet_seen"] >= LIMITS["feet_seen"]:
            return None
        g = foot_gap(ch)
        if g is not None:
            gaps.append(g)
    if not gaps:
        return None
    g = float(np.median(gaps))
    return None if abs(g) < min_shift else float(np.clip(-g, -max_shift, max_shift))


def fit_error(ch, track, cam, y0, frames):
    """mean distance character joint - detected joint, % of the body height on screen (sure joints only)"""
    from compare import rig_uv
    vals = []
    for f in range(frames):
        k = track["frames"].get(str(f))
        if k is None or not ch["visible"][f]:
            continue
        from body_constraints import image_keys
        k = image_keys(k,cam.W,cam.H,y0); ok = np.where(k[:, 2] > SURE)[0]
        if len(ok) < 3:
            continue
        h = max(40.0, float(np.ptp(k[k[:, 2] > 0.3, 1])))
        uv = rig_uv(ch, cam, f)
        vals.append(float(np.mean([np.linalg.norm(uv[j] - (k[j, :2] - [0, y0])) for j in ok])) / h * 100)
    return float(np.mean(vals)) if vals else None


def measure(data, pose, y0):
    """scene_data + pose.json -> {"people": [...], "flags": [...], "ok": bool}; never raises for one bad character"""
    tracks = {p["id"]: p for p in pose["people"]}
    fps = float(pose.get("fps") or data.get("fps") or 30.0)
    cam = None
    try:
        from camera_model import Cam
        cam = Cam(data)
    except Exception:
        pass
    people, flags = [], []
    for kind, ch in data["chars"].items():
        row = {"char": kind, "track": ch.get("track_id"), "colour": ch.get("colour")}
        vis = int(np.sum(ch.get("visible") or [1] * len(ch["root"])))
        row["frames"] = vis
        t = tracks.get(ch.get("track_id"))
        try:
            g = foot_gap(ch)
            row["foot_gap_m"] = None if g is None else round(g, 3)
            if t is not None:
                fs = sorted(int(f) for f in t["frames"])
                st = track_stats(fs, [t["frames"][str(f)] for f in fs], fps)
                row.update(feet_seen=st["feet_seen"], pose_change=st["pose_change"], sure_joints=st["sure_joints"])
                if cam is not None:
                    e = fit_error(ch, t, cam, y0, int(data["frames"]))
                    row["fit_error_pct"] = None if e is None else round(e, 1)
                    row.update(screen_motion(ch, t, cam, y0, int(data["frames"])))
        except Exception as e:                               # the numbers must never stop a clip
            row["error"] = str(e)[:200]
        why = []
        if (row.get("fit_error_pct") or 0) > LIMITS["fit_error_pct"]:
            why.append("joints %.0f%% of the body off the detected ones" % row["fit_error_pct"])
        s = shaky(row)
        if s:
            why.append(s)
        if row.get("follow_speed") is not None and row["follow_speed"] < LIMITS["follow_speed"]:
            why.append("lags fast motion (limbs turn %.0f%% as fast as in the video)" % (100 * row["follow_speed"]))
        if row.get("feet_seen") is not None and row["feet_seen"] < LIMITS["feet_seen"]:
            why.append("feet not seen in most frames: size and distance are a guess")
        elif row.get("foot_gap_m") is not None and abs(row["foot_gap_m"]) > LIMITS["foot_gap_m"]:
            why.append("feet %.2f m %s the floor" % (abs(row["foot_gap_m"]), "above" if row["foot_gap_m"] > 0 else "below"))
        if row.get("pose_change") is not None and row["pose_change"] < LIMITS["pose_change"] and vis >= fps:
            why.append("pose never changes: a statue or a picture?")
        row["flags"] = why
        flags += ["%s: %s" % (kind, w) for w in why]
        people.append(row)
    return {"people": people, "flags": flags, "ok": not flags, "limits": LIMITS}


def alignment_audit(data, pose, y0=0):
    """Gross source/rig misalignment in numbers (report.json "human_alignment"; a warning, never a stop),
    independent of foot or motion guesses."""
    from camera_model import Cam
    from rig import Rig, JOINTS
    cam=Cam(data); tracks={p['id']:p for p in (pose or {}).get('people',[])}
    rows=[]
    for name,ch in data.get('chars',{}).items():
        track=tracks.get(ch.get('track_id'))
        if track is None: continue
        rig=Rig(ch['height'],ch.get('style','sample')); errors=[]; bad=0; missing=0
        first,last=ch.get('source_range',[0,data['frames']-1])
        bad_frames=[]; region_errors={'head':[],'torso':[],'arms':[],'legs':[]}
        for f,keys in track.get('frames',{}).items():
            f=int(f)
            if f>=data['frames'] or f<first or f>last: continue
            from body_constraints import image_keys
            k=image_keys(keys,cam.W,cam.H,y0); sure=k[:,2]>.5
            if sure.sum()<4: continue
            if f>=len(ch['root']) or not ch.get('visible',[True]*data['frames'])[f]:
                missing+=1; bad+=1; errors.append(float('inf')); bad_frames.append(f); continue
            r=ch['root'][f]
            points=rig.coco_points(rig.fk(r[:3],r[3],{j:ch['rot'][j][f] for j in JOINTS},ch['pelvis_z'][f]))
            uv,z=cam.project(points,f)
            error=float(np.median(np.linalg.norm(uv[sure]-(k[sure,:2]-[0,y0]),axis=1)))
            span=max(40.,float(np.ptp(k[k[:,2]>.3,1])))
            failed_frame=not np.isfinite(error) or (z[sure]<=.05).any() or error>max(32.,.15*span)
            bad+=int(failed_frame)
            if failed_frame: bad_frames.append(f)
            distances=np.linalg.norm(uv-(k[:,:2]-[0,y0]),axis=1)
            for region,indices in {'head':range(5),'torso':(5,6,11,12),'arms':(7,8,9,10),'legs':(13,14,15,16)}.items():
                region_errors[region].extend(float(distances[j]) for j in indices if sure[j])
            errors.append(error)
        if len(errors)<4: continue
        failed=bad/len(errors)>.3
        finite=[e for e in errors if np.isfinite(e)]
        rows.append({'char':name,'track':ch['track_id'],'checked_frames':len(errors),
                     'bad_frames':bad,'missing_frames':missing,'median_error_px':float(np.median(finite)) if finite else None,
                     'bad_source_frames':bad_frames,
                     'region_median_px':{k:float(np.median(v)) if v else None for k,v in region_errors.items()},
                     'passed':not failed})
    present={str(ch.get('track_id')) for ch in data.get('chars',{}).values()}
    required=data.get('required_track_ids',[])
    if not data.get('chars') and not required:
        required=[t['id'] for t in tracks.values() if len(t.get('frames',{}))>=4]
    for track_id in required:
        if str(track_id) not in present:
            rows.append({'char':'track %s'%track_id,'track':track_id,'checked_frames':0,
                         'passed':False,'reason':'required actor was not reconstructed'})
    return {'passed':all(r['passed'] for r in rows),'people':rows,'checked':bool(rows),
            'scope':'Automated visible-joint projection checks; source frames are zero-based. Visual review is still required.'}


def cached_alignment(data, pose, y0, work):
    import validation as V
    key=V.digest({'geometry':V.geometry(data,people_only=True),'pose':pose,'y0':y0,
                  'assets':V.rig_assets(data),'implementation':V.implementation(('quality.py','rig.py','body_constraints.py'))})
    return V.cached_report(os.path.join(work,'human_alignment.json'),key,lambda:alignment_audit(data,pose,y0))


def show(q, log=print):
    for r in q["people"]:
        log("    %-10s track %-3s %4d frames  fit %s%%  shake %s/%s deg (video)  follows %s  feet seen %s  foot gap %s m  "
            "pose change %s" % (r["char"], r.get("track"), r["frames"], r.get("fit_error_pct"), r.get("shake_deg"),
                                r.get("video_shake_deg"), r.get("follow_speed"), r.get("feet_seen"), r.get("foot_gap_m"),
                                r.get("pose_change")))
        for w in r["flags"]:
            log("       ! " + w)


def main():
    if len(sys.argv) != 2:
        print(__doc__); return 2
    from common import cfg, jload
    from run_pipeline import marks_dir
    c = cfg(); work = os.path.join(c["work_root"], sys.argv[1])
    data = jload(os.path.join(work, "scene_data.json")); ci = jload(os.path.join(work, "clip_info.json"))
    q = measure(data, jload(os.path.join(marks_dir(ci["video"], c), "pose.json")), ci["y0"])
    show(q)
    print("quality: %s" % ("ok" if q["ok"] else "%d flag(s)" % len(q["flags"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
