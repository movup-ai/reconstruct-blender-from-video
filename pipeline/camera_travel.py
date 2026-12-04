# -*- coding: utf-8 -*-
"""Where the camera TRAVELS during a shot (dolly, tracking, crane, handheld walk), from MoGe metric depth.

camera_estimate.py tracks the camera's turn and zoom; it cannot say where the camera goes.  Here the background is
lifted to 3D with MoGe depth on keyframes (every STEP frames), followed by dense flow to the next frames, and each
frame's camera position (and, if the picture asks for it, its zoom) is the one that puts those 3D points where the
video shows them (the turn stays the tracked one).  The next keyframe's depth is matched to the points already known,
so the path is one scale.

A dolly back and a zoom out look alike on a flat back wall; then the dolly is kept (film zooms rarely during a shot).
A zoom is kept only when it explains the picture clearly better than travel alone.  When the travel does not explain
the picture better than a camera that stays put (tripod pan, lock-off), there is no travel: a still camera never
wobbles.

solve() -> {"travel": N x 3 (cam0 axes, MoGe units), "zoom": N or None, "how": "travel" | "travel+zoom" | "still", ...}
The caller multiplies the travel by the metric scale (metres per MoGe unit) and puts it in camj["travel_cam0"]."""
import hashlib
import math
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

VERSION = 1
STEP = 8                      # frames between depth keyframes
WIDTH = 384                   # MoGe picture width (the metric step's own width: the same depth on shared frames)
FLOW_W = 640                  # flow picture width
GRID = 6                      # px between sampled points (flow picture)
MAX_DEPTH = 60.0              # far points (MoGe units) say almost nothing about travel
FB_PX = 1.0                   # forward-backward flow disagreement allowed (flow px)
ZOOM_GAIN = 0.75              # a zoom must lower the error to this share of travel-only to be kept
STILL_GAIN_PX = 0.3           # travel must lower the median error this much (px at the picture's size) ...
STILL_PATH = 0.015            # ... and move this share of the scene's median depth, else the camera stays put
SMOOTH = 1.2                  # frames (Gaussian sigma) for the path


def _depths(images, fovs, work, tag):
    """MoGe depth of the keyframes (the metric step's worker, cached by the pictures)"""
    digest = hashlib.sha256(images.tobytes() + np.asarray(fovs, np.float64).tobytes() + str(VERSION).encode()).hexdigest()
    path = os.path.join(work, "camera_travel_depth%s.npz" % tag)
    if os.path.isfile(path):
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["key"]) == digest:
                return cached["depth"].copy(), cached["valid"].copy()
    with tempfile.TemporaryDirectory(dir=work, prefix="travel_") as tmp:
        inp, out = os.path.join(tmp, "input.npz"), os.path.join(tmp, "result.npz")
        np.savez_compressed(inp, images=images, fov=np.asarray(fovs, np.float64))
        proc = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "metric_observe.py"),
                               "--input", inp, "--output", out], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=900)
        if proc.returncode:
            raise RuntimeError("MoGe depth failed: " + (proc.stderr or proc.stdout)[-600:])
        with np.load(out, allow_pickle=False) as r:
            depth, valid = r["depth"].copy(), r["valid"].copy()
    np.savez_compressed(path, key=digest, depth=depth, valid=valid)
    return depth, valid


def keyframes(n, step=STEP):
    ks = list(range(0, n, step))
    if ks[-1] != n - 1:
        ks.append(n - 1)
    return ks


def _project(X, R, C, f, W, H):
    P = (X - C) @ R.T
    z = P[:, 2]
    return np.c_[P[:, 0] / np.maximum(z, 1e-6) * f + W / 2, P[:, 1] / np.maximum(z, 1e-6) * f + H / 2], z


def _fit_frame(X, uv, R, f0, W, H, C0, z0, free_zoom):
    """camera centre (and zoom) of one frame from 3D points X (cam0 axes) seen at uv; R fixed.
    returns C, zoom, per-point error px"""
    def res(q):
        z = math.exp(q[3]) if free_zoom else z0
        p, d = _project(X, R, q[:3], f0 * z, W, H)
        r = (p - uv).ravel()
        r[np.repeat(d <= 0.05, 2)] = 50.0
        return r
    q0 = np.r_[C0, math.log(z0)]
    sol = least_squares(res, q0, loss="soft_l1", f_scale=1.0, max_nfev=60,
                        x_scale=np.r_[np.full(3, 0.05), 0.01])
    q = sol.x
    z = math.exp(q[3]) if free_zoom else z0
    p, _ = _project(X, R, q[:3], f0 * z, W, H)
    return q[:3], z, np.linalg.norm(p - uv, axis=1)


def _chain(G, kf, D, V, free, R, zoom0, f0, W, H, masks):
    """one pass along the shot: C[i] (cam0 axes, keyframe-0 depth units), zoom[i], error[i] (median px, flow size)"""
    N = len(G)
    C = np.zeros((N, 3)); Z = np.full(N, zoom0[0], float); E = np.zeros(N); E_still = np.zeros(N)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    hf, wf = G[0].shape
    s = 1.0                                             # depth scale of the current keyframe (to keyframe 0's)
    for j, k in enumerate(kf[:-1]):
        k1 = kf[j + 1]
        # points of keyframe k: grid, background, valid depth
        ys, xs = np.mgrid[GRID // 2:hf:GRID, GRID // 2:wf:GRID]
        xs, ys = xs.ravel().astype(np.float32), ys.ravel().astype(np.float32)
        d_h, d_w = D[j].shape
        dx = np.clip((xs * d_w / wf).astype(int), 0, d_w - 1); dy = np.clip((ys * d_h / hf).astype(int), 0, d_h - 1)
        Dj = np.nan_to_num(D[j], nan=0.0, posinf=0.0, neginf=0.0)
        dep = Dj[dy, dx] * s
        edge = np.maximum(np.abs(np.gradient(Dj, axis=0)), np.abs(np.gradient(Dj, axis=1)))[dy, dx]
        ok = V[j][dy, dx] & ~masks[k][ys.astype(int), xs.astype(int)] & np.isfinite(dep) & (dep > 0.1) & \
            (dep < MAX_DEPTH * s) & (edge < 0.05 * Dj[dy, dx])
        xs, ys, dep = xs[ok], ys[ok], dep[ok]
        if len(xs) < 30:
            C[k + 1:k1 + 1] = C[k]; Z[k + 1:k1 + 1] = Z[k]
            continue
        fk = f0 * Z[k] * wf / W
        Pk = np.c_[(xs - wf / 2) / fk * dep, (ys - hf / 2) / fk * dep, dep]
        X = Pk @ np.asarray(R[k]) + C[k]                  # cam0 axes
        fs = f0 * zoom0[k] * wf / W                       # the tracked camera (no travel, its own zoom)
        Xs = np.c_[(xs - wf / 2) / fs * dep, (ys - hf / 2) / fs * dep, dep] @ np.asarray(R[k])
        pts0 = np.c_[xs, ys]
        for i in range(k + 1, k1 + 1):
            fw = dis.calc(G[k], G[i], None); bw = dis.calc(G[i], G[k], None)
            ix = np.clip(pts0[:, 0].astype(int), 0, wf - 1); iy = np.clip(pts0[:, 1].astype(int), 0, hf - 1)
            p1 = pts0 + fw[iy, ix]
            jx = np.clip(p1[:, 0].round().astype(int), 0, wf - 1); jy = np.clip(p1[:, 1].round().astype(int), 0, hf - 1)
            back = p1 + bw[jy, jx]
            good = (np.linalg.norm(back - pts0, axis=1) < FB_PX) & (p1[:, 0] >= 0) & (p1[:, 0] < wf) & \
                (p1[:, 1] >= 0) & (p1[:, 1] < hf) & ~masks[i][jy, jx]
            if good.sum() < 20:
                C[i] = C[i - 1]; Z[i] = Z[i - 1]; continue
            Xi, uv = X[good], p1[good]
            Ri = np.asarray(R[i])
            zi0 = Z[i - 1] if free else Z[k]
            Ci, zi, err = _fit_frame(Xi, uv, Ri, f0 * wf / W, wf, hf, C[i - 1], zi0, free)
            inl = err < max(2.0, 3 * np.median(err))
            if inl.sum() >= 20:
                Ci, zi, err = _fit_frame(Xi[inl], uv[inl], Ri, f0 * wf / W, wf, hf, Ci, zi, free)
            C[i], Z[i], E[i] = Ci, zi, float(np.median(err))
            p_still, _ = _project(Xs[good], Ri, np.zeros(3), f0 * wf / W * zoom0[i], wf, hf)   # the tracked camera
            E_still[i] = float(np.median(np.linalg.norm(p_still - uv, axis=1)))
            if i == k1:
                # the next keyframe's depth, matched to the points already known
                zp = ((Xi - Ci) @ Ri.T)[:, 2]
                d2h, d2w = D[j + 1].shape
                qx = np.clip((uv[:, 0] * d2w / wf).astype(int), 0, d2w - 1)
                qy = np.clip((uv[:, 1] * d2h / hf).astype(int), 0, d2h - 1)
                dm = D[j + 1][qy, qx]; v = V[j + 1][qy, qx] & (dm > 0.1) & (zp > 0.1)
                if v.sum() >= 20:
                    s = float(np.median(zp[v] / dm[v]))
    return C, Z, E, E_still


def solve(frames, cam, y0, R, zoom, masks, work, tag="", c=None, log=None):
    """frames: the shot's pictures (BGR, full height); R: camj["R"]; zoom: camj["zoom"]; masks(shot frame, w, h) ->
    bool mask of the people in the picture area at w x h, or None.  -> dict (see the module text) or None for a too-short
    shot"""
    c = c or {}
    N = len(frames)
    if N < 6:
        return None
    W, H = cam.W, cam.H
    zoom = np.asarray(zoom if zoom is not None else np.ones(N), float)
    kf = keyframes(N, int(c.get("camera_travel_step", STEP)))
    hD = max(16, round(H * WIDTH / W))
    imgs = np.asarray([cv2.cvtColor(cv2.resize(frames[k][y0:y0 + H], (WIDTH, hD), interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2RGB) for k in kf])
    fovs = [math.degrees(2 * math.atan(W / (2 * cam.f * zoom[k]))) for k in kf]
    D, V = _depths(imgs, fovs, work, tag)
    hf = max(16, round(H * FLOW_W / W))
    G = [cv2.cvtColor(cv2.resize(f[y0:y0 + H], (FLOW_W, hf), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
         for f in frames]
    M = {}
    for i in range(N):
        m = masks(i, FLOW_W, hf) if masks else None
        M[i] = np.zeros((hf, FLOW_W), bool) if m is None else np.asarray(m, bool)
        if M[i].any():
            M[i] = cv2.dilate(M[i].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    px = W / FLOW_W                                     # flow px -> picture px
    dolly = _chain(G, kf, D, V, False, R, zoom, cam.f, W, H, M)
    out = {"keyframes": kf, "frames": N}
    e_still = float(np.median(dolly[3][1:])) * px
    e_dolly = float(np.median(dolly[2][1:])) * px
    best, how = dolly, "travel"
    e_best = e_dolly
    if c.get("camera_zoom", True):
        zf = _chain(G, kf, D, V, True, R, zoom, cam.f, W, H, M)
        e_zoom = float(np.median(zf[2][1:])) * px
        zr = float(np.max(zf[1]) / np.min(zf[1]))
        out["error_zoom_px"] = round(e_zoom, 3)
        if e_zoom < ZOOM_GAIN * e_dolly and zr > 1.03:
            best, how, e_best = zf, "travel+zoom", e_zoom
    C = gaussian_filter1d(best[0], SMOOTH, axis=0, mode="nearest"); C -= C[0]
    Z = gaussian_filter1d(best[1], SMOOTH, mode="nearest") if how == "travel+zoom" else np.full(N, zoom[0])
    scene = float(np.median(D[0][V[0]])) if V[0].any() else 1.0
    path = float(np.sum(np.linalg.norm(np.diff(C, axis=0), axis=1)))
    span = float(np.max(np.linalg.norm(C - C[0], axis=1)))
    out.update({"error_still_px": round(e_still, 3), "error_travel_px": round(e_dolly, 3), "scene_depth": round(scene, 3),
                "path": round(path, 4), "span": round(span, 4)})
    if e_still - e_best < STILL_GAIN_PX or span < STILL_PATH * scene:       # the tracked camera already fits
        out.update({"how": "still", "travel": np.zeros((N, 3)).tolist(), "zoom": None})
    else:
        out.update({"how": how, "travel": C.tolist(), "zoom": [float(z) for z in Z]})
    if log:
        log("    camera travel: %s (path %.2f, span %.2f units, scene %.1f; error still %.2f / travel %.2f%s px)" % (
            out["how"], path, span, scene, e_still, e_dolly,
            " / zoom %.2f" % out["error_zoom_px"] if "error_zoom_px" in out else ""))
    return out
