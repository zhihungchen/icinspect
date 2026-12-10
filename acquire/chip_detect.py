"""Find a DIP chip in a photo automatically: dark body → rotated rectangle → extent including the leads (ROI).

OpenCV and NumPy only: runs live on the Pi (on the preview) or offline on the desktop (during analysis).

    det = detect_chip(bgr)            # None if not found
    roi = crop_roi(bgr, det)          # rotate upright (long side vertical), crop including the leads

Coordinates are pixels of the input image; det["scale"] maps thumbnail coordinates back to full resolution.
"""
import math

import cv2
import numpy as np

# plastic body of NE555P and other DIP-8 parts (mm)
BODY_MM = (9.81, 6.35)          # length, width
# crop including the leads: margin on each long side and each short side (mm)
ROI_PAD_MM = (1.0, 3.0)


def _long_axis_angle(box):
    """Four corners of a rotated rectangle → long-side angle (degrees, (-90, 90], 0 = horizontal), long and short side lengths."""
    e1, e2 = box[1] - box[0], box[2] - box[1]
    l1, l2 = np.hypot(*e1), np.hypot(*e2)
    e, long_, short = (e1, l1, l2) if l1 >= l2 else (e2, l2, l1)
    ang = math.degrees(math.atan2(e[1], e[0]))
    while ang <= -90:
        ang += 180
    while ang > 90:
        ang -= 180
    return ang, long_, short


def detect_chip(img, work_width=640, dark_ratio=0.32, open_frac=0.05, body_mm=BODY_MM, pad_mm=ROI_PAD_MM,
                debug=False):
    """Return a dict (full-resolution coordinates) or None.

    Steps: downscale → estimate background brightness with a large closing (also cancels vignetting) → image / background → regions much darker than the background
    → the largest contour that is rectangular enough with a DIP-body aspect ratio.
    """
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    s = work_width / W
    g = cv2.resize(gray, (work_width, int(round(H * s))), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    h, w = g.shape

    # background: the closing kernel must be wider than the chip (about 1/4 of the frame width) so it "fills" the dark body with the surrounding brightness
    k = int(0.45 * w) | 1
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), w * 0.03)
    valid = bg > 0.25 * np.percentile(bg, 95)          # skip corners that are too dark (vignetting, box walls)
    ratio = np.where(valid, g / np.maximum(bg, 1), 1.0)

    mask = ((ratio < dark_ratio) & valid).astype(np.uint8) * 255
    # fill the white marking on the body (closing), then cut thin connections (opening) so the body does not merge with breadboard holes
    # the opening kernel must be larger than a breadboard hole and much smaller than the body width (hole about 2% of frame width, body width about 20%)
    kc = max(3, int(w * 0.02)) | 1
    ko = max(3, int(w * open_frac)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kc, kc)))
    # the marking is surrounded by the dark region → fill each contour (no marking can split the body)
    ext, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, ext, -1, 255, thickness=cv2.FILLED)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    want_aspect = body_mm[0] / body_mm[1]
    best, cands = None, []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.01 * w * h or area > 0.6 * w * h:
            continue
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        ang, L, S = _long_axis_angle(box)
        if S < 1:
            continue
        rect_area = L * S
        fill = area / rect_area                 # closer to 1 = more rectangular
        aspect = L / S
        x, y, bw, bh = cv2.boundingRect(c)
        touches = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        shape_ok = fill > 0.80 and abs(aspect - want_aspect) / want_aspect < 0.30
        # touching the frame edge: the body is cut off and the aspect ratio is wrong; keep only as a fallback (to report 'out of frame')
        cut_ok = touches and fill > 0.80 and area > 0.03 * w * h
        cands.append({"area": float(area), "fill": round(float(fill), 3), "aspect": round(float(aspect), 3),
                      "touches_edge": bool(touches), "ok": bool(shape_ok and not touches)})
        rank = 2 if (shape_ok and not touches) else (1 if cut_ok else 0)
        if rank and (best is None or (rank, area) > (best[0], best[1])):
            best = (rank, area, rect, box, ang, L, S, fill, aspect)

    if best is None:
        return {"found": False, "candidates": cands} if debug else None

    rank, area, rect, box, ang, L, S, fill, aspect = best
    inv = 1.0 / s
    (cx, cy) = rect[0]
    cx, cy, L, S = float(cx * inv), float(cy * inv), float(L * inv), float(S * inv)
    ang = float(ang)
    box_full = (box * inv).tolist()

    # scale: estimated from both the long and the short side and averaged; a large disagreement means a poor contour
    mm_per_px_L = body_mm[0] / L
    mm_per_px_S = body_mm[1] / S
    mm_per_px = (mm_per_px_L + mm_per_px_S) / 2

    roi_L = L + 2 * pad_mm[0] / mm_per_px
    roi_S = S + 2 * pad_mm[1] / mm_per_px
    roi_box = cv2.boxPoints(((cx, cy), (roi_L, roi_S), ang)).tolist()
    margin = 4
    roi_in_frame = bool(all(margin <= px <= W - margin and margin <= py <= H - margin for px, py in roi_box))

    # vignetting: background brightness at the ROI corners / at the frame centre
    def bg_at(px, py):
        xi = int(np.clip(px * s, 0, w - 1))
        yi = int(np.clip(py * s, 0, h - 1))
        return float(bg[yi, xi])
    center_bg = float(bg[h // 2, w // 2]) or 1.0
    corner_bg = min(bg_at(px, py) for px, py in roi_box)
    vignette = float(corner_bg / center_bg)

    # offset from the frame centre (mm)
    off_x = (cx - W / 2) * mm_per_px
    off_y = (cy - H / 2) * mm_per_px

    warnings = []
    if rank == 1:
        warnings.append("Chip touches frame edge; move it inward")
    if not roi_in_frame:
        warnings.append("Lead area outside frame")
    if vignette < 0.7:
        warnings.append(f"Too close to edge, in vignetting ({vignette:.0%})")
    if rank == 2 and abs(mm_per_px_L - mm_per_px_S) / mm_per_px > 0.15:
        warnings.append("Odd outline aspect ratio (occluded? tilted?)")

    det = {
        "found": True,
        "center_px": [round(cx, 1), round(cy, 1)],
        "angle_deg": round(ang, 2),                 # long-side direction, 0 = horizontal
        "body_px": [round(L, 1), round(S, 1)],
        "body_box_px": [[round(a, 1), round(b, 1)] for a, b in box_full],
        "roi_box_px": [[round(a, 1), round(b, 1)] for a, b in roi_box],
        "roi_size_px": [round(roi_L, 1), round(roi_S, 1)],
        "mm_per_px": round(mm_per_px, 5),
        "offset_mm": [round(off_x, 2), round(off_y, 2)],
        "fill": round(float(fill), 3), "aspect": round(float(aspect), 3),
        "roi_in_frame": roi_in_frame, "vignette": round(vignette, 3),
        "image_size": [W, H], "warnings": warnings,
        "ok": roi_in_frame and not warnings,
    }
    if debug:
        det["candidates"] = cands
        det["_mask"] = mask
    return det


def rescale(det, f):
    """Scale a detection made on a thumbnail to an image f times larger (e.g. preview 640 → full resolution 2592: f = 4.05)."""
    if not det or not det.get("found"):
        return det
    d = dict(det)
    for k in ("center_px", "body_px", "roi_size_px"):
        d[k] = [round(v * f, 1) for v in det[k]]
    for k in ("body_box_px", "roi_box_px"):
        d[k] = [[round(a * f, 1), round(b * f, 1)] for a, b in det[k]]
    d["image_size"] = [int(round(v * f)) for v in det["image_size"]]
    d["mm_per_px"] = round(det["mm_per_px"] / f, 6)
    d.pop("_mask", None)
    return d


def crop_roi(img, det, interp=cv2.INTER_LINEAR):
    """Rotate the ROI upright (long side vertical) and crop it; returns an image of roi_size_px with the long side as height.

    Rotation and translation only, no scaling: same pixel scale as the input. Telling 0° from 180° (notch up or down) is left to later alignment.
    """
    cx, cy = det["center_px"]
    L, S = det["roi_size_px"]
    ang = det["angle_deg"]
    # rotate the long side from ang to 90° (vertical)
    M = cv2.getRotationMatrix2D((cx, cy), ang - 90, 1.0)
    out_w, out_h = int(round(S)), int(round(L))
    M[0, 2] += out_w / 2 - cx
    M[1, 2] += out_h / 2 - cy
    return cv2.warpAffine(img, M, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def draw(img, det, color_body=(0, 220, 0), color_roi=(255, 200, 0)):
    """Draw the detection on the image (for debugging)."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if not det or not det.get("found"):
        return out
    t = max(2, out.shape[1] // 400)
    cv2.polylines(out, [np.int32(det["body_box_px"])], True, color_body, t)
    cv2.polylines(out, [np.int32(det["roi_box_px"])], True, color_roi, t)
    cx, cy = map(int, det["center_px"])
    cv2.drawMarker(out, (cx, cy), color_body, cv2.MARKER_CROSS, 10 * t, t)
    return out
