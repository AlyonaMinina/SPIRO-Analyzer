"""Locate the 1 cm bracket on the bottom-right SPIRO plate holder."""

from typing import Tuple

import cv2
import numpy as np

from spiro_data import detect_mode_from_pixels


def _bar_ends(gray, y, start, stop, width, height):
    """Ends of the recessed bar: where it stops being darker than the holder face above and below it.

    Returns (left, right, depth) in region pixels with sub-pixel ends, or None.
    """
    inset = (stop - start) // 4
    column = gray[:, start + inset:stop - inset].mean(axis=1)
    # The bar's top and bottom: the steepest darkening above y and brightening below it.
    reach = max(4, round(0.012 * height))
    lo, hi = max(0, y - reach), min(len(column), y + reach + 1)
    slope = np.gradient(cv2.GaussianBlur(column.reshape(-1, 1), (0, 0), max(1.0, 0.0006 * height)).ravel())
    top = lo + int(np.argmin(slope[lo:y + 1]))
    bottom = y + int(np.argmax(slope[y:hi]))
    thickness = bottom - top + 1
    if thickness < 3 or slope[top] >= 0 or slope[bottom] <= 0:
        return None

    core = gray[top + thickness // 4:bottom - thickness // 4 + 1]
    # Narrow face bands hugging the bar, clear of its bevel and of the "1 cm" lettering above it.
    gap, band = max(1, thickness // 4), max(2, thickness // 3)
    above = gray[max(0, top - gap - band):max(0, top - gap)]
    below = gray[bottom + gap + 1:bottom + gap + 1 + band]
    if not len(core) or not len(above) or not len(below):
        return None
    face = (above.mean(axis=0) + below.mean(axis=0)) / 2
    depth = cv2.GaussianBlur((face - core.mean(axis=0)).reshape(1, -1), (0, 0), max(0.6, width / 1640))[0]
    typical = float(np.median(depth[start + inset:stop - inset]))
    if typical < 3:
        return None
    run = max(2, round(0.003 * width))
    slack = max(4, round(0.015 * width))
    window = max(3, round(0.01 * width))

    def edge(center, step, limit):
        # Lighting differs across the holder, so each end is judged against the depth just inside it:
        # the bar ends where it is less than half as recessed, as on the lit side of the holder.
        i = center
        while 0 <= i + step * run < len(depth) and (i - limit) * step <= 0:
            inside = depth[np.clip(i - step * np.arange(window), 0, len(depth) - 1)]
            cut = max(typical / 4, float(np.median(inside)) / 2)
            if (depth[i + step * np.arange(1, run + 1)] < cut).all():
                # Interpolate the half-depth crossing between i and the next column.
                a, b = depth[i], depth[i + step]
                return i + step * min(1.0, max(0.0, (a - cut) / (a - b))) if a != b else i
            i += step
        return None

    middle = (start + stop) // 2
    left = edge(middle, -1, start - slack)
    right = edge(middle, 1, stop + slack)
    if left is None or right is None:
        return None
    return left, right, typical


def _bracket_span(gray, width, height, left, top):
    """Find the wide recessed 1 cm bar and measure its own ends."""
    groove_kernel = np.ones((max(5, round(0.019 * height)) | 1, 1), np.uint8)
    smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(0.5, width / 1640),
                              sigmaY=max(0.6, height / 650))
    contrast = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, groove_kernel)
    span = max(5, round(0.049 * width))
    score = cv2.blur(contrast, (span, max(3, round(0.003 * height))))
    x0, x1 = round(0.806 * width) - left, round(0.872 * width) - left
    y0, y1 = round(0.848 * height) - top, round(0.928 * height) - top
    peaks = score[y0:y1, x0:x1].copy()
    strip = max(2, round(0.003 * height))
    gap_kernel = np.ones((1, max(3, round(0.003 * width))), np.uint8)
    best = None
    for _ in range(12):
        _, strength, _, (px, py) = cv2.minMaxLoc(peaks)
        if strength < 3.2:
            break
        x, y = px + x0, py + y0
        suppress = 2 * strip
        peaks[max(0, py - suppress):py + suppress + 1] = 0

        profile = contrast[y - strip:y + strip + 1].max(axis=0)
        profile = cv2.blur(profile.reshape(1, -1), (max(3, round(0.0025 * width)), 1))[0]
        dark = (profile >= max(1.5, 0.32 * strength)).astype(np.uint8)
        joined = cv2.morphologyEx(dark.reshape(1, -1), cv2.MORPH_CLOSE, gap_kernel)[0]
        if not joined[x]:
            continue
        left_gaps = np.flatnonzero(joined[:x] == 0)
        right_gaps = np.flatnonzero(joined[x:] == 0)
        start = int(left_gaps[-1]) + 1 if left_gaps.size else 0
        stop = x + int(right_gaps[0]) if right_gaps.size else len(joined)
        if not 0.035 * width <= stop - start <= 0.090 * width:
            continue

        # A thin seam can be darker than the bracket but loses most of its
        # contrast when averaged over the thickness of the wider groove.
        inset = (stop - start) // 4
        raw_profile = gray[:, start + inset:stop - inset].mean(axis=1)
        raw_contrast = cv2.morphologyEx(raw_profile, cv2.MORPH_BLACKHAT, groove_kernel).ravel()
        local_peak = raw_contrast[y - suppress:y + suppress + 1].max()
        if strength < 0.32 * local_peak:
            continue

        # Measure the bar itself, not the sides of the holder it is printed on.
        ends = _bar_ends(gray, y, start, stop, width, height)
        if ends is None:
            continue
        x_left, x_right, depth = ends
        width_fraction = (x_right - x_left) / width
        if not 0.035 <= width_fraction <= 0.085:
            continue
        quality = strength * min(1.0, depth / 8)
        confidence = float(min(0.95, strength / 8, depth / 12))
        candidate = (quality, round(x_left) + left, round(x_right) + left, y + top, confidence)
        if best is None or quality > best[0]:
            best = candidate
    return best


def detect_scale_bar(img: np.ndarray, mode=None) -> dict:
    """Return full-resolution bracket endpoints, scale and confidence."""
    h, w = img.shape[:2]
    result = None
    if min(h, w) >= 100:
        left, top = round(0.755 * w), round(0.815 * h)
        region = img[top:round(0.945 * h), left:round(0.92 * w)]
        mode = mode or detect_mode_from_pixels(img)
        gray = region[:, :, 1] if mode == 'night' else cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        result = _bracket_span(gray.astype(np.float32), w, h, left, top)
    if result is None:
        x1, x2, y = round(0.805 * w), round(0.875 * w), round(0.89 * h)
        confidence, method = 0.0, 'manual guide'
    else:
        _, x1, x2, y, confidence = result
        method = 'recessed 1 cm bar'
    return {'px_per_cm': float(x2 - x1), 'p1': (x1, y), 'p2': (x2, y),
            'confidence': confidence, 'method': method}


def px_per_cm_from_points(p1: Tuple, p2: Tuple) -> float:
    """Distance in pixels between the ends of the 1 cm bracket."""
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
