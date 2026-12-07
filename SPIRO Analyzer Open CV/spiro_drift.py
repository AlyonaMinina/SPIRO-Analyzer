"""Perspective correction in a common reference coordinate system.

Every warp maps reference coordinates to coordinates in the original frame,
matching OpenCV's WARP_INVERSE_MAP convention. The final warps use full-res pixels.
"""

import threading
from uuid import uuid4
from pathlib import Path
from typing import List

import cv2
import numpy as np

from spiro_data import DISPLAY_SCALE, DisplayCache, FrameInfo, load_display, load_full


_PATCH_FRACTION = 0.10


def _registration_image(img: np.ndarray) -> np.ndarray:
    """Use edges in the green channel, which is available under both lights."""
    gray = cv2.GaussianBlur(img[:, :, 1].astype(np.float32), (0, 0), 0.8)
    dx = cv2.Scharr(gray, cv2.CV_32F, 1, 0, scale=1 / 32)
    dy = cv2.Scharr(gray, cv2.CV_32F, 0, 1, scale=1 / 32)
    return cv2.GaussianBlur(cv2.magnitude(dx, dy), (0, 0), 0.8)


def _peak_offset(left: float, peak: float, right: float) -> float:
    curvature = 2 * peak - left - right
    return (right - left) / (2 * curvature) if curvature > 0 else 0.0


def _patch_peak(search, patch, min_score, exclusion, min_gap):
    corr = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(corr)
    if score < min_score or not (0 < px < corr.shape[1] - 1 and 0 < py < corr.shape[0] - 1):
        return None
    dx = _peak_offset(corr[py, px - 1], score, corr[py, px + 1])
    dy = _peak_offset(corr[py - 1, px], score, corr[py + 1, px])
    # Ignore the main peak's neighborhood when checking for ambiguous matches.
    corr[max(0, py - exclusion):py + exclusion + 1,
         max(0, px - exclusion):px + exclusion + 1] = -1
    if score - corr.max() < min_gap:
        return None
    return px + dx, py + dy, score


def _match_patches(ref: np.ndarray, mov: np.ndarray, cross_mode: bool, radius: int):
    """Find distinctive, subpixel correspondences spread across the image."""
    h, w = ref.shape
    patch_size = max(9, round(min(h, w) * _PATCH_FRACTION))
    # Pick a corner in each region so a sparse plate still contributes matches.
    # Corners give position in both axes, including along the plate rim.
    corners = cv2.cornerMinEigenVal(ref, blockSize=5, ksize=3)
    xs = np.linspace(2, w - 2, 8, dtype=int)
    ys = np.linspace(2, h - 2, 8, dtype=int)
    min_score = 0.38 if cross_mode else 0.50
    points, matches, scores = [], [], []
    for top, bottom in zip(ys, ys[1:]):
        for left, right in zip(xs, xs[1:]):
            _, strength, _, (cx, cy) = cv2.minMaxLoc(corners[top:bottom, left:right])
            if strength < 0.1:
                continue
            cx, cy = left + cx, top + cy
            x = max(1, min(w - patch_size - 1, cx - patch_size // 2))
            y = max(1, min(h - patch_size - 1, cy - patch_size // 2))
            patch = ref[y:y + patch_size, x:x + patch_size]
            if patch.std() < 0.25:
                continue
            x0, y0 = max(0, x - radius), max(0, y - radius)
            x1, y1 = min(w, x + patch_size + radius), min(h, y + patch_size + radius)
            hit = _patch_peak(mov[y0:y1, x0:x1], patch, min_score, exclusion=4, min_gap=0.06)
            if hit is None:
                continue
            px, py, score = hit
            points.append((cx, cy))
            matches.append((cx + x0 + px - x, cy + y0 + py - y))
            scores.append(score)
    return np.asarray(points, np.float32), np.asarray(matches, np.float32), np.asarray(scores)


def _rigid_rotation(ref_vectors, mov_vectors):
    """Find the rotation minimizing squared error for paired 2D vectors."""
    dot = (ref_vectors * mov_vectors).sum(axis=-1)
    cross = ref_vectors[..., 0] * mov_vectors[..., 1] - ref_vectors[..., 1] * mov_vectors[..., 0]
    return np.arctan2(cross.sum(axis=-1), dot.sum(axis=-1))


def _fit_rigid(ref: np.ndarray, mov: np.ndarray, cross_mode: bool, radius: int):
    """Fit a rigid transform and reject matches with weak spatial support."""
    points, matches, scores = _match_patches(ref, mov, cross_mode, radius)
    if len(points) < 4:
        return None

    tolerance = max(1.0, min(ref.shape) / 450)
    # Test transforms from widely separated pairs of regions. Matching pairs
    # must preserve the distance between the two patches.
    first, second = np.triu_indices(len(points), k=1)
    ref_vectors = points[second] - points[first]
    mov_vectors = matches[second] - matches[first]
    ref_length = np.linalg.norm(ref_vectors, axis=1)
    pair_ok = ((ref_length >= 0.25 * min(ref.shape))
               & (abs(ref_length - np.linalg.norm(mov_vectors, axis=1)) <= 2 * tolerance))
    if not pair_ok.any():
        return None

    angles = _rigid_rotation(ref_vectors[pair_ok, None], mov_vectors[pair_ok, None])
    cos, sin = np.cos(angles), np.sin(angles)
    rotations = np.stack((cos, -sin, sin, cos), axis=1).reshape(-1, 2, 2)
    offsets = matches[first[pair_ok]] - np.einsum('nij,nj->ni', rotations, points[first[pair_ok]])
    errors = np.linalg.norm(points @ rotations.transpose(0, 2, 1)
                            + offsets[:, None, :] - matches, axis=2)
    inliers = errors <= tolerance
    # Prefer broad agreement, breaking ties by the patch matching scores.
    best = (inliers @ (1 + scores / (len(points) + 1))).argmax()
    supported = inliers[best]
    if supported.sum() < max(4, len(points) * 0.4):
        return None
    if np.any(np.ptp(points[supported], axis=0) < 0.20 * np.array(ref.shape[::-1])):
        return None

    src, dst = points[supported], matches[supported]
    src_center, dst_center = src.mean(axis=0), dst.mean(axis=0)
    angle = _rigid_rotation(src - src_center, dst - dst_center)
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos, -sin], [sin, cos]])
    offset = dst_center - rotation @ src_center
    warp = np.column_stack((rotation, offset)).astype(np.float32)
    return warp, float(np.median(scores[supported]))


def _register_rigid(ref: np.ndarray, mov: np.ndarray, cross_mode: bool):
    estimate = _fit_rigid(ref, mov, cross_mode, max(4, round(min(ref.shape) * 0.12)))
    if estimate is None:
        return None

    warp, score = estimate
    # Rotated patches can bias their initial translation. Search locally again
    # with the rotation already applied to remove that bias.
    if abs(warp[0, 1]) >= 0.5 / (_PATCH_FRACTION * min(ref.shape)):
        residual = _fit_rigid(ref, apply_warp(mov, warp), cross_mode, radius=5)
        if residual is not None:
            shift, score = residual
            warp = (warp @ np.vstack((shift, [0, 0, 1]))).astype(np.float32)
    return warp, score


def _project_points(points, warp):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), warp)[:, 0]


def _plate_matches(ref, mov, initial, cross_mode, radius):
    """Track small plate landmarks near the coarse rigid prediction."""
    h, w = ref.shape
    # The plate occupies the center of SPIRO images. Exclude the outer
    # backdrop and most of the holder, which move differently from its face.
    left, right = round(w * 0.113), round(w * 0.855)
    top, bottom = round(h * 0.019), round(h * 0.965)
    corners = cv2.goodFeaturesToTrack(ref[top:bottom, left:right], 350, 0.006,
                                      max(4, round(min(h, w) / 62)), blockSize=5)
    if corners is None:
        return None
    points = np.rint(corners[:, 0] + (left, top)).astype(int)
    predicted = np.rint(_project_points(points, initial)).astype(int)
    half = max(5, round(min(h, w) * 0.018))
    margin = half + radius
    min_score = 0.56 if cross_mode else 0.68
    sources, targets, scores = [], [], []
    for (x, y), (px, py) in zip(points, predicted):
        if not (margin <= px < w - margin and margin <= py < h - margin):
            continue
        if not (half <= x < w - half and half <= y < h - half):
            continue
        patch = ref[y - half:y + half + 1, x - half:x + half + 1]
        search = mov[py - margin:py + margin + 1, px - margin:px + margin + 1]
        hit = _patch_peak(search, patch, min_score, exclusion=3, min_gap=0.075)
        if hit is not None:
            dx, dy, score = hit
            sources.append((x, y))
            targets.append((px - radius + dx, py - radius + dy))
            scores.append(score)
    return np.asarray(sources, np.float32), np.asarray(targets, np.float32), np.asarray(scores)


def _plausible_homography(warp, shape):
    """Reject folds, poles, and extreme extrapolation near the frame edges."""
    h, w = shape
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    denominators = corners @ warp[2, :2] + warp[2, 2]
    if not np.isfinite(warp).all() or denominators.min() <= 0.65 or denominators.max() >= 1.45:
        return False
    projected = _project_points(corners, warp)
    area = cv2.contourArea(projected, oriented=True) / ((w - 1) * (h - 1))
    return 0.68 < area < 1.40 and np.max(np.abs(projected - corners)) < 0.28 * min(h, w)


def _fit_perspective(ref, mov, initial, cross_mode, radius):
    matches = _plate_matches(ref, mov, initial, cross_mode, radius)
    if matches is None:
        return None
    src, dst, scores = matches
    if len(src) < 18:
        return None
    h, w = ref.shape
    tolerance = max(0.8, min(h, w) / 680)
    # Set aside landmarks across the plate. A more flexible transform must
    # improve these held-out matches before it is allowed to warp the frame.
    validate = np.zeros(len(src), dtype=bool)
    validate[np.argsort(src[:, 0], kind='stable')[::3]] = True
    warp, inliers = cv2.findHomography(src[~validate], dst[~validate], cv2.RANSAC, tolerance)
    if warp is None or not _plausible_homography(warp, ref.shape):
        return None
    supported = inliers.ravel().astype(bool)
    if supported.sum() < max(10, 0.60 * len(supported)):
        return None
    hull = cv2.convexHull(src[~validate][supported])
    if cv2.contourArea(hull) < 0.15 * w * h:
        return None
    error = np.linalg.norm(_project_points(src[validate], warp) - dst[validate], axis=1)
    before = np.linalg.norm(_project_points(src[validate], initial) - dst[validate], axis=1)
    median, upper = np.percentile(error, [50, 75])
    baseline, baseline_upper = np.percentile(before, [50, 75])
    if median > tolerance or upper > baseline_upper + 0.10:
        return None
    if baseline - median < max(0.18, 0.20 * baseline):
        return None

    # Refit with all agreeing landmarks after model selection.
    agree = np.linalg.norm(_project_points(src, warp) - dst, axis=1) <= tolerance
    if agree.sum() < 4:
        return None
    refined, _ = cv2.findHomography(src[agree], dst[agree], 0)
    if refined is not None and _plausible_homography(refined, ref.shape):
        warp = refined
    return warp, float(np.median(scores[agree]))


def _register(ref, mov, cross_mode):
    rigid = _register_rigid(ref, mov, cross_mode)
    if rigid is None:
        initial = np.eye(3)
        radius = max(9, round(min(ref.shape) * 0.055))
    else:
        initial = np.vstack((rigid[0], [0, 0, 1]))
        radius = max(8, round(min(ref.shape) * 0.020))
    projective = _fit_perspective(ref, mov, initial, cross_mode, radius)
    if projective is not None:
        return projective
    return (initial, rigid[1]) if rigid is not None else None


def scale_warp(warp: np.ndarray, scale: float) -> np.ndarray:
    """Express a warp in coordinates scaled by `scale` on both images."""
    scaled = warp.copy()
    scaled[:2, 2] *= scale
    if scaled.shape == (3, 3):
        scaled[2, :2] /= scale
    return scaled


def apply_warp(img: np.ndarray, warp: np.ndarray, output_size=None) -> np.ndarray:
    """Apply a reference-to-frame warp in the image's pixel coordinates."""
    h, w = img.shape[:2]
    warp_image = cv2.warpPerspective if warp.shape == (3, 3) else cv2.warpAffine
    return warp_image(
        img, warp, (w, h) if output_size is None else output_size,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


class DriftResult:
    """Full-resolution warps and registration status for one plate."""

    def __init__(self, n_frames: int):
        self.warps = [np.eye(3, dtype=np.float64) for _ in range(n_frames)]
        self.cc = [0.0] * n_frames
        self.tx_full = [0.0] * n_frames
        self.ty_full = [0.0] * n_frames
        self.frame_status = ['Unmatched'] * n_frames
        self.frame_model = [''] * n_frames
        self.reference_idx = None
        self.enabled = True
        self.n_frames = n_frames

    def get_warp(self, idx: int) -> np.ndarray:
        if not self.enabled:
            return np.eye(3, dtype=np.float64)
        return self.warps[idx]


def night_grayscale_bgr(image: np.ndarray) -> np.ndarray:
    """Make a neutral night image while retaining three channels for mixed stacks."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# Export formats and their file endings. TIFF keeps full resolution and the cm calibration; GIF and MP4 are
# for slides and talks, so they are scaled down: a full plate would make GIFs of hundreds of megabytes.
STACK_FORMATS = {'TIFF': '.tif', 'GIF': '.gif', 'MP4': '.mp4'}
MOVIE_MAX_SIDE = {'.gif': 720, '.mp4': 1920}
MOVIE_FPS = 10


def _crop_box(shape, crop_roi):
    """The crop ROI (fractions of the reference image) as pixel bounds left, top, right, bottom."""
    h, w = shape[:2]
    if crop_roi is None:
        return 0, 0, w, h
    x0, y0, x1, y1 = crop_roi
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('The crop ROI must be inside the reference image.')
    left, right = round(x0*w), round(x1*w)
    top, bottom = round(y0*h), round(y1*h)
    if left == right or top == bottom:
        raise ValueError('The crop ROI is smaller than one image pixel.')
    return left, top, right, bottom


def _registered_frames(frames, result, reference, box, grayscale_night, progress_cb=None):
    """Yield the registered frames as BGR images, cropped to box, reporting each one done."""
    ref = result.reference_idx
    h, w = reference.shape[:2]
    left, top, right, bottom = box
    indices = [i for i, status in enumerate(result.frame_status) if status in ('Reference', 'Registered')]
    for page, i in enumerate(indices, 1):
        image = reference if i == ref else apply_warp(load_full(frames[i].path), result.get_warp(i), (w, h))
        image = image[top:bottom, left:right]
        if grayscale_night and frames[i].mode == 'night':
            image = night_grayscale_bgr(image)
        # Reported before handing the frame over: writers stop asking after the last frame.
        if progress_cb:
            progress_cb(page)
        yield image


def save_drift_movie(path: Path, frames: List[FrameInfo], result: DriftResult, progress_cb=None,
                     *, grayscale_night=False, crop_roi=None):
    """Write registered frames as an animated GIF or an MP4 video, chosen by the file ending."""
    ending = path.suffix.lower()
    reference = load_full(frames[result.reference_idx].path)
    box = _crop_box(reference.shape, crop_roi)
    width, height = box[2] - box[0], box[3] - box[1]
    factor = min(1.0, MOVIE_MAX_SIDE[ending] / max(width, height))
    size = (max(2, round(width * factor)), max(2, round(height * factor)))
    if ending == '.mp4':
        size = (size[0] - size[0] % 2, size[1] - size[1] % 2)    # video encoders need even sizes

    def images():
        for image in _registered_frames(frames, result, reference, box, grayscale_night, progress_cb):
            yield image if image.shape[1::-1] == size else cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    partial = path.with_suffix(f'.{uuid4().hex}.partial{ending}')
    try:
        if ending == '.gif':
            from PIL import Image
            # Each frame gets its own 256-colour palette, so day and night frames both keep their colours.
            # Median cut keeps the smooth agar gradients; the faster octree leaves blotches and grey bands.
            first, *rest = (Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).quantize(
                256, method=Image.Quantize.MEDIANCUT) for image in images())
            first.save(partial, format='GIF', save_all=True, append_images=rest,
                       duration=round(1000 / MOVIE_FPS), loop=0)
        else:
            writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*'mp4v'), MOVIE_FPS, size)
            if not writer.isOpened():
                raise RuntimeError('this computer cannot write MP4 videos with OpenCV.')
            try:
                for image in images():
                    writer.write(image)
            finally:
                writer.release()
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def save_drift_stack(path: Path, frames: List[FrameInfo], result: DriftResult, progress_cb=None,
                     *, px_per_cm=None, grayscale_night=False, crop_roi=None):
    """Write registered frames, optionally cropped in the reference image's coordinate system."""
    from tifffile import imwrite

    indices = [i for i, status in enumerate(result.frame_status)
               if status in ('Reference', 'Registered')]
    ref = result.reference_idx
    reference = load_full(frames[ref].path)
    metadata = {
        'axes': 'TYXS',
        'reference_frame': ref + 1,
        'source_frames': [
            {'frame': i + 1, 'filename': Path(frames[i].path).name,
             'mode': frames[i].mode, 'captured_at': frames[i].datetime.isoformat()}
            for i in indices
        ],
    }
    calibration = {}
    if px_per_cm is not None:
        if not np.isfinite(px_per_cm) or px_per_cm <= 0:
            raise ValueError('A positive scale in px/cm is required.')
        calibration = dict(resolution=(px_per_cm, px_per_cm), resolutionunit='CENTIMETER')
        metadata['pixels_per_cm'] = float(px_per_cm)
    if grayscale_night:
        metadata['night_grayscale'] = True
    box = left, top, right, bottom = _crop_box(reference.shape, crop_roi)
    if crop_roi is not None:
        metadata['crop_roi'] = {'left': left, 'top': top, 'width': right-left, 'height': bottom-top}
    page_shape = (bottom-top, right-left, *reference.shape[2:])

    def pages():
        for image in _registered_frames(frames, result, reference, box, grayscale_night, progress_cb):
            yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    partial = path.with_suffix(f'.{uuid4().hex}.partial.tif')
    try:
        imwrite(partial, pages(), shape=(len(indices), *page_shape),
                dtype=reference.dtype, photometric='rgb', metadata=metadata,
                bigtiff=len(indices) * int(np.prod(page_shape)) * reference.itemsize >= 4 * 1024**3 - 32 * 1024**2,
                compression='deflate', compressionargs={'level': 1}, **calibration)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def export_drift_stacks(destination: Path, plates, progress_cb=None, *, px_per_cm=None, grayscale_night=False,
                        crop_rois=None, stack_format='TIFF'):
    """Write one stable filename per plate in the experiment results folder, as TIFF, GIF or MP4."""
    ending = STACK_FORMATS[stack_format]
    destination.mkdir(parents=True, exist_ok=True)

    sizes = [sum(s in ('Reference', 'Registered') for s in result.frame_status)
             for _, _, result in plates]
    total = sum(sizes)
    completed = 0
    errors = []
    for (pid, frames, result), size in zip(plates, sizes):
        def progress(page):
            if progress_cb:
                progress_cb(pid, completed + page, total)

        progress(0)
        try:
            path = destination / f'{pid}-drift-corrected{ending}'
            crop_roi = None if crop_rois is None else crop_rois.get(pid)
            if ending == '.tif':
                save_drift_stack(path, frames, result, progress, px_per_cm=px_per_cm,
                                 grayscale_night=grayscale_night, crop_roi=crop_roi)
            else:
                save_drift_movie(path, frames, result, progress, grayscale_night=grayscale_night,
                                 crop_roi=crop_roi)
        except Exception as exc:
            errors.append(f'{pid}: {exc}')
        completed += size
    return destination, errors


def compute_drift(frames: List[FrameInfo], cache: DisplayCache, progress_cb=None,
                  reference_idx=None) -> DriftResult:
    """Align to one plate reference, with a fixed bridge for the other lighting mode."""
    result = DriftResult(len(frames))
    mode_refs = {}
    main_ref = None
    first_usable = None
    pending = {}
    retry = []
    identity = np.eye(3)

    def read_image(i):
        frame = frames[i]
        img = cache.get(frame.path)
        if img is None:
            try:
                img = load_display(frame.path)
            except (FileNotFoundError, cv2.error):
                result.frame_status[i] = 'Unreadable image'
                return None
        if min(img.shape[:2]) < 32 or (main_ref is not None and img.shape[:2] != main_ref[1].shape):
            result.frame_status[i] = 'Incompatible image size'
            return None
        mov = _registration_image(img)
        return mov if mov.std() >= 0.5 else None

    def set_reference(candidate):
        i = candidate[0]
        result.reference_idx = i
        result.frame_status[i] = 'Reference'
        result.cc[i] = 1.0
        mode_refs[frames[i].mode] = candidate

    def align(i, mov, candidates):
        tried = set()
        for candidate in candidates:
            if candidate is None:
                continue
            j, ref, ref_warp = candidate
            if j in tried or ref.shape != mov.shape:
                continue
            tried.add(j)
            cross_mode = frames[j].mode != frames[i].mode
            match = _register(ref, mov, cross_mode)
            if match is None:
                # Changed regions can make a template usable in one direction.
                reverse = _register(mov, ref, cross_mode)
                if reverse is None:
                    continue
                match = np.linalg.inv(reverse[0]), reverse[1]
            relative, score = match
            # Main reference -> lighting reference -> current frame.
            warp = relative @ ref_warp
            if abs(warp[2, 2]) < 1e-10:
                continue
            warp /= warp[2, 2]
            if np.any(np.abs(warp[2, :2]) > 1e-10) and not _plausible_homography(warp, mov.shape):
                continue
            return warp, score, candidate
        return None

    def save_match(i, mov, match):
        warp, score, _ = match
        mode_refs.setdefault(frames[i].mode, (i, mov, warp))
        result.frame_status[i] = 'Registered'
        result.frame_model[i] = 'Perspective' if np.any(np.abs(warp[2, :2]) > 1e-10) else 'Rigid'
        result.warps[i] = scale_warp(warp, 1 / DISPLAY_SCALE)
        result.cc[i] = score
        center = np.array([(mov.shape[1] - 1) / 2, (mov.shape[0] - 1) / 2])
        shift = (_project_points([center], warp)[0] - center) / DISPLAY_SCALE
        result.tx_full[i], result.ty_full[i] = map(float, shift)

    order = range(len(frames))
    if reference_idx is not None:
        if reference_idx not in order:
            raise ValueError('Select a reference frame on this plate.')
        ref = read_image(reference_idx)
        if ref is None:
            raise ValueError('The selected reference cannot be used. Choose a clear, readable frame.')
        main_ref = (reference_idx, ref, identity)
        set_reference(main_ref)
        # Look for the lighting bridge close in time to the chosen reference.
        order = sorted(order, key=lambda i: abs(i - reference_idx))

    for step, i in enumerate(order, 1):
        frame = frames[i]
        if progress_cb:
            progress_cb(step, len(frames), f'Registering frame {i + 1}/{len(frames)} [{frame.mode}]…')
        if i == reference_idx:
            continue
        mov = read_image(i)
        if mov is None:
            continue
        if main_ref is None:
            # Confirm the reference with another image before anchoring the stack.
            candidates = [first_usable, *pending.values()]
            pending[frame.mode] = (i, mov, identity)
            if first_usable is None:
                first_usable = pending[frame.mode]
        else:
            candidates = [mode_refs.get(frame.mode), main_ref]
        match = align(i, mov, candidates)
        if match is None:
            if frame.mode not in mode_refs:
                retry.append(i)
            continue
        if main_ref is None:
            main_ref = match[2]
            set_reference(main_ref)
            first_usable = None
            pending.clear()
        save_match(i, mov, match)

    if main_ref is None and first_usable is not None:
        set_reference(first_usable)
    for i in retry:
        candidate = mode_refs.get(frames[i].mode)
        if result.frame_status[i] == 'Unmatched' and candidate is not None:
            mov = read_image(i)
            if mov is not None:
                match = align(i, mov, [candidate])
                if match is not None:
                    save_match(i, mov, match)
    return result


def compute_drift_async(frames, cache, progress_cb=None, done_cb=None, error_cb=None,
                        reference_idx=None):
    """Run registration in a background thread."""
    def worker():
        try:
            result = compute_drift(frames, cache, progress_cb, reference_idx)
        except Exception as exc:
            if error_cb is None:
                raise
            error_cb(exc)
            return
        if done_cb:
            done_cb(result)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return thread
