"""Shareable growth traces and lossless input/mask pairs for segmentation review."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np


MASK_LABELS = {'background': 0, 'seed': 1, 'shoot': 2, 'primary': 3,
               'lateral': 4, 'adventitious': 5}


def _sample_frames(records):
    indices = sorted(records)
    sample = {indices[i] for i in np.linspace(0, len(indices) - 1, min(12, len(indices)), dtype=int)}
    for mode in ('day', 'night'):
        failures = [idx for idx in indices if records[idx][0].mode == mode and any(
            r.root_quality or r.root_length_cm is None or r.shoot_area_um2 is None for r in records[idx])]
        sample.update(failures[i] for i in np.linspace(0, len(failures) - 1, min(6, len(failures)), dtype=int))
    return sample


def _write_png(archive, name, image):
    ok, encoded = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f'Could not encode {name}')
    archive.writestr(name, encoded.tobytes())


def _geometry(overlay):
    if overlay is None:
        return {}
    return {key: [path.tolist() for path in paths] for key, paths in (
        ('seed', overlay.seed), ('shoot', overlay.shoot), ('primary', [overlay.primary]),
        ('lateral', overlay.laterals), ('adventitious', overlay.adventitious))}


def _instance_mask(shape, scale, overlay):
    mask = np.zeros(shape, np.uint8)
    for name, paths in _geometry(overlay).items():
        points = [np.rint(np.asarray(p) * scale).astype(np.int32) for p in paths if len(p) > 1]
        if points:
            if name in ('shoot', 'seed'):
                for polygon in points:
                    cv2.fillPoly(mask, [polygon], MASK_LABELS[name])
            else:
                cv2.polylines(mask, points, False, MASK_LABELS[name], 1)
    return mask


def _plate_records(rows, pid):
    records = {}
    for row in rows:
        if row.plate_id == pid:
            records.setdefault(row.frame_idx, []).append(row)
    return records


def growth_debug_steps(rows, plates):
    """How many times write_growth_debug calls progress: once per sampled frame, the slow part."""
    return sum(len(_sample_frames(_plate_records(rows, pid))) for pid in plates)


def write_growth_debug(path, rows, plates, load_image, px_per_cm, progress=None):
    """Write all trace vectors plus aligned, native-resolution examples.

    progress() is called after each sampled frame's image and masks are written.
    """
    progress = progress or (lambda: None)
    manifest = {'format': 'SPIRO_growth_debug_v1', 'px_per_cm': px_per_cm,
                'mask_labels': MASK_LABELS, 'coordinates': 'x, y in display pixels',
                'reference_images': 'Lossless analysis inputs for sampled frames',
                'plates': {}}
    with ZipFile(path, 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for pid, (frames, drift, overlays) in plates.items():
            records = _plate_records(rows, pid)
            samples = _sample_frames(records)
            reference = frames[drift.reference_idx] if drift is not None else frames[0]
            preview = load_image(reference, drift)
            if preview is None:
                raise OSError(f'Could not read the analysis reference for {pid}')
            height, width = preview.shape[:2]
            plate_info = {'display_size': [width, height], 'drift_corrected': drift is not None, 'frames': {}}
            manifest['plates'][pid] = plate_info
            for idx, measurements in sorted(records.items()):
                frame = frames[idx]
                stem = f'{pid}/frame_{idx + 1:05d}'
                frame_info = {'source': Path(frame.path).name, 'frame_number': idx + 1,
                              'elapsed_h': frame.elapsed_h, 'mode': frame.mode, 'seeds': {}}
                plate_info['frames'][idx] = frame_info
                image, scale = None, None
                if idx in samples:
                    try:
                        image = load_image(frame, drift, full=True)
                    except (OSError, cv2.error):
                        pass
                    if image is not None:
                        h, w = image.shape[:2]
                        scale = (w / width, h / height)
                        name = f'{stem}_image.png'
                        _write_png(archive, name, image)
                        frame_info['image'] = name
                        frame_info['image_size'] = [w, h]
                for row in measurements:
                    mask = overlays.get(idx, {}).get(row.seed_id)
                    seed_info = {'group': row.group, 'root_status': row.root_status,
                                 'shoot_status': row.shoot_status, 'root_quality': row.root_quality,
                                 'geometry': _geometry(mask)}
                    frame_info['seeds'][row.seed_id] = seed_info
                    if image is not None:
                        name = f'{stem}_seed_{row.seed_id}_mask.png'
                        _write_png(archive, name, _instance_mask(image.shape[:2], scale, mask))
                        seed_info['mask'] = name
                if idx in samples:
                    progress()
        archive.writestr('manifest.json', json.dumps(manifest, separators=(',', ':')))
