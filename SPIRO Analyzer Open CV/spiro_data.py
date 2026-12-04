"""
spiro_data.py  —  Core data structures and experiment loader
=============================================================
Single source of truth for:
  - Experiment / plate / frame data structures
  - Filename parsing
  - Chronological frame sorting
  - Image loading at display vs full resolution
"""

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor


# ══════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
DISPLAY_SCALE    = 0.25   # 1/4 resolution for display / drift / preview
SPIRO_PATTERN    = re.compile(
    r'(plate\d+)-(\d{8})-(\d{6})-(day|night)', re.IGNORECASE
)


# ══════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ══════════════════════════════════════════════════════════════════════

@dataclass
class FrameInfo:
    """Metadata for one image frame."""
    path:      str
    plate_id:  str
    datetime:  datetime
    mode:      str          # 'day' or 'night'
    frame_idx: int          # index within plate timeline
    elapsed_h: float = 0.0  # hours from experiment start


@dataclass
class SeedInfo:
    """One detected/confirmed seed."""
    id:            int
    genotype:      str
    roi_id:        int                    # which genotype ROI it belongs to
    center:        Tuple[float, float]    # (x, y) in full-res plate coords
    ellipse:       Optional[tuple] = None # cv2 ellipse: (center, axes, angle)
    baseline_area: float = 0.0
    baseline_perim: float = 0.0
    baseline_ecc:  float = 0.0
    baseline_hue:  float = 0.0
    baseline_sat:  float = 0.0


@dataclass
class GenotypeROI:
    """User-drawn rectangle defining a genotype group on the plate."""
    id:       int
    name:     str
    rect:     Tuple[int, int, int, int]  # (x, y, w, h) in plate coords
    color:    str                         # hex colour for display
    seeds:    List[SeedInfo] = field(default_factory=list)


@dataclass
class PlateData:
    """All data for one plate."""
    plate_id:   str
    frames:     List[FrameInfo] = field(default_factory=list)
    plate_rect: Optional[Tuple[int,int,int,int]] = None  # agar area (x,y,w,h)
    rois:       List[GenotypeROI] = field(default_factory=list)
    # Drift
    warps:      List[np.ndarray] = field(default_factory=list)
    drift_ok:   bool = False


@dataclass
class Experiment:
    """Top-level experiment container."""
    folder:    str
    name:      str
    plates:    Dict[str, PlateData] = field(default_factory=dict)
    px_per_cm: float = 0.0
    scale_p1:  Optional[Tuple] = None  # ((x1,y1),(x2,y2)) scale bar endpoints
    start_dt:  Optional[datetime] = None


# ══════════════════════════════════════════════════════════════════════
# FILENAME PARSING
# ══════════════════════════════════════════════════════════════════════

def parse_filename(path: str) -> Optional[dict]:
    """Parse SPIRO filename. Returns dict or None."""
    name = Path(path).stem
    m    = SPIRO_PATTERN.search(name)
    if not m:
        return None
    return {
        'plate_id': m.group(1).lower(),
        'datetime': datetime.strptime(m.group(2) + m.group(3), '%Y%m%d%H%M%S'),
        'mode':     m.group(4).lower(),
    }

def detect_mode_from_pixels(img: np.ndarray) -> str:
    """Night: green channel >> red (G/R > 5)."""
    g = float(img[:,:,1].mean())
    r = float(img[:,:,2].mean()) + 1.0
    return 'night' if g/r > 5.0 else 'day'


# ══════════════════════════════════════════════════════════════════════
# EXPERIMENT LOADING
# ══════════════════════════════════════════════════════════════════════

def load_experiment(folder: str) -> Experiment:
    """
    Scan experiment folder for plate subfolders.
    Returns Experiment with populated PlateData per plate.
    Images are NOT loaded — only metadata is parsed.
    """
    fp   = Path(folder)
    name = fp.name
    exp  = Experiment(folder=str(fp), name=name)

    # Find plate subfolders
    plate_dirs = sorted([
        d for d in fp.iterdir()
        if d.is_dir() and d.name.lower().startswith('plate')
    ])
    if not plate_dirs:
        raise FileNotFoundError(f'No plate* subfolders found in {folder}')

    first_dt = None

    for pdir in plate_dirs:
        pid    = pdir.name.lower()
        plate  = PlateData(plate_id=pid)
        frames = []

        for p in sorted(pdir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            info = parse_filename(str(p))
            if info is None:
                # Fallback: read first few bytes to detect mode
                img  = cv2.imread(str(p))
                if img is None: continue
                info = {
                    'plate_id': pid,
                    'datetime': datetime.fromtimestamp(p.stat().st_mtime),
                    'mode':     detect_mode_from_pixels(img),
                }
            frames.append(FrameInfo(
                path=str(p),
                plate_id=pid,
                datetime=info['datetime'],
                mode=info['mode'],
                frame_idx=0,  # set below after sorting
            ))

        # Sort chronologically (day + night interleaved)
        frames.sort(key=lambda f: f.datetime)

        # Set frame indices and elapsed hours
        if frames:
            plate_start = frames[0].datetime
            if first_dt is None:
                first_dt = plate_start
            for i, f in enumerate(frames):
                f.frame_idx = i
                f.elapsed_h = (f.datetime - plate_start).total_seconds() / 3600.0

        plate.frames = frames
        exp.plates[pid] = plate

    exp.start_dt = first_dt
    return exp

def count_frames(exp: Experiment) -> dict:
    """Return {plate_id: (total, n_day, n_night)} for status display."""
    result = {}
    for pid, plate in exp.plates.items():
        n_day   = sum(1 for f in plate.frames if f.mode == 'day')
        n_night = sum(1 for f in plate.frames if f.mode == 'night')
        result[pid] = (len(plate.frames), n_day, n_night)
    return result


# ══════════════════════════════════════════════════════════════════════
# IMAGE LOADING
# ══════════════════════════════════════════════════════════════════════

def load_display(path: str) -> np.ndarray:
    """Load image at display resolution (1/4). Fast, fits in RAM."""
    if Path(path).suffix.lower() in ('.jpg', '.jpeg'):
        # JPEG can be decoded directly at 1/4 scale, which is several times faster.
        img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4)
        if img is not None:
            return img
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'Cannot read: {path}')
    h, w = img.shape[:2]
    return cv2.resize(img, (w//4, h//4), interpolation=cv2.INTER_AREA)

def load_full(path: str) -> np.ndarray:
    """Load image at full resolution. For measurements only."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'Cannot read: {path}')
    return img

def green_channel(img: np.ndarray) -> np.ndarray:
    """
    G-R channel, clipped to [0,255].
    Suppresses plastic (G-R≈-17→0), consistent day+night.
    """
    g = img[:,:,1].astype(np.int16)
    r = img[:,:,2].astype(np.int16)
    return np.clip(g - r, 0, 255).astype(np.uint8)

def to_display_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """BGR → RGB for PIL/Tkinter display."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


# ══════════════════════════════════════════════════════════════════════
# DISPLAY-RES CACHE
# ══════════════════════════════════════════════════════════════════════

class DisplayCache:
    """
    Thread-safe cache of display-resolution images.
    Preloads all frames of a plate in background.
    ~150MB for 240 frames at 1/4 res.
    """
    def __init__(self):
        self._cache: Dict[str, np.ndarray] = {}  # path → display img
        self._lock   = threading.Lock()
        self._stop   = threading.Event()

    def get(self, path: str) -> Optional[np.ndarray]:
        with self._lock:
            return self._cache.get(path)

    def preload(self, frames: List[FrameInfo],
                progress_cb=None, done_cb=None):
        """Start background preload. progress_cb(i, n) called per frame."""
        self._stop.clear()

        def load(path):
            # Decode outside the lock so the GUI can read cached frames meanwhile.
            if self._stop.is_set() or self.get(path) is not None:
                return
            try:
                image = load_display(path)
            except Exception:
                return
            with self._lock:
                self._cache.setdefault(path, image)

        def worker():
            n = len(frames)
            # OpenCV releases the GIL while decoding, so several files load in parallel.
            workers = max(2, min(8, (os.cpu_count() or 4) - 1))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, _ in enumerate(pool.map(load, [f.path for f in frames]), 1):
                    if progress_cb and (i % 4 == 0 or i == n):
                        progress_cb(i, n)
            if done_cb:
                done_cb()
        t = threading.Thread(target=worker, daemon=True)
        t.start()
        return t

    def stop(self):
        self._stop.set()

    def clear(self):
        with self._lock:
            self._cache.clear()

    def loaded_count(self) -> int:
        with self._lock:
            return len(self._cache)
