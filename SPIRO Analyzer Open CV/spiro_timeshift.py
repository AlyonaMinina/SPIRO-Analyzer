"""Move an experiment's timeline: rename SPIRO images and shift their file times.

A SPIRO with a wrong clock stamps every image name with the wrong date and time.
Here the user gives the true start, the earliest image is moved to it and every
other image keeps its distance from the first:

    plate1-20200101-000312-day.png  ->  plate1-20240514-093012-day.png

File modification times move by the same offset. A CSV log of every rename is
written to the experiment folder first, and the session files in it are updated
so saved work still finds its frames.
"""
import csv
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from spiro_data import IMAGE_EXTENSIONS, SPIRO_PATTERN

LOG_PREFIX = 'SPIRO_time_shift_'


@dataclass
class ShiftPlan:
    folder: Path
    first: datetime                     # earliest frame now
    offset: timedelta
    renames: List[Tuple[Path, Path]] = field(default_factory=list)
    retimed: List[Path] = field(default_factory=list)   # every image whose file time moves
    tokens: Dict[str, str] = field(default_factory=dict)  # old -> new name stem token

    @property
    def new_start(self):
        return self.first + self.offset


def _plate_images(folder):
    for plate in sorted(p for p in Path(folder).iterdir() if p.is_dir() and p.name.lower().startswith('plate')):
        for path in sorted(plate.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path


def _stamp(path):
    match = SPIRO_PATTERN.search(path.stem)
    if match:
        return match, datetime.strptime(match.group(2) + match.group(3), '%Y%m%d%H%M%S')
    return None, datetime.fromtimestamp(path.stat().st_mtime)


def experiment_start(folder) -> Optional[datetime]:
    """Earliest frame time over all plates, as the loader reads it."""
    times = [_stamp(path)[1] for path in _plate_images(folder)]
    return min(times) if times else None


def plan_shift(folder, new_start: datetime) -> ShiftPlan:
    """Work out every rename for moving the earliest frame to new_start. Nothing is changed."""
    folder = Path(folder)
    images = [(path, *_stamp(path)) for path in _plate_images(folder)]
    if not images:
        raise FileNotFoundError(f'No plate images found in {folder}')
    first = min(stamp for _, _, stamp in images)
    plan = ShiftPlan(folder, first, new_start.replace(microsecond=0) - first)
    if not plan.offset:
        return plan
    for path, match, stamp in images:
        plan.retimed.append(path)
        if match is None:
            continue
        moved = stamp + plan.offset
        token = f'{match.group(1)}-{moved:%Y%m%d}-{moved:%H%M%S}-{match.group(4)}'
        plan.tokens[match.group(0)] = token
        name = path.stem[:match.start()] + token + path.stem[match.end():] + path.suffix
        plan.renames.append((path, path.with_name(name)))
    sources = {old for old, _ in plan.renames}
    targets = [new for _, new in plan.renames]
    if len(set(targets)) != len(targets):
        raise ValueError('Two images would get the same name.')
    clashes = [new for new in targets if new.exists() and new not in sources]
    if clashes:
        raise FileExistsError(f'{len(clashes)} new names are already taken, e.g. {clashes[0].name}')
    return plan


def _write_log(plan, when):
    path = plan.folder / f'{LOG_PREFIX}{when:%Y%m%d-%H%M%S}.csv'
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['# experiment start moved from', f'{plan.first:%Y-%m-%d %H:%M:%S}',
                         'to', f'{plan.new_start:%Y-%m-%d %H:%M:%S}',
                         'offset (s)', int(plan.offset.total_seconds())])
        writer.writerow(['plate_folder', 'old_name', 'new_name'])
        for old, new in plan.renames:
            writer.writerow([old.parent.name, old.name, new.name])
    return path


def _shift_times(paths, offset):
    """Move the local clock reading, as the names do, so a shift across daylight saving stays exact."""
    def moved(ns):
        seconds, rest = divmod(ns, 1_000_000_000)
        return int((datetime.fromtimestamp(seconds) + offset).timestamp()) * 1_000_000_000 + rest

    for path in paths:
        info = path.stat()
        os.utime(path, ns=(moved(info.st_atime_ns), moved(info.st_mtime_ns)))


def apply_shift(plan: ShiftPlan) -> Optional[Path]:
    """Rename the images and move their file times. Returns the log path (None if nothing moved).

    Renames go through temporary names, since a shift by whole frame intervals
    lands images on each other's old names. Any failure puts every name back.
    """
    if not plan.offset:
        return None
    log = _write_log(plan, datetime.now())
    staged, done = [], []
    try:
        for i, (old, new) in enumerate(plan.renames):
            temp = old.with_name(f'.spiro-shift-{i}{old.suffix}')
            old.rename(temp)
            staged.append((old, temp, new))
        for old, temp, new in staged:
            temp.rename(new)
            done.append((old, temp, new))
    except Exception:
        for old, temp, new in reversed(done):
            new.rename(temp)
        for old, temp, _ in reversed(staged):
            temp.rename(old)
        log.unlink(missing_ok=True)
        raise
    renamed = {old: new for old, new in plan.renames}
    _shift_times([renamed.get(path, path) for path in plan.retimed], plan.offset)
    return log


def update_saved_names(plan: ShiftPlan) -> List[Path]:
    """Point the session and settings files of the experiment at the new image names."""
    if not plan.tokens:
        return []
    pattern = re.compile('|'.join(re.escape(token) for token in sorted(plan.tokens, key=len, reverse=True)))
    changed = []
    for path in plan.folder.rglob('*.json'):
        if any(part.lower().startswith('plate') for part in path.relative_to(plan.folder).parts[:-1]):
            continue
        try:
            text = path.read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            continue
        updated = pattern.sub(lambda m: plan.tokens[m.group(0)], text)
        if updated == text:
            continue
        try:
            json.loads(updated)
        except ValueError:
            continue
        temp = path.with_name(path.name + '.tmp')
        temp.write_text(updated, encoding='utf-8')
        os.replace(temp, path)
        changed.append(path)
    return changed


def describe_offset(offset: timedelta) -> str:
    seconds = int(offset.total_seconds())
    sign, seconds = ('−' if seconds < 0 else '+'), abs(seconds)
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = [f'{days} d' if days else '', f'{hours} h' if hours else '',
             f'{minutes} min' if minutes else '', f'{seconds} s' if seconds else '']
    return sign + ' '.join(p for p in parts if p) if any(parts) else 'no change'
