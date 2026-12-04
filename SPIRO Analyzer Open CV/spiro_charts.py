"""Charts and group statistics for the two SPIRO assays."""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import combinations
from string import ascii_lowercase

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from scipy.stats import t, tukey_hsd

from spiro_growth import SHOOT_CHLOROSIS_METRICS


COLORS = ('#ee6960', '#55a7e1', '#79c754', '#efa343', '#b48adb',
          '#27bba3', '#ed7da8', '#cdc669', '#8aa5a5', '#71bad2')
GROWTH_METRICS = {
    'root_length_cm': 'Primary root length (cm)',
    'lateral_root_length_cm': 'Lateral root length (cm)',
    'adventitious_root_length_cm': 'Adventitious root length (cm)',
    'total_root_length_cm': 'Total root length (cm)',
    'shoot_area_um2': 'Shoot area (µm²)',
}
LATERAL_ROOT_COUNT = 'lateral_root_count'
_WHITE_EXPORT = ContextVar('white_chart_export', default=False)


def group_colors(names):
    return {name: COLORS[i % len(COLORS)] for i, name in enumerate(sorted(set(names)))}


@contextmanager
def white_chart_exports():
    """Use a white chart theme in the current export worker only."""
    token = _WHITE_EXPORT.set(True)
    try:
        yield
    finally:
        _WHITE_EXPORT.reset(token)


def _chart_foreground():
    return '#222222' if _WHITE_EXPORT.get() else '#eeeeee'


def add_hover(ax, x, y, labels, *, boxes=False):
    """Attach labels that the GUI shows when the pointer is over chart data.

    Points are (x, y) pairs. With boxes=True, x and y hold (start, end) pairs
    and each label covers that data rectangle, such as a bar.
    """
    if _WHITE_EXPORT.get():
        return
    labels = list(labels)
    if labels:
        xy = np.column_stack((np.ravel(np.asarray(x, float)), np.ravel(np.asarray(y, float))))
        ax.figure.__dict__.setdefault('spiro_hover', []).append((ax, xy, labels, boxes))


def value_text(value):
    return f'{value:.4g}'


def _figure(title, ylabel, xlabel):
    white = _WHITE_EXPORT.get()
    foreground = _chart_foreground()
    fig = Figure(figsize=(10.5, 6), dpi=110, facecolor='white' if white else '#111111', constrained_layout=True)
    ax = fig.subplots()
    ax.set_facecolor('white' if white else '#171717')
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(colors=foreground)
    for label in (ax.title, ax.xaxis.label, ax.yaxis.label):
        label.set_color(foreground)
    for spine in ax.spines.values():
        spine.set_color('#b6b6b6' if white else '#464646')
    ax.set_axisbelow(True)
    ax.grid(color=foreground, alpha=0.15)
    return fig, ax


def _legend(ax, **options):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        white = _WHITE_EXPORT.get()
        legend = ax.legend(handles, labels, facecolor='white' if white else '#222222',
                           labelcolor=_chart_foreground(), framealpha=0.95,
                           edgecolor='#b6b6b6' if white else '#464646', fontsize=9, **options)
        legend.get_title().set_color(_chart_foreground())
        return legend


def germination_figure(seeds_by_plate, germination, measurements, plate_id=None):
    """Plot observed germination probability with censoring at each seed's last usable frame."""
    events = defaultdict(list)
    seeds_at = defaultdict(lambda: defaultdict(list))
    for pid, seeds in seeds_by_plate.items():
        if plate_id is not None and pid != plate_id:
            continue
        for seed in seeds:
            sid = seed['id']
            result = germination.get(pid, {}).get(sid)
            series = measurements.get(pid, {}).get(sid, [])
            usable = [m for m in series if not m.excluded]
            if result is None or not usable:
                continue
            start = usable[0].elapsed_h
            observed = result.t_reported_h if result.germinated else None
            group = seed.get('genotype') or 'Unassigned'
            events[group].append(
                (start, usable[-1].elapsed_h if observed is None else observed, observed is not None))
            if observed is not None:
                frame = result.frame_reported
                seeds_at[group][observed].append(
                    ('' if plate_id else f'{pid} · ') + f'{group} · seed {seed.get("group_num", sid)}'
                    + (f' · frame {frame + 1}' if frame is not None else ''))
    if not events:
        return None

    title = f'Germination on {plate_id}' if plate_id else 'Germination across all groups'
    fig, ax = _figure(title, 'Germinated (%)', 'Elapsed time (h)')
    palette = group_colors(seed.get('genotype') or 'Unassigned'
                           for seeds in seeds_by_plate.values() for seed in seeds)
    first = min(start for series in events.values() for start, _, _ in series)
    last = max(end for series in events.values() for _, end, _ in series)
    for group, series in sorted(events.items()):
        survival = 1.0
        x, y = [min(start for start, _, _ in series)], [0.0]
        for time in sorted({end for _, end, detected in series if detected}):
            at_risk = sum(start <= time <= end for start, end, _ in series)
            detected = sum(end == time and happened for _, end, happened in series)
            survival *= 1 - detected / at_risk
            x.append(time)
            y.append(100 * (1 - survival))
        x.append(max(end for _, end, _ in series))
        y.append(y[-1])
        ax.step(x, y, where='post', label=group, color=palette[group], linewidth=2)
        # Each rise in the curve lists the seeds that germinated at that time.
        rises, labels = [], []
        for i in range(1, len(x) - 1):
            names = seeds_at[group][x[i]]
            shown = names[:8] + ([f'… and {len(names) - 8} more'] if len(names) > 8 else [])
            rises.append(i)
            labels.append('\n'.join([f'{group} · {x[i]:.1f} h · {y[i]:.0f}% germinated', *shown]))
        add_hover(ax, [(x[i], x[i]) for i in rises], [(y[i - 1], y[i]) for i in rises], labels, boxes=True)
    ax.set(xlim=(first, max(first + 0.01, last)), ylim=(-2, 102))
    _legend(ax)
    return fig


def _growth_measurement_excluded(row, metric):
    return metric in str(row.get('excluded_metrics', '')).split(',')


class _DaylightTracks(dict):
    """Keep the image schedule alongside the ratios for endpoint sampling."""

    def __init__(self, tracks, nights):
        super().__init__(tracks)
        self.nights = nights
        self.days = {key: times[~np.isin(times, list(nights[key]))]
                     for key, (times, _, _) in tracks.items() if key in nights}

    def endpoint_hour(self, key, hour):
        times = self[key][0]
        if key in self.nights and times[0] <= hour <= times[-1]:
            if _nearest_time(times, hour) in self.nights[key]:
                return _nearest_time(self.days[key], hour)
        return hour


def _nearest_time(times, hour):
    i = times.searchsorted(hour)
    return min(times[max(0, i - 1):i + 1], key=lambda time: abs(time - hour), default=None)


def _seed_series(items, value, time, key, *, excluded=None, keep_missing=False, daylight_only=False):
    """Per-seed sorted (time, value) arrays and the largest gap that may be interpolated."""
    tracks = defaultdict(list)
    timelines = defaultdict(set)
    barriers = defaultdict(set)
    nights = defaultdict(set) if daylight_only else None
    keep_missing = keep_missing or daylight_only
    for item in items:
        seed = key(item)
        moment = time(item)
        timelines[seed].add(moment)
        night = daylight_only and item.get('mode') == 'night'
        if night:
            nights[seed].add(moment)
        if night or (excluded is not None and excluded(item)):
            barriers[seed].add(moment)
        else:
            measured = value(item)
            if measured is not None:
                tracks[seed].append((moment, measured))
            elif keep_missing:
                barriers[seed].add(moment)
    output = {}
    for seed, series in tracks.items():
        times = np.asarray(sorted(timelines[seed]))
        steps = np.diff(times)
        gap = min(6.0, 2.5 * np.median(steps)) if steps.size else 0
        # If timestamps are tied, use the last measurement at that time.
        measured = {moment: value for moment, value in series if moment not in barriers[seed]}
        if measured:
            # NaN separates measurements on either side of a manual exclusion.
            first, last = min(measured), max(measured)
            measured.update((moment, np.nan) for moment in barriers[seed] if keep_missing or first < moment < last)
            xy = np.asarray(sorted(measured.items()))
            output[seed] = (xy[:, 0], xy[:, 1], gap)
    return _DaylightTracks(output, nights) if daylight_only else output


def _growth_tracks(rows, metric):
    return _seed_series(rows, lambda row: getattr(row, metric), lambda row: row.hours_since_germination,
                        lambda row: (row.plate_id, row.group, row.seed_id))


def _change_tracks(changes, metric):
    return _seed_series(changes, lambda item: item[f'{metric}_change'], lambda item: item['hours_since_treatment'],
                        lambda item: (item['plate_id'], item['group'], item['seed_id']))


def _sample(times, values, gap, target, *, discrete=False):
    i = int(np.searchsorted(times, target))
    if discrete:
        # Use the nearest recorded frame within half the typical frame interval
        # and half-hour grid bin. A missing nearest frame stays missing.
        nearest = min(range(max(0, i - 1), min(len(times), i + 1)),
                      key=lambda j: abs(times[j] - target), default=None)
        tolerance = max(1 / 3600, min(.5, gap / 5))
        if nearest is not None and abs(times[nearest] - target) <= tolerance and np.isfinite(values[nearest]):
            return float(values[nearest])
        return None
    for j in (i, i - 1):
        if 0 <= j < len(times) and abs(times[j] - target) <= 1 / 3600:
            return float(values[j]) if np.isfinite(values[j]) else None
    if 0 < i < len(times) and times[i] - times[i - 1] <= gap and np.isfinite(values[i-1:i+1]).all():
        return float(np.interp(target, times, values))
    return None


def _group_samples(tracks, group, time, *, discrete=False):
    values = [_sample(x, y, gap, time, discrete=discrete) for (_, name, _), (x, y, gap) in tracks.items()
              if name == group]
    return np.asarray([value for value in values if value is not None])


def _endpoint_observations(tracks, hour, *, discrete=False):
    for key, (times, values, gap) in tracks.items():
        sample_hour = tracks.endpoint_hour(key, hour) if isinstance(tracks, _DaylightTracks) else hour
        if sample_hour is not None:
            value = _sample(times, values, gap, sample_hour, discrete=discrete)
            if value is not None:
                yield key, value


def _growth_grid(tracks):
    last = max(x[-1] for x, _, _ in tracks.values())
    return np.arange(0, last + 1e-6, max(1, int(np.ceil(last / 500))))


def _change_grid(tracks, *, discrete=False):
    """Align growth to the time reference at 0 h."""
    first = min(x[0] for x, _, _ in tracks.values())
    last = max(x[-1] for x, _, _ in tracks.values())
    if discrete:
        gaps = [gap for _, _, gap in tracks.values() if gap > 0]
        if not gaps:
            return np.unique([hour for x, _, _ in tracks.values() for hour in x])
        interval = min(1.0, max(1 / 3600, round(np.median(gaps) / 2.5 * 3600) / 3600))
        step = interval * max(1, int(np.ceil((last - first) / (500 * interval))))
        return step * np.arange(min(0, round(first / step)), round(last / step) + 1)
    step = max(1, int(np.ceil((last - first) / 500)))
    start = -step * np.floor(max(0.0, -first) / step)
    return np.arange(start, last + 1e-6, step)


def _group_curve(tracks, group, grid, floor=0.0, *, discrete=False):
    samples = [_group_samples(tracks, group, hour, discrete=discrete) for hour in grid]
    count = np.array([len(values) for values in samples])
    mean = np.array([values.mean() if len(values) else np.nan for values in samples])
    spread = np.array([values.std(ddof=1) / np.sqrt(len(values)) if len(values) >= 2 else np.nan
                       for values in samples])
    half_width = t.ppf(.975, count - 1) * spread
    lower = mean - half_width
    return count, mean, lower if floor is None else np.maximum(floor, lower), mean + half_width


def _group_curve_records(tracks, metric, groups):
    if not tracks:
        return []
    discrete = metric == LATERAL_ROOT_COUNT
    grid = _change_grid(tracks, discrete=discrete)
    records = []
    for group in groups:
        count, mean, lower, upper = _group_curve(tracks, group, grid, discrete=discrete)
        for hour, n, avg, lo, hi in zip(grid, count, mean, lower, upper):
            record = dict(metric=metric, group=group, hours_from_reference=float(hour), n=int(n),
                          mean=float(avg) if n else None, ci95_lower=float(lo) if n >= 2 else None,
                          ci95_upper=float(hi) if n >= 2 else None)
            if discrete:
                record['total_lateral_roots'] = round(n * avg) if n else None
            records.append(record)
    return records


def growth_curve_statistics(rows):
    groups = sorted({row.group for row in rows})
    for metric in GROWTH_METRICS:
        tracks = _growth_tracks(rows, metric)
        if not tracks:
            continue
        grid = _growth_grid(tracks)
        for group in groups:
            count, mean, low, high = _group_curve(tracks, group, grid)
            for hour, n, average, lower, upper in zip(grid, count, mean, low, high):
                yield dict(metric=metric, group=group, hours_since_germination=float(hour), n=int(n),
                           mean=float(average) if n else None,
                           ci95_lower=float(lower) if n >= 2 else None,
                           ci95_upper=float(upper) if n >= 2 else None)


def growth_figure(rows, metric, plate_id=None):
    """Render one line per seed for a plate or group means with 95% confidence intervals."""
    groups = sorted({row.group for row in rows})
    palette = group_colors(groups)
    tracks = _growth_tracks([r for r in rows if plate_id is None or r.plate_id == plate_id], metric)
    title = f'{plate_id} · Individual seedlings' if plate_id else 'All groups · Mean and 95% CI (band for n ≥ 3)'
    fig, ax = _figure(title, GROWTH_METRICS[metric], 'Hours since germination')
    if plate_id is not None:
        labeled = set()
        for (_, group, _), (x, y, gap) in sorted(tracks.items()):
            breaks = np.flatnonzero(np.diff(x) > gap) + 1
            for xs, ys in zip(np.split(x, breaks), np.split(y, breaks)):
                ax.plot(xs, ys, color=palette[group], alpha=0.8, lw=1.5, marker='.' if len(xs) == 1 else None,
                        label=group if group not in labeled else None)
                labeled.add(group)
    elif tracks:
        grid = _growth_grid(tracks)
        for group in groups:
            count, mean, low, high = _group_curve(tracks, group, grid)
            if not np.isfinite(mean).any():
                continue
            ax.plot(grid, mean, marker='.' if np.isfinite(mean).sum() == 1 else None,
                    color=palette[group], label=group, linewidth=2)
            ax.fill_between(grid, low, high, where=count >= 3, color=palette[group], alpha=0.2)
    if not ax.lines:
        ax.text(.5, .5, 'No usable measurements', transform=ax.transAxes,
                ha='center', color=_chart_foreground())
    ax.set_ylim(bottom=0)
    _legend(ax)
    return fig


def _compact_letters(names, rejected):
    """Insert and absorb letters so every nonsignificant pair shares a letter."""
    columns = [frozenset(names)]
    for a, b in rejected:
        split = set()
        for column in columns:
            if a in column and b in column:
                split.update((column - {a}, column - {b}))
            else:
                split.add(column)
        columns = [column for column in split if not any(column < other for other in split)]
    order = {name: i for i, name in enumerate(names)}
    columns.sort(key=lambda col: tuple(sorted(order[name] for name in col)))

    def label(index):
        prefix, remainder = divmod(index, len(ascii_lowercase))
        return (label(prefix - 1) if prefix else '') + ascii_lowercase[remainder]

    return {name: ' '.join(label(i) for i, column in enumerate(columns) if name in column)
            for name in names}


def tukey_letters(samples):
    """Compare groups with at least two observations using Tukey HSD at alpha = 0.05."""
    testable = [group for group, values in samples.items() if len(values) >= 2]
    if len(testable) < 2 or not any(np.var(samples[group]) > 0 for group in testable):
        return {}
    pvalues = tukey_hsd(*(samples[group] for group in testable)).pvalue
    pairs = list(combinations(range(len(testable)), 2))
    if not all(np.isfinite(pvalues[i, j]) for i, j in pairs):
        return {}
    return _compact_letters(testable, [(testable[i], testable[j]) for i, j in pairs if pvalues[i, j] < .05])


def _endpoint_hours(tracks, *, discrete=False):
    """Candidate 24-hour endpoints after the time reference."""
    last = max((x[-1] for x, _, _ in tracks.values()), default=0)
    margin = .5 if discrete else 1 / 3600
    return range(24, int(last + margin) + 1, 24)


def endpoint_statistics(rows):
    return _endpoint_statistics(lambda metric: _growth_tracks(rows, metric),
                                sorted({r.group for r in rows}), 'hours_since_germination')


def _endpoint_statistics(tracks_for, groups, time_key):
    output = []
    by_metric = {metric: tracks_for(metric) for metric in GROWTH_METRICS}
    hours = sorted({hour for tracks in by_metric.values() for hour in _endpoint_hours(tracks)})
    for metric, tracks in by_metric.items():
        for hour in hours:
            samples = {group: _group_samples(tracks, group, hour) for group in groups}
            ranked = sorted((g for g in groups if samples[g].size), key=lambda g: (-samples[g].mean(), g))
            letters = tukey_letters({group: samples[group] for group in ranked})
            for group, values in samples.items():
                n = len(values)
                output.append(dict(metric=metric, **{time_key: hour}, group=group, n=n,
                                   mean=float(values.mean()) if n else None,
                                   std_dev=float(values.std(ddof=1)) if n >= 2 else None,
                                   tukey_hsd_cld=letters.get(group, '')))
    return output


def endpoint_figure(stats, metric, time_key='hours_since_germination', labels=GROWTH_METRICS,
                    time_label='Hours since germination', order=None, *, unit='seedlings', scope=''):
    title = f'{labels[metric]} · Mean ± SD of {unit}\nTukey HSD within each time point (α = 0.05)'
    if metric in SHOOT_CHLOROSIS_METRICS:
        title += '\nNight endpoints use the closest daylight frame'
    if scope:
        title += f'\n{scope}'
    fig, ax = _figure(title, labels[metric], 'Test group')
    lookup = {(r['group'], r[time_key]): r for r in stats if r['metric'] == metric and r['n']}
    present = {group for group, _ in lookup}
    groups = [group for group in order if group in present] if order is not None else sorted(present)
    hours = sorted({hour for group, hour in lookup if group in groups})
    fig.set_size_inches(max(10.5, min(22, 2.5 + .32 * len(groups) * len(hours))), 6)
    palette = colormaps['Blues'](np.linspace(.40, .84, len(hours)))
    spacing = 0.84 / max(1, len(hours))
    foreground = _chart_foreground()
    for index, (hour, color) in enumerate(zip(hours, palette)):
        label = f'{hour:g} h'
        for pos, group in enumerate(groups):
            row = lookup.get((group, hour))
            if row is None:
                continue
            x = pos + (index - (len(hours) - 1) / 2) * spacing
            error = row['std_dev'] or 0
            ax.bar(x, row['mean'], width=spacing * .9, yerr=error if error else None,
                   color=color, capsize=2, label=label, error_kw=dict(ecolor=foreground, linewidth=1))
            label = None
            spread = f' ± {value_text(error)} SD' if row['std_dev'] is not None else ''
            letters = f'\nTukey group: {row["tukey_hsd_cld"]}' if row['tukey_hsd_cld'] else ''
            add_hover(ax, [(x - spacing * .45, x + spacing * .45)], [(0, row['mean'])],
                      [f'{group} · {hour:g} h\nMean {value_text(row["mean"])}{spread} (n = {row["n"]})'
                       f'{letters}'], boxes=True)
            if row['tukey_hsd_cld']:
                below = row['mean'] < 0
                ax.annotate(row['tukey_hsd_cld'], (x, row['mean'] + (-error if below else error)),
                            xytext=(0, -5 if below else 5), textcoords='offset points', ha='center',
                            va='top' if below else 'bottom', color=foreground, fontsize=8)
    if not ax.patches:
        ax.text(.5, .5, 'No usable observations at 24-hour intervals', transform=ax.transAxes,
                ha='center', color=foreground)
    ax.set_xticks(range(len(groups)), labels=groups)
    if any(len(group) > 18 for group in groups):
        for label in ax.get_xticklabels():
            label.set_rotation(20)
            label.set_ha('right')
    ax.xaxis.grid(False)
    ax.margins(y=.20)
    if all(r['mean'] >= 0 for r in lookup.values()):
        ax.set_ylim(bottom=0)
    else:
        ax.axhline(0, color='#6a6a6a', linewidth=1)
    _legend(ax, title=time_label, ncol=min(8, max(1, len(hours))), loc='upper center', bbox_to_anchor=(.5, -.11))
    return fig


# ── Growth change relative to a treatment frame ─────────────────────────
CHANGE_LABELS = {metric: f'Change in {label[0].lower()}{label[1:]}' for metric, label in GROWTH_METRICS.items()}


def growth_changes(rows, treatment_h):
    """Express each seedling's measurements relative to its value at the treatment start.

    treatment_h maps plate_id to the elapsed hours of that plate's treatment frame.
    A missing value at the treatment frame is interpolated from neighbouring frames when
    they are close enough in time; otherwise that seedling has no change for the metric.
    """
    rows = [row for row in rows if row.plate_id in treatment_h]

    def relative(row):
        return row.elapsed_h - treatment_h[row.plate_id]

    baselines = {}
    for metric in GROWTH_METRICS:
        series = _seed_series(rows, lambda row: getattr(row, metric), relative,
                              lambda row: (row.plate_id, row.seed_id))
        for seed, (x, y, gap) in series.items():
            baselines[metric, seed] = _sample(x, y, gap, 0.0)
    output = []
    for row in rows:
        seed = (row.plate_id, row.seed_id)
        item = dict(plate_id=row.plate_id, group=row.group, seed_id=row.seed_id, group_num=row.group_num,
                    frame_idx=row.frame_idx, elapsed_h=row.elapsed_h, hours_since_treatment=relative(row),
                    mode=row.mode)
        for metric in GROWTH_METRICS:
            value, base = getattr(row, metric), baselines.get((metric, seed))
            change = value - base if value is not None and base is not None else None
            item[metric] = value
            item[f'{metric}_at_treatment'] = base
            item[f'{metric}_change'] = change
            item[f'{metric}_change_pct'] = 100 * change / base if change is not None and base else None
        item.update(root_status=row.root_status, shoot_status=row.shoot_status, root_quality=row.root_quality)
        output.append(item)
    return output


def change_figure(changes, metric, plate_id=None):
    """Plot changes since treatment: one line per seedling for a plate, or group means with 95% CI."""
    groups = sorted({item['group'] for item in changes})
    palette = group_colors(groups)
    tracks = _change_tracks([c for c in changes if plate_id is None or c['plate_id'] == plate_id], metric)
    title = f'{plate_id} · Individual seedlings' if plate_id else 'All groups · Mean and 95% CI (band for n ≥ 3)'
    fig, ax = _figure(title, CHANGE_LABELS[metric], 'Hours relative to treatment start')
    ax.axhline(0, color='#5a5a5a', linewidth=1)
    ax.axvline(0, color='#efa343', linewidth=1.3, alpha=.85)
    ax.annotate('Treatment start', (0, 1), xycoords=('data', 'axes fraction'), xytext=(4, -4),
                textcoords='offset points', va='top', color='#efa343', fontsize=9)
    plotted = False
    if plate_id is not None:
        labeled = set()
        for (_, group, _), (x, y, gap) in sorted(tracks.items()):
            breaks = np.flatnonzero(np.diff(x) > gap) + 1
            for xs, ys in zip(np.split(x, breaks), np.split(y, breaks)):
                ax.plot(xs, ys, color=palette[group], alpha=0.8, lw=1.5, marker='.' if len(xs) == 1 else None,
                        label=group if group not in labeled else None)
                labeled.add(group)
                plotted = True
    elif tracks:
        grid = _change_grid(tracks)
        for group in groups:
            count, mean, low, high = _group_curve(tracks, group, grid, floor=None)
            if not np.isfinite(mean).any():
                continue
            ax.plot(grid, mean, marker='.' if np.isfinite(mean).sum() == 1 else None,
                    color=palette[group], label=group, linewidth=2)
            ax.fill_between(grid, low, high, where=count >= 3, color=palette[group], alpha=0.2)
            plotted = True
    if not plotted:
        ax.text(.5, .5, 'No usable measurements', transform=ax.transAxes, ha='center', color=_chart_foreground())
    _legend(ax)
    return fig


def change_curve_statistics(changes):
    groups = sorted({item['group'] for item in changes})
    for metric in GROWTH_METRICS:
        tracks = _change_tracks(changes, metric)
        if not tracks:
            continue
        grid = _change_grid(tracks)
        for group in groups:
            count, mean, low, high = _group_curve(tracks, group, grid, floor=None)
            for hour, n, average, lower, upper in zip(grid, count, mean, low, high):
                yield dict(metric=f'{metric}_change', group=group, hours_since_treatment=float(hour), n=int(n),
                           mean=float(average) if n else None,
                           ci95_lower=float(lower) if n >= 2 else None,
                           ci95_upper=float(upper) if n >= 2 else None)


def change_endpoint_statistics(changes):
    """Changes at 24, 48, 72 and 96 h after treatment, compared between groups (Tukey HSD)."""
    return _endpoint_statistics(lambda metric: _change_tracks(changes, metric),
                                sorted({item['group'] for item in changes}), 'hours_since_treatment')
