"""Analysis and chart helpers for the separate SPIRO v2 growth assays."""

import re

import numpy as np
from matplotlib.ticker import MaxNLocator

from spiro_charts import (GROWTH_METRICS, LATERAL_ROOT_COUNT, _change_grid, _chart_foreground, _endpoint_hours,
                          _endpoint_observations, _figure, _group_curve, _group_curve_records, _growth_measurement_excluded,
                          _legend, _seed_series, add_hover, group_colors, tukey_letters, value_text)
from spiro_growth import SHOOT_GREEN_RED, SHOOT_GREEN_BLUE, SHOOT_COLOUR_METRICS


ROOT_METRICS = {key: GROWTH_METRICS[key] for key in
                ('total_root_length_cm', 'root_length_cm', 'lateral_root_length_cm', 'adventitious_root_length_cm')}
ROOT_METRICS[LATERAL_ROOT_COUNT] = 'Lateral root count'
SHOOT_METRICS = {
    'shoot_area_um2': 'Total projected shoot area (µm²)',
    # Neutral names: a lower ratio can mean chlorosis, anthocyanins or senescence (see the Info tab).
    SHOOT_GREEN_RED: 'Green/red ratio',
    SHOOT_GREEN_BLUE: 'Green/blue ratio',
}
ROOT_TOTAL_COMPONENTS = {
    'root_length_cm': 'Primary roots',
    'lateral_root_length_cm': 'Lateral roots',
    'adventitious_root_length_cm': 'Adventitious roots',
}
# Mask colours: OKLCH lightness 0.76, chroma 0.13. All pairs stay distinguishable under protan and
# deutan vision (OKLab ΔE ≥ 11.9), stay apart from the interface green, and keep 4:1 contrast on agar.
ROOT_LAYERS = {'primary': ('Primary', '#59bbfb'), 'laterals': ('Lateral', '#dea645'),
               'adventitious': ('Adventitious', '#f48cae')}
SHOOT_LAYERS = {'shoot': ('Shoot outline', '#f48cae')}
GERMINATION = 'Since germination'
SELECTED_FRAME = 'Since selected frame'


def load_growth_normalization(saved, plates):
    """Restore a shared time reference, migrating older per-assay settings."""
    def valid(settings):
        return (isinstance(settings, (list, tuple)) and len(settings) == 2
                and settings[0] in (GERMINATION, SELECTED_FRAME)
                and type(settings[1]) is int and settings[1] >= 1)

    shared = saved.get('normalization')
    if isinstance(shared, dict):
        default = shared.get('default')
        overrides = shared.get('overrides', {})
        return (tuple(default) if valid(default) else None), {
            pid: tuple(value) for pid, value in overrides.items() if pid in plates and valid(value)
        }

    default, overrides = None, {}
    assays = saved.get('v2_assays', {})
    for key in ('root', 'shoot'):
        setup = assays.get(key, {})
        if not isinstance(setup, dict):
            continue
        modes, references = setup.get('modes', {}), setup.get('references', {})
        old_default = setup.get('normalization_default')
        baseline = old_default if valid(old_default) else (SELECTED_FRAME, 1)
        values = {pid: (modes.get(pid, baseline[0]), references.get(pid, baseline[1]))
                  for pid in dict.fromkeys((*modes, *references)) if pid in plates}
        values = {pid: value for pid, value in values.items() if valid(value)}
        if not valid(old_default):
            old_default = next(iter(values.values()), None)
        if old_default is None:
            continue
        if default is None:
            default = tuple(old_default)
        for pid, value in values.items():
            if 'normalization_default' in setup or value != tuple(old_default):
                overrides.setdefault(pid, value)
    return default, overrides


def selected_system_total(measurements, selected):
    """Sum measured components. An unresolved selected component makes the total unknown."""
    values = [measurements.get(key) for key in selected]
    if not values or any(value is None for value in values):
        return None
    return sum(values)


def track_identities(records):
    """Seedling numbers and frame numbers for chart hover labels, keyed like assay_tracks."""
    identities = {}
    for record in records:
        _, frames = identities.setdefault((record['plate_id'], record['seed_id']), (record['seed_number'], {}))
        if record['hours_from_reference'] is not None:
            frames[record['hours_from_reference']] = record['frame_number']
    return identities


def metric_name(label):
    """A metric label without its unit, for titles and file names: 'Total root length (cm)' -> 'Total root length'."""
    return re.sub(r' \((?:cm|mm|µm²|cm²|px)\)$', '', label)


def assay_chart(tracks, label, normalization, plate=None, groups=(), scope='', *,
                metric=None, identities=None, estimates=None, group=None, colors=None):
    """Individual seedlings of one plate (plate) or of one group on every plate (group), else group means.

    identities from track_identities() adds seedling and frame hover labels to seedling charts. colors
    (group -> colour) fixes the group colours and keeps groups in the order given, as Combined analysis does.
    """
    estimates = estimates or {}
    if colors is None:
        groups = sorted(set(groups) | {group for _, group, _ in tracks} | {group for _, group, _ in estimates})
    else:
        groups = [group for group in groups if group in colors]
    chosen = colors
    name = metric_name(label)
    discrete = metric == LATERAL_ROOT_COUNT
    seedlings = bool(plate) or group is not None
    if plate:
        title = f'{plate} · Individual seedlings'
        colors = group_colors(groups)

        def shown(pid, grp):
            return pid == plate

        def series(pid, grp):       # the line colour and legend entry
            return grp
    elif group is not None:
        title = f'{name} for {group} · Individual seedlings'
        colors = group_colors({pid for pid, grp, _ in (*tracks, *estimates) if grp == group})

        def shown(pid, grp):
            return grp == group

        def series(pid, grp):
            return pid
    elif discrete:
        title = f'{name} for all groups · Totals among seedlings with usable counts'
        label = 'Lateral roots per group'
        colors = chosen or group_colors(groups)
    else:
        title = f'{name} for all groups · Mean and 95% CI (band for n ≥ 3)'
        colors = chosen or group_colors(groups)
    if scope:
        title += f'\n{scope}'
    figure, ax = _figure(title, label, f'Hours {normalization.lower()}')
    if seedlings:
        labeled = set()
        for (pid, grp, sid), (x, y, gap) in sorted(tracks.items()):
            if not shown(pid, grp):
                continue
            key = series(pid, grp)
            who = grp if plate else f'{grp} · {pid}'
            measured = np.isfinite(y)
            if identities is not None:
                number, frames = identities.get((pid, sid), (sid, {}))
                add_hover(ax, x[measured], y[measured],
                          (f'{who} · seedling {number} · frame {frames.get(hour, "?")}\n'
                           f'{hour + 0:.1f} h · {label}: {value_text(value)}'
                           for hour, value in zip(x[measured], y[measured])))
            breaks = np.flatnonzero((np.diff(x) > gap) | ~measured[:-1] | ~measured[1:]) + 1
            for xs, ys in zip(np.split(x, breaks), np.split(y, breaks)):
                if not np.isfinite(ys[0]):
                    continue
                ax.plot(xs, ys, color=colors[key], label=key if key not in labeled else None,
                        marker='.' if len(xs) == 1 else None, linewidth=1.5,
                        drawstyle='steps-post' if discrete else 'default')
                labeled.add(key)
        labeled_estimates = False
        for key, (x, y, gap) in sorted(estimates.items()):
            pid, grp, _ = key
            if not shown(pid, grp):
                continue
            points = np.flatnonzero(np.isfinite(y))
            breaks = np.flatnonzero((np.diff(points) > 1) | (np.diff(x[points]) > gap)) + 1
            for indices in np.split(points, breaks):
                if not indices.size:
                    continue
                xs, ys = x[indices], y[indices]
                plot_x, plot_y = xs, ys
                if key in tracks:
                    measured_x, measured_y, _ = tracks[key]
                    previous = np.searchsorted(measured_x, xs[0]) - 1
                    if previous >= 0 and np.isfinite(measured_y[previous]) and xs[0] - measured_x[previous] <= gap:
                        plot_x, plot_y = np.r_[measured_x[previous], xs], np.r_[measured_y[previous], ys]
                ax.plot(plot_x, plot_y, '--', color=colors[series(pid, grp)], linewidth=1.5, marker='o',
                        markevery=range(len(plot_x) - len(xs), len(plot_x)), markersize=4, markerfacecolor='none',
                        label='Estimated crossing' if not labeled_estimates else None)
                add_hover(ax, xs, ys, (f'{grp if plate else f"{grp} · {pid}"} · {hour + 0:.1f} h\n'
                                       f'Estimated crossing · {label}: {value_text(value)}'
                                       for hour, value in zip(xs, ys)))
                labeled_estimates = True
    elif tracks:
        grid = _change_grid(tracks, discrete=discrete)
        for group in groups:
            count, mean, lower, upper = _group_curve(tracks, group, grid, discrete=discrete)
            if count.any():
                values = np.rint(count * mean) if discrete else mean
                ax.plot(grid, values, color=colors[group], label=group,
                        marker='.' if (count > 0).sum() == 1 or discrete else None,
                        drawstyle='steps-post' if discrete else 'default')
                if not discrete:
                    ax.fill_between(grid, lower, upper, where=count >= 3, color=colors[group], alpha=.2)
                shown = count > 0
                add_hover(ax, grid[shown], values[shown], (
                    f'{group} · {hour + 0:.1f} h\n'
                    + (f'{value:.0f} lateral roots in {n} seedlings' if discrete else
                       f'Mean {value_text(value)} (n = {n})'
                       + (f' · 95% CI {value_text(low)}–{value_text(high)}' if n >= 2 else ''))
                    for hour, value, n, low, high in zip(grid[shown], values[shown], count[shown],
                                                         lower[shown], upper[shown])))
    if not ax.lines:
        ax.text(.5, .5, 'No usable measurements', transform=ax.transAxes,
                ha='center', color=_chart_foreground())
    elif normalization == SELECTED_FRAME and ax.get_xlim()[0] < 0 < ax.get_xlim()[1]:
        ax.axvline(0, color='#787878', linewidth=1)
    ax.set_ylim(bottom=0)
    if discrete:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _legend(ax)
    return figure


def assay_tracks(records, metric):
    return _seed_series((r for r in records if r['hours_from_reference'] is not None),
                        lambda r: r[metric], lambda r: r['hours_from_reference'],
                        lambda r: (r['plate_id'], r['group'], r['seed_id']),
                        excluded=lambda r: _growth_measurement_excluded(r, metric)
                        or (metric in ROOT_METRICS and r.get('root_overlap') is True and r[metric] is None),
                        keep_missing=metric == LATERAL_ROOT_COUNT, daylight_only=metric in SHOOT_COLOUR_METRICS)


def assay_crossing_estimates(records, metric):
    if metric not in ROOT_TOTAL_COMPONENTS and metric != 'total_root_length_cm':
        return {}
    return _seed_series((r for r in records if r['hours_from_reference'] is not None),
                        lambda r: r.get(f'estimated_{metric}'), lambda r: r['hours_from_reference'],
                        lambda r: (r['plate_id'], r['group'], r['seed_id']),
                        excluded=lambda r: _growth_measurement_excluded(r, metric), keep_missing=True)


def assay_statistics(tracks, metric, groups=()):
    groups = sorted(set(groups) | {group for _, group, _ in tracks})
    return _group_curve_records(tracks, metric, groups), assay_endpoints(tracks, metric, groups)


def assay_endpoints(tracks, metric, groups):
    discrete = metric == LATERAL_ROOT_COUNT
    endpoints = []
    for hour in _endpoint_hours(tracks, discrete=discrete):
        values_by_group = {group: [] for group in groups}
        for (_, group, _), value in _endpoint_observations(tracks, hour, discrete=discrete):
            if group in values_by_group:
                values_by_group[group].append(value)
        samples = {group: np.asarray(values) for group, values in values_by_group.items()}
        if not any(values.size for values in samples.values()):
            continue
        letters = tukey_letters(samples)
        for group, values in samples.items():
            n = len(values)
            endpoints.append(dict(metric=metric, group=group, hours_from_reference=hour, n=n,
                                  mean=float(values.mean()) if n else None,
                                  std_dev=float(values.std(ddof=1)) if n >= 2 else None,
                                  tukey_hsd_cld=letters.get(group, '')))
    return endpoints
