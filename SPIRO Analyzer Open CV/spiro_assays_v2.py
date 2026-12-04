"""Analysis and chart helpers for the separate SPIRO v2 growth assays."""

import json
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from spiro_charts import (GROWTH_METRICS, LATERAL_ROOT_COUNT, _change_grid, _chart_foreground, _endpoint_hours,
                          _endpoint_observations, _figure, _group_curve, _group_curve_records, _growth_measurement_excluded,
                          _legend, _seed_series, add_hover, endpoint_figure, group_colors, tukey_letters,
                          value_text)
from spiro_growth import SHOOT_CHLOROSIS, SHOOT_CHLOROSIS_BLUE, SHOOT_CHLOROSIS_METRICS, _length_in_cm, _preview_outlines
from spiro_growth_debug import _write_png


ROOT_METRICS = {key: GROWTH_METRICS[key] for key in
                ('total_root_length_cm', 'root_length_cm', 'lateral_root_length_cm', 'adventitious_root_length_cm')}
ROOT_METRICS[LATERAL_ROOT_COUNT] = 'Lateral root count'
SHOOT_METRICS = {
    'shoot_area_um2': 'Total projected shoot area (µm²)',
    SHOOT_CHLOROSIS: 'Chlorosis (Normalize to R)',
    SHOOT_CHLOROSIS_BLUE: 'Chlorosis (Normalize to B)',
}
ROOT_TOTAL_COMPONENTS = {
    'root_length_cm': 'Primary roots',
    'lateral_root_length_cm': 'Lateral roots',
    'adventitious_root_length_cm': 'Adventitious roots',
}
SHOOT_TOTAL_COMPONENTS = {
    'cotyledon_area_um2': 'Cotyledons',
    'true_leaf_area_um2': 'True leaves',
    'petiole_area_um2': 'Petioles',
    'hypocotyl_area_um2': 'Hypocotyl',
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


def _blade_labels(mask, scale):
    """Partition thick leaf blades while leaving thin connecting tissue separate."""
    radius = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    core = radius >= max(2, .021 * scale)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < max(4, .00013 * scale ** 2):
            labels[labels == label] = 0
    if not labels.any():
        return labels
    distances, nearest = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    return np.where((mask > 0) & (distances <= max(2, .017 * scale)), labels[tuple(nearest)], 0)


def _shoot_paths(mask, blades, seed, scale):
    """Measure thin connected routes between the seed and resolved blade bases."""
    skeleton = skeletonize(mask > 0)
    y, x = np.where(skeleton)
    if len(x) < 3:
        return (), ()
    distance = np.hypot(x - seed[0], y - seed[1])
    start = int(distance.argmin())
    if distance[start] > .10 * scale or blades[y[start], x[start]]:
        return (), ()
    index = np.full((mask.shape[0] + 2, mask.shape[1] + 2), -1, np.int32)
    index[y + 1, x + 1] = np.arange(len(x))
    sources, targets, weights = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        adjacent = index[y + 1 + dy, x + 1 + dx]
        valid = adjacent >= 0
        if dx and dy:
            valid &= (index[y + 1 + dy, x + 1] < 0) & (index[y + 1, x + 1 + dx] < 0)
        sources.extend(np.flatnonzero(valid))
        targets.extend(adjacent[valid])
        weights.extend(np.full(valid.sum(), np.hypot(dx, dy)))
    graph = csr_matrix((weights, (sources, targets)), shape=(len(x), len(x)))
    distances, parents = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    paths = []
    node_labels = blades[y, x]
    for label in np.unique(blades[blades > 0]):
        nodes = np.flatnonzero((node_labels == label) & np.isfinite(distances))
        if not len(nodes):
            continue
        path = [int(nodes[np.argmin(distances[nodes])])]
        while path[-1] != start and parents[path[-1]] >= 0:
            path.append(int(parents[path[-1]]))
        if path[-1] == start and not np.any(node_labels[path[1:]]):
            paths.append(path[::-1])
    if len(paths) < 2:
        return (), ()
    junction = 0
    for nodes in zip(*paths):
        if len(set(nodes)) > 1:
            break
        junction += 1
    xy = np.column_stack((x, y))
    upper = xy[paths[0][:junction]]
    edges = set()
    petioles = []
    for path in paths:
        branch = []
        for a, b in zip(path[junction - 1:], path[junction:]):
            edge = (a, b)
            if edge in edges:
                continue
            if not branch:
                branch.append(a)
            branch.append(b)
            edges.add(edge)
        if branch:
            petioles.append(xy[branch])
    return petioles, [upper] if len(upper) >= 2 else ()


def _shoot_stem_areas(mask, blades, petioles, hypocotyl, scale):
    """Assign visible stem pixels to the nearest supported stem path once."""
    if not petioles and not hypocotyl:
        return None, None
    traces = np.zeros_like(mask)
    if petioles:
        cv2.polylines(traces, [p.astype(np.int32) for p in petioles], False, 1, 1)
    if hypocotyl:
        cv2.polylines(traces, [p.astype(np.int32) for p in hypocotyl], False, 2, 1)
    distance, nearest = ndimage.distance_transform_edt(traces == 0, return_indices=True)
    support = (mask > 0) & (blades == 0) & (distance <= max(2, .017 * scale))
    assigned = traces[tuple(nearest)][support]
    counts = np.bincount(assigned, minlength=3)
    area_per_pixel = (10000 / scale) ** 2
    return tuple(float(count * area_per_pixel) if count else None for count in counts[1:])


def selected_system_total(measurements, selected):
    """Sum measured components. An unresolved selected component makes the total unknown."""
    values = [measurements.get(key) for key in selected]
    if not values or any(value is None for value in values):
        return None
    return sum(values)


def shoot_parts(rows, overlays, seeds, display_shape, native_shape, scale, *, shoot_pixels=None):
    """Estimate visible shoot parts, leaving ambiguous blade identities unclassified.

    The first small, resolved pair can seed cotyledon identities. Later blades
    need that early observation before they can be labeled as true leaves.
    """
    sx, sy = native_shape[1] / display_shape[1], native_shape[0] / display_shape[0]
    positions = {s['id']: np.array([s['cx'] * sx, s['cy'] * sy]) for s in seeds}
    guides = {}
    masks, values = {}, {}
    for row in rows:
        sid = row.seed_id
        key = (row.frame_idx, sid)
        data = values[key] = dict.fromkeys(SHOOT_TOTAL_COMPONENTS)
        data.update(petiole_area_um2=None, hypocotyl_area_um2=None)
        data['shoot_parts_status'] = 'shoot_unavailable'
        overlay = overlays.get(row.frame_idx, {}).get(sid)
        if shoot_pixels is not None:
            if key not in shoot_pixels:
                continue
            (x, y), (height, width), packed = shoot_pixels[key]
            mask = np.unpackbits(packed, count=height*width).reshape(height, width)
            # Keep zero-valued border pixels for distance transforms.
            mask = np.pad(mask, 2)
            x, y = x-2, y-2
        else:
            if overlay is None or not overlay.shoot:
                continue
            outlines = [np.rint(c * (sx, sy)).astype(np.int32) for c in overlay.shoot]
            points = np.vstack(outlines)
            x, y = points.min(axis=0) - 2
            right, bottom = points.max(axis=0) + 3
            mask = np.zeros((bottom - y, right - x), np.uint8)
            for outline in outlines:
                cv2.fillPoly(mask, [outline - (x, y)], 1)
        blades = _blade_labels(mask, scale)
        labels = sorted(np.unique(blades[blades > 0]))
        coordinates = {label: np.argwhere(blades == label)[:, ::-1].mean(axis=0) + (x, y)
                       for label in labels}
        known = guides.get(sid, [])
        if not known and row.mode == 'day' and len(labels) == 2:
            near_seed = max(np.linalg.norm(center - positions[sid]) for center in coordinates.values())
            if near_seed <= .25 * scale and np.count_nonzero(mask) <= .075 * scale ** 2:
                known = list(coordinates.values())
                guides[sid] = known
        distances = sorted((float(np.linalg.norm(center - prior)), label, i)
                           for label, center in coordinates.items() for i, prior in enumerate(known))
        cotyledons, matched = set(), set()
        for distance, label, i in distances:
            if distance > .12 * scale or label in cotyledons or i in matched:
                continue
            cotyledons.add(label)
            matched.add(i)
            if row.mode == 'day':
                known[i] = coordinates[label]
        layer = masks[key] = {}
        if len(matched) == 2:
            cot = np.isin(blades, list(cotyledons))
            leaves = (blades > 0) & ~cot
            layer['cotyledons'] = _preview_outlines(cot, x, y, sx, sy)
            layer['true_leaves'] = _preview_outlines(leaves, x, y, sx, sy)
            pixel_area = (10000 / scale) ** 2
            data.update(cotyledon_area_um2=float(cot.sum() * pixel_area),
                        true_leaf_area_um2=float(leaves.sum() * pixel_area))
        petioles, hypocotyl = _shoot_paths(mask, blades, positions[sid] - (x, y), scale)
        data['petiole_area_um2'], data['hypocotyl_area_um2'] = _shoot_stem_areas(
            mask, blades, petioles, hypocotyl, scale)
        for name, paths, metric in (('petioles', petioles, 'petiole_length_cm'),
                                     ('hypocotyl', hypocotyl, 'hypocotyl_length_cm')):
            if paths:
                layer[name] = tuple(((path + (x, y)) / (sx, sy)).astype(np.float32) for path in paths)
                data[metric] = sum(_length_in_cm(path, scale) for path in paths)
        data['shoot_parts_status'] = 'estimated' if len(matched) == 2 else 'leaf_identity_unresolved'
    return values, masks


def append_shoot_parts(bundle, result_masks):
    """Add all shoot-part vectors and aligned indexed masks for sampled frames."""
    labels = {'cotyledons': 1, 'true_leaves': 2, 'petioles': 3, 'hypocotyl': 4}
    with ZipFile(bundle, 'a', ZIP_DEFLATED) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        output = {'labels': labels, 'coordinates': 'x, y in display pixels', 'plates': {}}
        for pid, masks in result_masks.items():
            spec = manifest['plates'][pid]
            view_w, view_h = spec['display_size']
            output['plates'][pid] = plate = {}
            for (frame, sid), layers in masks.items():
                item = plate[f'{frame+1}:{sid}'] = {
                    'geometry': {key: [path.tolist() for path in paths] for key, paths in layers.items()}}
                size = spec['frames'][str(frame)].get('image_size')
                if size is None or not layers:
                    continue
                width, height = size
                scale = (width/view_w, height/view_h)
                mask = np.zeros((height, width), np.uint8)
                for part, paths in layers.items():
                    shape = [np.rint(p * scale).astype(np.int32) for p in paths]
                    if part in ('cotyledons', 'true_leaves'):
                        for polygon in shape:
                            cv2.fillPoly(mask, [polygon], labels[part])
                    elif shape:
                        cv2.polylines(mask, shape, False, labels[part], 1)
                name = f'{pid}/frame_{frame+1:05d}_seed_{sid}_shoot_parts.png'
                _write_png(archive, name, mask)
                item['mask'] = name
        archive.writestr('shoot_parts_display_coordinates.json', json.dumps(output, separators=(',', ':')))


def track_identities(records):
    """Seedling numbers and frame numbers for chart hover labels, keyed like assay_tracks."""
    identities = {}
    for record in records:
        _, frames = identities.setdefault((record['plate_id'], record['seed_id']), (record['seed_number'], {}))
        if record['hours_from_reference'] is not None:
            frames[record['hours_from_reference']] = record['frame_number']
    return identities


def assay_chart(tracks, label, normalization, plate=None, groups=(), scope='', *, metric=None, identities=None):
    """identities from track_identities() adds seedling and frame hover labels to plate charts."""
    groups = sorted(set(groups) | {group for _, group, _ in tracks})
    colors = group_colors(groups)
    title = f'{plate} · Individual seedlings' if plate else 'All groups · Mean and 95% CI (band for n ≥ 3)'
    discrete = metric == LATERAL_ROOT_COUNT
    if discrete and not plate:
        title = 'All groups · Totals among seedlings with usable counts'
        label = 'Lateral roots per group'
    if scope:
        title += f'\n{scope}'
    figure, ax = _figure(title, label, f'Hours {normalization.lower()}')
    if plate:
        labeled = set()
        for (pid, group, sid), (x, y, gap) in sorted(tracks.items()):
            if pid != plate:
                continue
            measured = np.isfinite(y)
            if identities is not None:
                number, frames = identities.get((pid, sid), (sid, {}))
                add_hover(ax, x[measured], y[measured],
                          (f'{group} · seedling {number} · frame {frames.get(hour, "?")}\n'
                           f'{hour + 0:.1f} h · {label}: {value_text(value)}'
                           for hour, value in zip(x[measured], y[measured])))
            breaks = np.flatnonzero((np.diff(x) > gap) | ~measured[:-1] | ~measured[1:]) + 1
            for xs, ys in zip(np.split(x, breaks), np.split(y, breaks)):
                if not np.isfinite(ys[0]):
                    continue
                ax.plot(xs, ys, color=colors[group], label=group if group not in labeled else None,
                        marker='.' if len(xs) == 1 else None, linewidth=1.5,
                        drawstyle='steps-post' if discrete else 'default')
                labeled.add(group)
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
                        excluded=lambda r: _growth_measurement_excluded(r, metric),
                        keep_missing=metric == LATERAL_ROOT_COUNT, daylight_only=metric in SHOOT_CHLOROSIS_METRICS)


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
