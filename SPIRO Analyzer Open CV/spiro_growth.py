"""Seed-connected root and shoot measurements on full-resolution plate frames."""

from dataclasses import dataclass
from typing import NamedTuple, Optional

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize
from skimage.restoration import rolling_ball


SHOOT_GREEN_RED = 'shoot_green_red_ratio'
SHOOT_GREEN_BLUE = 'shoot_green_blue_ratio'
SHOOT_COLOUR_METRICS = (SHOOT_GREEN_RED, SHOOT_GREEN_BLUE)


@dataclass
class GrowthMeasurement:
    plate_id: str
    group: str
    seed_id: int
    group_num: int
    frame_idx: int
    germination_frame_idx: int
    elapsed_h: float
    hours_since_germination: float
    mode: str
    root_length_cm: Optional[float] = None
    shoot_area_um2: Optional[float] = None
    root_status: str = 'no_seed_connected_mask'
    shoot_status: str = 'no_seed_connected_mask'
    lateral_root_length_cm: Optional[float] = None
    total_root_length_cm: Optional[float] = None
    unconfirmed_primary_cm: Optional[float] = None
    unconfirmed_lateral_cm: Optional[float] = None
    root_quality: str = ''
    unconfirmed_adventitious_cm: Optional[float] = None
    adventitious_root_length_cm: Optional[float] = None
    lateral_root_count: Optional[int] = None
    shoot_green_red_ratio: Optional[float] = None
    shoot_green_blue_ratio: Optional[float] = None
    root_overlap: bool = False
    estimated_root_length_cm: Optional[float] = None
    estimated_lateral_root_length_cm: Optional[float] = None
    estimated_adventitious_root_length_cm: Optional[float] = None
    visible_lateral_root_count: Optional[int] = None
    hidden_lateral_root_count: Optional[int] = None


class GrowthOverlay(NamedTuple):
    seed: list[np.ndarray]
    primary: np.ndarray
    shoot: list[np.ndarray]
    laterals: tuple[np.ndarray, ...] = ()
    adventitious: tuple[np.ndarray, ...] = ()


@dataclass
class _RootTrace:
    kind: str
    points: np.ndarray
    last_frame: int
    sightings: int = 1


# sensitivity and green_sensitivity are in [-1, 1]; positive values accept
# fainter tissue. min_speck_px removes isolated objects smaller than this area,
# in preview pixels (0 keeps everything).
GROWTH_SEGMENTATION_DEFAULTS = {'sensitivity': 0.0, 'green_sensitivity': 0.0, 'min_speck_px': 0}
LOCAL_MEDIAN = 'Local median'
ROLLING_BALL = 'Rolling ball'
# growth_constraints applies time-lapse rules after tracking: roots do not
# shrink, and lateral or adventitious roots traced in fewer than
# min_side_root_frames frames are removed. False reports every frame as
# segmented on its own.
ROOT_SEGMENTATION_DEFAULTS = {**GROWTH_SEGMENTATION_DEFAULTS, 'root_edge_smoothing': 0.0, 'background_scale': 1.0,
                              'background_method': LOCAL_MEDIAN, 'rolling_ball_radius_px': 64,
                              'growth_constraints': True, 'min_side_root_frames': 5,
                              # Roots grow at the tip: only the tip zone and the crown zone (which the
                              # shoot can push from the agar) may change between frames.
                              'tip_zone_mm': 2.0, 'crown_zone_mm': 3.0, 'max_growth_mm_h': 0.5}
# Allowed decrease (cm, fraction of the fitted length) before a root length is
# treated as inconsistent with growth. Covers small day/night differences.
ROOT_GROWTH_TOLERANCES = (('root_length_cm', 'unconfirmed_primary_cm', .10, .10),
                          ('lateral_root_length_cm', 'unconfirmed_lateral_cm', .15, .15),
                          ('adventitious_root_length_cm', 'unconfirmed_adventitious_cm', .15, .15))
# Path cost multipliers relative to the previous primary trace: skeleton that
# leaves it, and the part of it not connected in the current frame.
OFF_GUIDE_COST = 3.0
HIDDEN_GUIDE_COST = 1.5


def _foreground(image, mode, native_scale, settings=None):
    """Local intensity residual on a scale larger than a root or a young leaf."""
    settings = {**ROOT_SEGMENTATION_DEFAULTS, **(settings or {})}
    factor = 2.0 ** (-0.5 * float(settings['sensitivity']))
    shift = round(3 * float(settings['green_sensitivity']))
    green = image[:, :, 1]
    light = green if mode == 'night' else cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    h, w = light.shape
    reduced = cv2.resize(light, (max(1, round(w / 4)), max(1, round(h / 4))),
                         interpolation=cv2.INTER_AREA)
    if settings['background_method'] == ROLLING_BALL:
        reduced_radius = max(1, round(float(settings['rolling_ball_radius_px']) * reduced.shape[1] / w))
        background = rolling_ball(reduced, radius=reduced_radius)
    else:
        window = max(7, round(7.5 * native_scale * float(settings['background_scale']))) | 1
        background = cv2.medianBlur(reduced, window)
    background = cv2.resize(background, (light.shape[1], light.shape[0]), interpolation=cv2.INTER_LINEAR)
    delta = cv2.subtract(cv2.GaussianBlur(light, (3, 3), .6), background)
    central = delta[h // 7:6 * h // 7:7, w // 7:6 * w // 7:7]
    noise = float(np.percentile(central, 85)) if central.size else 0
    threshold = max(4 if mode == 'night' else 6, noise + 2) * factor
    foreground = delta >= threshold
    colored = None
    if mode == 'day':
        blue, green, red = [channel.astype(np.int16) for channel in cv2.split(image)]
        strong = (green - red >= 3 - shift) & (green - blue >= 9 - shift) & (delta >= 3)
        weak = (green - red >= -4 - shift) & (green - blue >= 6 - shift)
        pale = (green - red >= -18 - shift) & (green - blue >= 8 - shift) & (delta >= 3)
        colored = (strong, weak, pale)
        foreground |= strong
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    foreground = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    min_area = float(settings['min_speck_px']) * native_scale ** 2
    if min_area > 0:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
        small = stats[:, cv2.CC_STAT_AREA] < min_area
        small[0] = False
        if small.any():
            foreground[small[labels]] = 0
    return foreground, colored, delta, threshold


def _seed_template(seed, series, onset, sx, sy, shape):
    center = np.rint((seed['cx'] * sx, seed['cy'] * sy)).astype(int)
    contours = [np.asarray(getattr(m, 'contour_disp', [])) for m in series
                if m.frame_idx < onset and not m.excluded and getattr(m, 'contour_disp', None)][:7]
    native_contours = [np.rint(c * (sx, sy)).astype(np.int32) for c in contours]
    radius = max(4, round(seed.get('diameter_px', 5) * max(sx, sy) / 2))
    bounds = np.vstack(native_contours + [center - radius, center + radius])
    lo = np.maximum(0, bounds.min(axis=0) - 4)
    hi = np.minimum(shape[::-1], bounds.max(axis=0) + 5)
    mask = np.zeros(tuple(np.maximum(0, (hi - lo)[::-1])), np.uint8)
    if not mask.size:
        return (int(lo[0]), int(lo[1])), mask.astype(bool), mask.astype(bool)
    if native_contours:
        votes = np.zeros_like(mask)
        for contour in native_contours:
            outline = cv2.drawContours(np.zeros_like(mask), [contour - lo], -1, 1, cv2.FILLED)
            votes += outline
        mask = (votes >= (len(native_contours) + 1) // 2).astype(np.uint8)
    else:
        cv2.circle(mask, tuple(center - lo), radius, 1, cv2.FILLED)
    # Include the observed seed and stable attached material, with a small
    # registration margin. A separate, wider mask is used to find the plant.
    exclusion = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
    anchor = cv2.dilate(mask, np.ones((7, 7), np.uint8)).astype(bool)
    return (int(lo[0]), int(lo[1])), exclusion, anchor


def _primary_root_path(root, seed, center, attach_distance, previous_root=None, keep_primary=True):
    """Return the seed-to-tip centerline."""
    return _root_paths(root, seed, center, attach_distance, previous_root, keep_primary=keep_primary)[0]


def _root_paths(root, seed, center, attach_distance, previous_root=None, *,
                min_branch_length=None, min_branch_radius=0, adventitious=None, keep_primary=True):
    """Keep the primary path and substantial branches that join its rooted graph."""
    skeleton = skeletonize(root)
    points = np.argwhere(skeleton)
    if len(points) < 2:
        return points[:, ::-1], ()

    y, x = points.T
    _, components = cv2.connectedComponents(skeleton.astype(np.uint8))
    radius = cv2.distanceTransform(root.astype(np.uint8), cv2.DIST_L2, 5)[y, x]
    distance_to_seed = (cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 5)[y, x]
                        if seed.any() else np.hypot(x - center[0], y - center[1]))
    eligible = distance_to_seed <= attach_distance
    if previous_root is not None and len(previous_root) >= 2:
        # The root can remain visible when cotyledons cover its original base.
        # Use the old path to identify plausible components, then still place
        # each component's start at its closest approach to the original seed.
        proximal = np.rint(previous_root[:max(12, len(previous_root) // 5)]).astype(np.int32)
        hint = np.ones(root.shape, np.uint8)
        cv2.polylines(hint, [proximal], False, 0, 1)
        if not hint.all():
            hint_distance = cv2.distanceTransform(hint, cv2.DIST_L2, 5)[y, x]
            eligible |= hint_distance <= attach_distance * 2 / 3
    component_ids = components[y, x]
    allowed = np.unique(component_ids[eligible])
    nearby = np.flatnonzero(np.isin(component_ids, allowed))
    if not nearby.size:
        return points[:0, ::-1], ()
    nearby = nearby[np.lexsort((-radius[nearby], distance_to_seed[nearby]))]
    _, first = np.unique(component_ids[nearby], return_index=True)
    sources = nearby[first]

    indices = np.full((root.shape[0] + 2, root.shape[1] + 2), -1, dtype=np.int32)
    py, px = y + 1, x + 1
    nodes = np.arange(len(points))
    indices[py, px] = nodes
    starts, ends, weights = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        neighbor = indices[py + dy, px + dx]
        valid = neighbor >= 0
        if dy and dx:
            # Orthogonal links already connect these corners.
            valid &= (indices[py + dy, px] < 0) & (indices[py, px + dx] < 0)
        starts.append(nodes[valid])
        ends.append(neighbor[valid])
        weights.append(np.full(valid.sum(), np.hypot(dx, dy)))
    starts, ends, weights = np.concatenate(starts), np.concatenate(ends), np.concatenate(weights)
    graph = csr_matrix((weights, (starts, ends)), shape=(len(points), len(points)))
    distance, predecessor, _ = dijkstra(graph, directed=False, indices=sources,
                                       min_only=True, return_predecessors=True)
    reached = np.flatnonzero(np.isfinite(distance))
    body_radius = max(1.0, float(np.percentile(radius[reached], 70)))
    score = np.zeros(len(points))
    guided_support = np.zeros(len(points))
    on_guide = None
    if previous_root is not None and len(previous_root) >= max(5, attach_distance):
        hint = np.ones(root.shape, np.uint8)
        cv2.polylines(hint, [np.rint(previous_root).astype(np.int32)], False, 0, 1)
        on_guide = cv2.distanceTransform(hint, cv2.DIST_L2, 5)[y, x] <= max(2, .6 * attach_distance)
    for node in reached[np.argsort(distance[reached])]:
        parent = predecessor[node]
        if parent >= 0:
            step = distance[node] - distance[parent]
            support = .55 + .45 * min(1.0, radius[node] / body_radius)
            score[node] = score[parent] + step * support
            if on_guide is not None:
                guided_support[node] = guided_support[parent] + step * on_guide[node]

    # SPIRO plates stand upright: the primary root grows down from the seed, while the
    # hypocotyl and cotyledons extend up or sideways. Favour tips that are far along the
    # skeleton and low on the plate.
    reach = np.full(len(points), -np.inf)
    reach[reached] = score[reached] + (y[reached] - center[1])
    tip = int(np.argmax(reach))
    best_support = guided_support.max()
    if best_support >= attach_distance:
        # A short spur near the old tip can add overlap without belonging to
        # the continuing axis. Allow local disagreement at that fork while
        # requiring the path to follow the established part of the root.
        slack = np.clip(.07 * best_support, .25 * attach_distance, 2 * attach_distance)
        following = reached[guided_support[reached] >= best_support - slack]
        tip = int(following[np.argmax(reach[following])])
    separate_axes = []
    if adventitious is not None and min_branch_length is not None and len(sources) > 1:
        # A separate axis must have its own crown attachment. A branch that
        # joins farther down an existing axis remains a lateral.
        for source in sources:
            if distance_to_seed[source] > attach_distance:
                continue
            members = reached[component_ids[reached] == component_ids[source]]
            branch_tip = members[np.argmax(score[members])]
            branch = [branch_tip]
            while predecessor[branch[-1]] >= 0:
                branch.append(predecessor[branch[-1]])
            if (distance[branch_tip] >= 2 * min_branch_length
                    and np.mean(radius[branch] >= min_branch_radius) >= .5):
                separate_axes.append((branch_tip, branch, points[branch[::-1], ::-1]))
    if score[tip] <= 0:
        return points[:0, ::-1], ()
    # The root starts where the skeleton, followed back from the tip, first meets the
    # seed, not at an arbitrary point beside it: this keeps the trace from running around
    # the seed coat or up the hypocotyl before turning down the root.
    path = None
    if keep_primary and on_guide is not None and on_guide.any():
        # Keep the established axis: leaving the earlier trace costs more,
        # so a neighbouring root bridged to the primary cannot take over its
        # base. If the old base is not connected in this frame, the root may
        # start on the earlier trace instead, and the unseen part is carried
        # over from it (a root does not disappear unless it is covered).
        cost = np.where(on_guide[starts] & on_guide[ends], 1.0, OFF_GUIDE_COST)
        guided_graph = csr_matrix((weights * cost, (starts, ends)), shape=graph.shape)
        from_tip, toward_tip = dijkstra(guided_graph, directed=False, indices=tip, return_predecessors=True)
        guide = np.asarray(previous_root, dtype=float)
        guide_arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))))
        candidates = np.flatnonzero(on_guide & np.isfinite(from_tip) & (distance_to_seed > attach_distance))
        seed_nodes = np.flatnonzero((distance_to_seed <= attach_distance) & np.isfinite(from_tip))
        if candidates.size and seed_nodes.size:
            _, nearest = cKDTree(guide).query(points[candidates, ::-1])
            unseen = from_tip[candidates] + HIDDEN_GUIDE_COST * guide_arc[nearest]
            best = int(np.argmin(unseen))
            if unseen[best] + attach_distance < from_tip[seed_nodes].min():
                path = [int(candidates[best])]
                while path[-1] != tip and toward_tip[path[-1]] >= 0:
                    path.append(toward_tip[path[-1]])
                hidden = np.rint(guide[:nearest[best]]).astype(points.dtype)
                base = path[0]
                primary = np.vstack((hidden, points[path, ::-1]))
    else:
        from_tip, toward_tip = dijkstra(graph, directed=False, indices=tip, return_predecessors=True)
    if path is None:
        near_seed = np.flatnonzero((distance_to_seed <= attach_distance) & np.isfinite(from_tip))
        connected = np.flatnonzero(np.isfinite(from_tip))
        if not near_seed.size and (eligible & np.isfinite(from_tip)).any():
            # The base is hidden (e.g. under cotyledons) and only the earlier trace marks the
            # root: start at its point nearest the seed, not part way down the root.
            base = int(connected[np.lexsort((from_tip[connected], distance_to_seed[connected]))[0]])
        elif near_seed.size:
            entry = near_seed[np.argmin(from_tip[near_seed])]
            # Then continue to the seed edge itself, without going around it.
            close = near_seed[from_tip[near_seed] <= from_tip[entry] + 1.5 * attach_distance]
            touching = close[distance_to_seed[close] <= distance_to_seed[close].min() + 1]
            base = int(touching[np.argmin(from_tip[touching])])
        else:
            base = int(sources[np.argmin(np.where(np.isfinite(from_tip[sources]), from_tip[sources], np.inf))])
        path = [base]
        while path[-1] != tip and toward_tip[path[-1]] >= 0:
            path.append(toward_tip[path[-1]])
        primary = points[path, ::-1]
    if min_branch_length is None:
        return primary, ()

    # Branches are measured from the root base, so tissue that joins there (the
    # hypocotyl, cotyledons or the seed coat rim) cannot count as a lateral root.
    distance, predecessor = dijkstra(graph, directed=False, indices=base, return_predecessors=True)
    reached = np.flatnonzero(np.isfinite(distance))
    parent_nodes = predecessor[predecessor >= 0]
    terminals = reached[np.bincount(parent_nodes, minlength=len(points))[reached] == 0]
    retained = set(path)
    if adventitious is not None:
        crown_radius = 3 * attach_distance
        moved_crown = np.linalg.norm(primary[0] - center) > crown_radius
        for other_tip, nodes, axis in separate_axes:
            if (component_ids[other_tip] != component_ids[tip]
                    and (not moved_crown or np.linalg.norm(axis[0] - primary[0]) <= crown_radius)):
                adventitious.append(axis)
                retained.update(nodes)
    laterals = []
    for terminal in terminals[np.argsort(-distance[terminals])]:
        if terminal in retained:
            continue
        branch = [terminal]
        while branch[-1] not in retained and predecessor[branch[-1]] >= 0:
            branch.append(predecessor[branch[-1]])
        join = branch[-1]
        if join not in retained or distance[join] < min_branch_length / 2:
            continue
        length = distance[terminal] - distance[join]
        if length < min_branch_length or np.mean(radius[branch[:-1]] >= min_branch_radius) < .45:
            continue
        if distance_to_seed[terminal] <= 2 * attach_distance:
            # A branch running back to the seed is hypocotyl or seed coat, not a lateral root.
            continue
        laterals.append(points[branch[::-1], ::-1])
        retained.update(branch)
    return primary, tuple(laterals)


def _length_in_cm(path, scale):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() / scale)


def _trace_overlap(short, long, tolerance):
    """Score coincident, similarly oriented centerlines in display coordinates."""
    if len(short.data) > len(long.data):
        short, long = long, short
    if np.any(short.mins > long.maxes + tolerance) or np.any(long.mins > short.maxes + tolerance):
        return 0.0
    distances, positions = long.query(short.data)
    matched = distances <= tolerance
    coverage = np.mean(matched)
    if coverage < .72:
        return 0.0
    order = positions[matched]
    span = min(3, max(1, len(order) // 4))
    if abs(order[-span:].mean() - order[:span].mean()) < max(1, .30 * len(order)):
        return 0.0
    # A crossing may hit a few pixels. An established trace needs agreement
    # along most of its shorter path and should prefer the closer match.
    return float(coverage * (1 - .35 * np.mean(distances[matched]) / tolerance))


def _orient_like(path, reference):
    """Order a path from base to tip as its established trace is ordered.

    A skeleton piece has two ends, and the order of a traced path depends on
    the class it was given in that frame (a lateral runs from its junction).
    Biologically the base stays in place and the tip extends, so the end of
    the new path that lies at the established base is its base.
    Returns (path, reversed).
    """
    if len(path) < 2 or len(reference) < 2:
        return path, False
    base, tip = np.asarray(reference[0], float), np.asarray(reference[-1], float)
    first, last = np.asarray(path[0], float), np.asarray(path[-1], float)
    kept = np.linalg.norm(first - base) + np.linalg.norm(last - tip)
    flipped = np.linalg.norm(last - base) + np.linalg.norm(first - tip)
    return (path[::-1], True) if flipped < kept else (path, False)


def _preserve_root_types(rows, masks, pixel_scales, px_per_cm, identities=None):
    """Associate observed axes with their previously resolved root classes.

    identities, if given, maps (frame_idx, seed_id) to tracked primary,
    lateral and adventitious axes in overlay order.
    """
    histories = {}
    for row in rows:
        overlay = masks.get(row.frame_idx, {}).get(row.seed_id)
        if overlay is None or row.root_length_cm is None:
            continue
        candidates = ([('primary', overlay.primary)] +
                      [('lateral', branch) for branch in overlay.laterals] +
                      [('adventitious', axis) for axis in overlay.adventitious])
        history = histories.setdefault(row.seed_id, [])
        # Keep established paths across missed frames. Drop isolated stale
        # traces so a one-frame artifact cannot claim a later root.
        history[:] = [trace for trace in history
                      if trace.sightings >= 2 or row.frame_idx - trace.last_frame <= 2]
        old_trees = [cKDTree(trace.points) for trace in history]
        new_trees = [cKDTree(points) for _, points in candidates]
        scores = np.zeros((len(history), len(candidates)))
        primary_fragments = set()
        for i, (trace, prior) in enumerate(zip(history, old_trees)):
            for j, ((kind, _), observed) in enumerate(zip(candidates, new_trees)):
                overlap = _trace_overlap(prior, observed, tolerance=1.8)
                crosses_primary = (trace.kind == 'primary') != (kind == 'primary')
                comparable_length = min(len(prior.data), len(observed.data)) >= .65 * max(
                    len(prior.data), len(observed.data))
                if not crosses_primary or (trace.sightings >= 2 and overlap >= .85 and comparable_length):
                    scores[i, j] = overlap
                elif (trace.kind == 'primary' and kind != 'primary' and trace.sightings >= 2
                      and overlap >= .85 and len(observed.data) < .65 * len(prior.data)):
                    primary_fragments.add(j)
        matches = {}
        available = list(range(len(candidates)))
        # Match the most recent observations first. Older traces can bridge a
        # dropout but cannot take over a branch that is still being followed.
        for seen in sorted({trace.last_frame for trace in history}, reverse=True):
            if not available:
                break
            recent = [i for i, trace in enumerate(history) if trace.last_frame == seen]
            old_indices, new_indices = linear_sum_assignment(scores[np.ix_(recent, available)], maximize=True)
            for i, j in zip(old_indices, new_indices):
                previous_i, current_j = recent[i], available[j]
                if scores[previous_i, current_j] > 0:
                    matches[current_j] = history[previous_i]
            available = [j for j in available if j not in matches]
        primary_matched = any(trace.kind == 'primary' for trace in matches.values())
        classified = {'primary': [], 'lateral': [], 'adventitious': []}
        axis_traces = {'primary': [], 'lateral': [], 'adventitious': []}
        changed = False
        for j, (kind, points) in enumerate(candidates):
            trace = matches.get(j)
            if trace is None:
                if j in primary_fragments or (kind == 'primary' and primary_matched):
                    # A detached piece of a known axis is no evidence for a new root.
                    changed = True
                    continue
                if kind == 'primary':
                    history[:] = [older for older in history if older.kind != 'primary']
                trace = _RootTrace(kind, points, row.frame_idx)
                history.append(trace)
            else:
                points, flipped = _orient_like(points, trace.points)
                trace.points = points
                trace.last_frame = row.frame_idx
                trace.sightings += 1
                changed |= kind != trace.kind or flipped
                kind = trace.kind
            classified[kind].append(points)
            axis_traces[kind].append(trace)
        if identities is not None:
            identities[row.frame_idx, row.seed_id] = axis_traces
        if not changed:
            continue
        primary = classified['primary'][0] if classified['primary'] else overlay.primary[:0]
        laterals = tuple(classified['lateral'])
        adventitious = tuple(classified['adventitious'])
        masks[row.frame_idx][row.seed_id] = overlay._replace(primary=primary, laterals=laterals,
                                                            adventitious=adventitious)
        pixel_scale = pixel_scales[row.frame_idx]
        if len(primary):
            row.root_length_cm = _length_in_cm(primary * pixel_scale, px_per_cm)
        else:
            row.root_length_cm = None
            row.root_status = 'primary_not_resolved'
        if row.lateral_root_length_cm is not None:
            row.lateral_root_length_cm = sum(_length_in_cm(p * pixel_scale, px_per_cm) for p in laterals)
        if row.adventitious_root_length_cm is not None:
            row.adventitious_root_length_cm = sum(_length_in_cm(p * pixel_scale, px_per_cm) for p in adventitious)
        lengths = (row.root_length_cm, row.lateral_root_length_cm, row.adventitious_root_length_cm)
        row.total_root_length_cm = sum(lengths) if all(length is not None for length in lengths) else None


def _smooth_root_edges(root, sigma):
    """Trim rough edges while protecting centerlines and thin root tissue."""
    if sigma <= 0 or not root.any():
        return root
    weights = cv2.GaussianBlur(root.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    skeleton = skeletonize(root)
    distance = cv2.distanceTransform(root.astype(np.uint8), cv2.DIST_L2, 5)
    radius = max(1, round(sigma))
    thin = skeleton & (distance <= radius + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    protected = cv2.dilate(thin.astype(np.uint8), kernel).astype(bool)
    return root & ((weights >= .5) | skeleton | protected)


def _measure_root_paths(root, seed, center, previous_root, sx, sy, scale, smoothing, keep_primary=True):
    native_scale = max(sx, sy)
    root = _smooth_root_edges(root, smoothing * native_scale)
    adventitious = []
    primary, laterals = _root_paths(
        root, seed, center, max(5, 2.5 * native_scale), previous_root,
        min_branch_length=max(5.5 * native_scale, .06 * scale),
        min_branch_radius=max(1.25, .4 * native_scale), adventitious=adventitious, keep_primary=keep_primary)
    return primary, laterals, adventitious, root


def _preview_outlines(mask, x, y, sx, sy):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [((c[:, 0] + (x, y)) / (sx, sy)).astype(np.float32)
            for c in contours if len(c) >= 3]


def _root_path_pixels(region, overlay, sx, sy):
    x, y, candidate = region
    skeleton = skeletonize(candidate)
    # Assign segmented pixels to the closest skeleton pixel, then keep the
    # territory of traced roots. This also discards rejected attached spurs.
    _, nearest = cv2.distanceTransformWithLabels((~skeleton).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
    keep = np.zeros(nearest.max() + 1, dtype=bool)
    for path in (overlay.primary, *overlay.laterals, *overlay.adventitious):
        px, py = np.rint(path * (sx, sy) - (x, y)).astype(int).T
        keep[nearest[py, px]] = True
    root = candidate & keep[nearest]
    if overlay.shoot:
        shoot = np.zeros(root.shape, np.uint8)
        outlines = [np.rint(c * (sx, sy) - (x, y)).astype(np.int32) for c in overlay.shoot]
        cv2.fillPoly(shoot, outlines, 1)
        root &= shoot == 0
    return x, y, root


def _pack_root_candidate(region):
    x, y, mask = region
    return x, y, mask.shape, np.packbits(mask)


def traced_root_pixels(candidate, overlay, sx, sy):
    """Recover the measured root footprint from a packed tracking candidate."""
    x, y, shape, packed = candidate
    mask = np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool)
    return _root_path_pixels((x, y, mask), overlay, sx, sy)


def _exclude_seed(mask, x, y, template):
    px, py = template[0]
    seed = template[1]
    left, top = max(x, px), max(y, py)
    right = min(x + mask.shape[1], px + seed.shape[1])
    bottom = min(y + mask.shape[0], py + seed.shape[0])
    if left < right and top < bottom:
        mask[top-y:bottom-y, left-x:right-x] &= ~seed[top-py:bottom-py, left-px:right-px]


def _pale_shoot(pale, center, outline, template, sx, sy, scale):
    """Include thick pale leaf tissue near the seed or a resolved green shoot."""
    growth_radius = max(6, round(.35 * scale))
    origin = np.rint(center).astype(np.int32)
    parts = [np.rint(c * (sx, sy)).astype(np.int32) for c in outline]
    points = np.vstack([origin - growth_radius, origin + growth_radius, *parts])
    margin = max(3, round(.055 * scale))
    x, y = np.maximum(0, points.min(axis=0) - margin)
    right, bottom = np.minimum(pale.shape[::-1], points.max(axis=0) + margin + 1)
    candidate = pale[y:bottom, x:right].copy()
    if not candidate.size:
        return None
    _exclude_seed(candidate, x, y, template)
    known = np.zeros(candidate.shape, np.uint8)
    if parts:
        cv2.fillPoly(known, [p - (x, y) for p in parts], 1)
    near_crown = cv2.circle(np.zeros_like(known), tuple(origin - (x, y)),
                           max(5, round(.11 * scale)), 1, cv2.FILLED).astype(bool)
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE,
                                np.ones((3, 3), np.uint8))
    core = cv2.distanceTransform(candidate, cv2.DIST_L2, 5) >= max(2.5, .85 * max(sx, sy))
    if not core.any():
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    nearby = near_crown | cv2.dilate(known, kernel).astype(bool)
    _, labels = cv2.connectedComponents(core.astype(np.uint8))
    touching = np.unique(labels[core & nearby])
    if not touching.size:
        return None
    supported = np.isin(labels, touching).astype(np.uint8)
    expanded = cv2.dilate(supported, kernel).astype(bool) & candidate.astype(bool)
    _exclude_seed(expanded, x, y, template)
    visible = expanded | known.astype(bool)
    contours = _preview_outlines(visible, x, y, sx, sy)
    return (contours, float(visible.sum() * (10_000 / scale) ** 2), (x, y, visible)) if contours else None


def _guided_shoot(delta, colored, prior, template, threshold, sx, sy, scale):
    """Locate a known shoot from the current pixels even when roots touch."""
    outlines = [np.rint(c * (sx, sy)).astype(np.int32) for c in prior]
    points = np.vstack(outlines)
    padding = max(3, round(2 * max(sx, sy)))
    x, y = np.maximum(0, points.min(axis=0) - padding)
    right, bottom = np.minimum(delta.shape[::-1], points.max(axis=0) + padding + 1)
    patch = delta[y:bottom, x:right]
    if not patch.size:
        return None
    predicted = cv2.fillPoly(np.zeros(patch.shape, np.uint8), [p - (x, y) for p in outlines], 1)
    estimate = patch >= max(2, threshold - 1)
    if colored is not None:
        estimate &= colored[2][y:bottom, x:right]
    _exclude_seed(estimate, x, y, template)
    tx, ty, tw, th = cv2.boundingRect(predicted)
    if not tw or not th:
        return None
    target = predicted[ty:ty+th, tx:tx+tw]
    overlap = cv2.matchTemplate(estimate.astype(np.uint8), target, cv2.TM_CCORR)
    yy, xx = np.indices(overlap.shape)
    score = overlap - .025 * target.sum() * np.hypot(xx - tx, yy - ty) / padding
    best_y, best_x = np.unravel_index(score.argmax(), score.shape)
    if overlap[best_y, best_x] < max(8, .35 * target.sum()):
        return None
    shifted = np.zeros_like(predicted)
    shifted[best_y:best_y+th, best_x:best_x+tw] = target
    size = max(3, round(max(sx, sy))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    band = cv2.dilate(shifted, kernel).astype(bool)
    visible = cv2.morphologyEx((estimate & band).astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool) & band
    contours = _preview_outlines(visible, x, y, sx, sy)
    return (contours, float(visible.sum() * (10_000 / scale) ** 2), (x, y, visible)) if contours else None


def _ridge_contrast(path, contrast, native_scale):
    """Measure how far the centerline rises above both sides of the trace."""
    points = np.asarray(path, dtype=np.float32)
    indices = np.arange(len(points))
    span = max(2, round(1.25 * native_scale))
    tangent = points[np.minimum(indices + span, len(points) - 1)] - points[np.maximum(indices - span, 0)]
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    normal /= np.maximum(1, np.linalg.norm(normal, axis=1, keepdims=True))

    def sample(offset):
        xy = points + normal * offset
        return cv2.remap(contrast, xy[:, :1].copy(), xy[:, 1:].copy(), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).ravel().astype(np.float32)

    center_width = max(.5, .25 * native_scale)
    inner, outer = max(2.4, 1.25 * native_scale), max(3.8, 2 * native_scale)
    center = np.maximum.reduce((sample(-center_width), sample(0), sample(center_width)))
    left = (sample(-outer) + sample(-inner)) / 2
    right = (sample(outer) + sample(inner)) / 2
    return center - np.maximum(left, right)


def _supported_laterals(laterals, contrast, threshold, origin, native_scale, *, coverage=.8, restored=None):
    kept, rejected = [], set()
    for path in laterals:
        xy = path + origin
        x, y = xy[1:].T
        visible = contrast[y, x] >= threshold
        if restored is not None:
            visible |= restored[path[1:, 1], path[1:, 0]]
        # Ignore the junction when judging the branch's own ridge.
        trim = min(len(path) // 3, max(1, round(2 * native_scale)))
        if (tuple(path[0]) not in rejected and np.mean(visible) >= coverage
                and np.mean(_ridge_contrast(xy, contrast, native_scale)[trim:] >= max(2, .18 * threshold)) >= .7):
            kept.append(path)
        else:
            rejected.update(map(tuple, path[1:]))
    return kept


def _restore_lateral_tips(root, labels, component, excluded, delta, threshold, origin, sx, sy, laterals):
    """Reconnect faint current-frame ridges along recently observed lateral paths."""
    native_scale = max(sx, sy)
    x, y = origin
    height, width = root.shape
    patch = delta[y:y+height, x:x+width]
    evidence = np.zeros(root.shape, np.uint8)
    floor = max(3, threshold / 3)
    for guide in laterals:
        path = np.rint(guide * (sx, sy) - origin).astype(np.int32)
        inside = ((path[:, 0] >= 0) & (path[:, 0] < width) & (path[:, 1] >= 0) & (path[:, 1] < height))
        points = path[inside]
        if len(points) < 3:
            continue
        px, py = points.T
        # A visible proximal portion is needed to follow a tip. The old
        # trace alone is insufficient to bring a missing branch back.
        base = slice(1, max(3, len(points) // 3))
        if np.mean(root[py[base], px[base]]) < .5:
            continue
        on_ridge = _ridge_contrast(points + origin, delta, native_scale) >= max(2, .18 * threshold)
        evidence[py[on_ridge], px[on_ridge]] = 1
    if not evidence.any():
        return root, None
    # Keep a narrow band of visible pixels. The extension cannot claim a
    # different foreground component or span a gap without image evidence.
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    restored = (cv2.dilate(evidence, band) > 0) & (patch >= floor) & ~excluded
    restored &= ((labels == 0) | (labels == component)) & ~root
    if not restored.any():
        return root, None
    _, connected = cv2.connectedComponents((root | restored).astype(np.uint8))
    restored &= np.isin(connected, np.unique(connected[root]))
    return root | restored, restored


def _plant_measurement(labels, stats, component, colored, template, center, sx, sy, scale,
                       daylight_outline, guide, smoothing, delta, threshold, keep_primary=True):
    x, y, w, h, area = stats[component]
    px, py = template[0]
    if area > .06 * labels.size or (w * h > .18 * labels.size and area > .025 * labels.size):
        return None
    # Padding leaves an exterior pixel for thinning when the component uses
    # the edge of its bounding box.
    height, width = labels.shape
    end_at_edge = x <= 2 or y <= 2 or x + w + 1 >= width or y + h + 1 >= height
    pad = max(1, round(2 * max(sx, sy))) if guide is not None and guide.laterals else 1
    right, bottom = min(width, x + w + pad), min(height, y + h + pad)
    x, y = max(0, x - pad), max(0, y - pad)
    local_labels = labels[y:bottom, x:right]
    plant = local_labels == component
    seed = np.zeros_like(plant)
    source = template[1]
    x0, y0 = max(x, px), max(y, py)
    x1, y1 = min(right, px + source.shape[1]), min(bottom, py + source.shape[0])
    if x0 < x1 and y0 < y1:
        seed[y0-y:y1-y, x0-x:x1-x] = source[y0-py:y1-py, x0-px:x1-px]
    shoot = np.zeros_like(plant)
    shoot_status = 'night_no_color'
    if colored is not None:
        strong, weak = (mask[y:bottom, x:right] for mask in colored[:2])
        size = max(3, round(1.5 * max(sx, sy))) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        leaf_area = cv2.morphologyEx((plant & weak & ~seed).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        count, leaf_labels = cv2.connectedComponents(leaf_area)
        votes = np.bincount(leaf_labels[plant & strong & ~seed], minlength=count)
        valid = np.flatnonzero(votes >= max(8, round(.6 * sx * sy)))
        shoot = np.isin(leaf_labels, valid[valid > 0]) & plant & ~seed
        shoot_status = 'measured'
    elif daylight_outline:
        predicted = np.zeros(plant.shape, np.uint8)
        cv2.fillPoly(predicted, [np.rint(c * (sx, sy) - (x, y)).astype(np.int32)
                                 for c in daylight_outline], 1)
        support = np.count_nonzero(plant & predicted.astype(bool))
        if support >= max(8, .45 * predicted.sum()):
            margin = max(3, round(2 * max(sx, sy))) | 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin))
            shoot = cv2.dilate(predicted, kernel).astype(bool) & plant & ~seed
            shoot_status = 'estimated_from_daylight'
        else:
            shoot_status = 'no_daylight_overlap'
    halo = max(2, round(1.25 * max(sx, sy)))
    shoot_border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo + 1, 2 * halo + 1))
    near_shoot = cv2.dilate(shoot.astype(np.uint8), shoot_border).astype(bool)
    root = plant & ~seed & ~near_shoot
    # Drop tiny pieces at the seed boundary. Skeletonize without opening the
    # root mask so narrow connected portions of a radicle stay measurable.
    _, root_labels, details, _ = cv2.connectedComponentsWithStats(root.astype(np.uint8))
    valid = np.flatnonzero(details[:, cv2.CC_STAT_AREA] >= 5)
    root = np.isin(root_labels, valid[valid > 0])
    local_prior = None if guide is None else guide.primary * (sx, sy) - (x, y)
    restored = None
    if guide is not None and guide.laterals:
        root, restored = _restore_lateral_tips(root, local_labels, component, seed | near_shoot,
                                               delta, threshold, (x, y), sx, sy, guide.laterals)
    path, laterals, adventitious, root = _measure_root_paths(
        root, seed, (center[0] - x, center[1] - y), local_prior, sx, sy, scale, smoothing, keep_primary)
    laterals = _supported_laterals(laterals, delta, threshold, (x, y), max(sx, sy), restored=restored)
    cm_per_pixel = 1 / scale
    length = _length_in_cm(path, scale)
    lateral_length = sum(_length_in_cm(branch, scale) for branch in laterals)
    adventitious_length = sum(_length_in_cm(axis, scale) for axis in adventitious)
    shoot_area = (float(shoot.sum() * (cm_per_pixel * 10_000) ** 2)
                  if shoot_status in ('measured', 'estimated_from_daylight') else None)
    root_preview = ((path + (x, y)) / (sx, sy)).astype(np.float32)
    sample_y, sample_x = np.where(plant[::3, ::3])
    samples = (sample_y * 3 + y, sample_x * 3 + x)
    outlines = GrowthOverlay(_preview_outlines(seed & plant, x, y, sx, sy), root_preview,
                             _preview_outlines(shoot, x, y, sx, sy),
                             tuple(((branch + (x, y)) / (sx, sy)).astype(np.float32) for branch in laterals),
                             tuple(((axis + (x, y)) / (sx, sy)).astype(np.float32) for axis in adventitious))
    return (length, lateral_length, adventitious_length, shoot_area, shoot_status, end_at_edge,
            outlines, samples, (x, y, shoot), (x, y, root))


def _recover_root(delta, threshold, previous, current, center, sx, sy, scale, smoothing, keep_primary=True):
    """Re-segment faint or overlapping roots near the last resolved trace."""
    guide, previous_length = previous
    paths = (guide.primary, *guide.laterals, *guide.adventitious)
    native_scale = max(sx, sy)
    margin = max(3, round(1.75 * native_scale))
    expected = [np.rint(path * (sx, sy)).astype(np.int32) for path in paths]
    points = np.vstack(expected)
    x, y = np.maximum(0, points.min(axis=0) - margin - 1)
    right, bottom = np.minimum(delta.shape[::-1], points.max(axis=0) + margin + 2)
    patch = delta[y:bottom, x:right]
    if not patch.size:
        return None

    centerlines = np.zeros(patch.shape, np.uint8)
    cv2.polylines(centerlines, [path - (x, y) for path in expected], False, 1, 1)
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    corridor = cv2.dilate(centerlines, band).astype(bool)
    supported = (patch >= max(2, threshold - 2)) & corridor
    gap = max(3, round(native_scale)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
    candidate = cv2.morphologyEx(supported.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool) & corridor
    seed = np.zeros(patch.shape, np.uint8)
    for outlines, exclude in ((current.seed or guide.seed, seed), (current.shoot or guide.shoot, None)):
        if outlines:
            polygons = [np.rint(c * (sx, sy) - (x, y)).astype(np.int32) for c in outlines]
            if exclude is None:
                shoot = cv2.fillPoly(np.zeros_like(seed), polygons, 1)
                halo = max(2, round(1.25 * native_scale))
                border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo + 1, 2 * halo + 1))
                candidate &= ~cv2.dilate(shoot, border).astype(bool)
            else:
                cv2.fillPoly(exclude, polygons, 1)
    candidate &= ~seed.astype(bool)
    primary, laterals, adventitious, candidate = _measure_root_paths(
        candidate, seed.astype(bool), (center[0] - x, center[1] - y), expected[0] - (x, y),
        sx, sy, scale, smoothing, keep_primary)
    length = _length_in_cm(primary, scale)
    if len(primary) < 2 or length < .72 * previous_length or np.mean(supported[primary[:, 1], primary[:, 0]]) < .85:
        return None

    laterals = _supported_laterals(laterals, delta, max(2, threshold - 2), (x, y), native_scale, coverage=.85)
    primary_preview = ((primary + (x, y)) / (sx, sy)).astype(np.float32)
    lateral_preview = tuple(((branch + (x, y)) / (sx, sy)).astype(np.float32) for branch in laterals)
    adventitious = [axis for axis in adventitious if np.mean(supported[axis[:, 1], axis[:, 0]]) >= .85]
    adventitious_preview = tuple(((axis + (x, y)) / (sx, sy)).astype(np.float32) for axis in adventitious)
    length_lateral = sum((_length_in_cm(branch, scale) for branch in laterals), 0.0)
    length_adventitious = sum((_length_in_cm(axis, scale) for axis in adventitious), 0.0)
    return length, length_lateral, length_adventitious, current._replace(
        primary=primary_preview, laterals=lateral_preview, adventitious=adventitious_preview), (x, y, candidate)


def _root_below_crown(delta, threshold, labels, claimed, component, colored, template,
                      current, center, centers, guide, sx, sy, scale, smoothing, keep_primary=True):
    """Find a visible root whose upper end is separated from its seedling marker."""
    cx, cy = center
    native_scale = max(sx, sy)
    x, y = max(0, round(cx - 72 * sx)), max(0, round(cy - 2 * sy))
    right = min(delta.shape[1], round(cx + 72 * sx) + 1)
    patch = delta[y:, x:right]
    if not patch.size:
        return None

    patch_labels = labels[y:, x:right]
    allowed = ~claimed[patch_labels] | (patch_labels == component)
    if colored is not None:
        allowed &= ~colored[1][y:, x:right]
    if current.shoot:
        shoot = np.zeros(patch.shape, np.uint8)
        outlines = [np.rint(c * (sx, sy) - (x, y)).astype(np.int32) for c in current.shoot]
        cv2.fillPoly(shoot, outlines, 1)
        allowed &= shoot == 0
    _exclude_seed(allowed, x, y, template)
    noise = np.percentile(patch[::5, ::5], 85)
    supported = (patch >= max(4, .65 * threshold, noise + 1)) & allowed
    gap = max(3, round(1.5 * native_scale)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
    candidate = cv2.morphologyEx(supported.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    candidate &= allowed
    _, root_labels, stats, _ = cv2.connectedComponentsWithStats(candidate)

    # Look for the upper end of a plausible root within a small area around
    # the marker. More distant pixels can extend the trace from that end.
    near_x = max(0, round(cx - x - 12 * sx))
    near_right = min(patch.shape[1], round(cx - x + 12 * sx) + 1)
    near_bottom = min(patch.shape[0], round(cy - y + 16 * sy) + 1)
    near_y, near_cols = np.nonzero(candidate[:near_bottom, near_x:near_right])
    near_cols += near_x
    indices = root_labels[near_y, near_cols]
    rx, ry, rw, rh, area = stats[indices].T
    distance = ((near_cols + x - cx) / (12 * sx)) ** 2 + ((near_y + y - cy) / (16 * sy)) ** 2
    plausible = ((distance <= 1) & (near_y - ry <= 3 * sy) & (rh >= 9 * sy)
                 & (area <= rh * np.maximum(8 * sx, .25 * rh))
                 & (rx > 0) & (rx + rw < patch.shape[1]) & (ry + rh < patch.shape[0]))
    points = np.flatnonzero(plausible)
    points = points[np.argsort(distance[points])]
    _, first = np.unique(indices[points], return_index=True)
    prior = cKDTree(guide.primary) if guide is not None else None
    for point in points[np.sort(first)]:
        px, py = near_cols[point], near_y[point]
        base = np.array((x + px, y + py))
        distances = np.linalg.norm((centers - base) / (sx, sy), axis=1)
        if np.linalg.norm((center - base) / (sx, sy)) > distances.min() + 1:
            continue
        left, top = rx[point] - 1, max(0, ry[point] - 1)
        end_x, end_y = rx[point] + rw[point] + 1, ry[point] + rh[point] + 1
        root = root_labels[top:end_y, left:end_x] == indices[point]
        relative = px - left, py - top
        origin = np.array((x + left, y + top))
        local_prior = None if guide is None else guide.primary * (sx, sy) - origin
        path, laterals, _, root = _measure_root_paths(root, np.zeros_like(root), relative, local_prior,
                                                     sx, sy, scale, smoothing, keep_primary)
        if len(path) < 2 or path[-1, 1] - path[0, 1] < 8 * sy:
            continue
        if np.mean(supported[path[:, 1] + top, path[:, 0] + left]) < .85:
            continue
        primary = ((path + origin) / (sx, sy)).astype(np.float32)
        if prior is not None and not _trace_overlap(prior, cKDTree(primary), tolerance=3):
            continue
        laterals = _supported_laterals(laterals, delta, threshold, origin, native_scale)
        branches = tuple(((branch + origin) / (sx, sy)).astype(np.float32) for branch in laterals)
        overlay = current._replace(primary=primary, laterals=branches, adventitious=())
        return (_length_in_cm(path, scale), sum(_length_in_cm(branch, scale) for branch in laterals),
                overlay, (*origin, root))
    return None


def _record_recovered_root(row, recovery, guide):
    row.root_length_cm, lateral_length, adventitious_length, overlay, _ = recovery
    row.root_status = 'image_supported_recovery'
    # A guided search covers previously seen paths. A missing branch there
    # does not establish a total lateral length.
    prior_pixels = sum(_length_in_cm(branch, 1) for branch in guide.laterals)
    observed_pixels = sum(_length_in_cm(branch, 1) for branch in overlay.laterals)
    if (guide.laterals and len(overlay.laterals) >= len(guide.laterals)
            and .8 * prior_pixels <= observed_pixels <= 1.3 * prior_pixels):
        row.lateral_root_length_cm = lateral_length
    if guide.adventitious and len(overlay.adventitious) == len(guide.adventitious):
        row.adventitious_root_length_cm = adventitious_length
    elif not guide.adventitious:
        row.adventitious_root_length_cm = 0.0
    if row.lateral_root_length_cm is not None and row.adventitious_root_length_cm is not None:
        row.total_root_length_cm = row.root_length_cm + lateral_length + row.adventitious_root_length_cm
    return overlay


def _flag_root_jumps(rows):
    """Keep transient length changes as audit values and omit them from summaries."""
    tracks = {}
    for row in rows:
        tracks.setdefault(row.seed_id, []).append(row)
    metrics = (('root_length_cm', 'unconfirmed_primary_cm', .30, .20),
               ('lateral_root_length_cm', 'unconfirmed_lateral_cm', .45, .30))
    for series in tracks.values():
        for field, unconfirmed, minimum, fraction in metrics:
            values = [getattr(row, field) for row in series]
            for i, row in enumerate(series[1:-1], 1):
                before, after = series[i-1], series[i+1]
                if (before.frame_idx + 1 != row.frame_idx or row.frame_idx + 1 != after.frame_idx
                        or max(row.elapsed_h - before.elapsed_h, after.elapsed_h - row.elapsed_h) > 4):
                    continue
                left, value, right = values[i-1:i+2]
                if left is None or value is None or right is None:
                    continue
                tolerance = max(minimum, fraction * max(left, right))
                if abs(left - right) <= tolerance / 2 and (value < min(left, right) - tolerance
                                                          or value > max(left, right) + tolerance):
                    setattr(row, unconfirmed, value)
                    setattr(row, field, None)
                    row.total_root_length_cm = None
                    row.root_quality = 'isolated_length_jump'


def _nondecreasing_fit(values):
    """Least-squares non-decreasing fit (pool adjacent violators)."""
    sums, counts = [], []
    for value in values:
        sums.append(float(value))
        counts.append(1)
        while len(sums) > 1 and sums[-2] * counts[-1] > sums[-1] * counts[-2]:
            total, count = sums.pop(), counts.pop()
            sums[-1] += total
            counts[-1] += count
    return np.repeat(np.divide(sums, counts), counts)


def _enforce_root_growth(rows):
    """Flag root lengths that contradict growth over the whole time-lapse.

    A root system does not shrink. Each seedling's series is fitted with a
    non-decreasing curve; the value furthest outside the tolerance is set
    aside and the fit repeated, so a short dropout or a one-off overshoot is
    flagged while the majority of frames defines the growth curve. Flagged
    values stay available as audit values, as for isolated jumps.
    """
    def flag(row, field, unconfirmed):
        if getattr(row, field) is not None:
            setattr(row, unconfirmed, getattr(row, field))
            setattr(row, field, None)
        # The lateral count comes from the same traced axes.
        row.lateral_root_count = None
        row.total_root_length_cm = None
        row.root_quality = row.root_quality or 'inconsistent_with_growth'

    tracks = {}
    for row in rows:
        tracks.setdefault(row.seed_id, []).append(row)
    for series in tracks.values():
        for field, unconfirmed, minimum, fraction in ROOT_GROWTH_TOLERANCES:
            for row in _outside_growth(series, field, minimum, fraction):
                flag(row, field, unconfirmed)


def _drop_transient_side_roots(rows, masks, identities, pixel_scales, px_per_cm, min_frames):
    """Remove lateral and adventitious roots seen in fewer than min_frames frames.

    A real root persists once it has emerged. A branch traced in only one or
    a few frames comes from background segmentation. The last min_frames - 1
    frames of the run are not judged: a root emerging there cannot yet have
    been seen often enough.
    """
    run = sorted({row.frame_idx for row in rows})
    if min_frames <= 1 or len(run) < min_frames:
        return
    judged_until = run[-min_frames]
    for row in rows:
        traces = identities.get((row.frame_idx, row.seed_id))
        if not traces or row.frame_idx > judged_until:
            continue
        overlay = masks[row.frame_idx][row.seed_id]
        observed = {'lateral': overlay.laterals, 'adventitious': overlay.adventitious}
        kept = {kind: tuple(points for points, trace in zip(axes, traces[kind]) if trace.sightings >= min_frames)
                for kind, axes in observed.items()}
        if all(len(kept[kind]) == len(axes) for kind, axes in observed.items()):
            continue
        for kind in observed:
            traces[kind] = [trace for trace in traces[kind] if trace.sightings >= min_frames]
        masks[row.frame_idx][row.seed_id] = overlay._replace(laterals=kept['lateral'],
                                                            adventitious=kept['adventitious'])
        pixel_scale = pixel_scales[row.frame_idx]
        for kind, field in (('lateral', 'lateral_root_length_cm'), ('adventitious', 'adventitious_root_length_cm')):
            if getattr(row, field) is not None:
                setattr(row, field, sum((_length_in_cm(p * pixel_scale, px_per_cm) for p in kept[kind]), 0.0))
        lengths = (row.root_length_cm, row.lateral_root_length_cm, row.adventitious_root_length_cm)
        row.total_root_length_cm = sum(lengths) if all(length is not None for length in lengths) else None


def _arc_length(path):
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))


def _cut_path(path, length):
    """The first `length` of a path, ending at an interpolated point."""
    arc = _arc_length(path)
    if length >= arc[-1]:
        return path
    end = int(np.searchsorted(arc, length, side='right'))
    fraction = (length - arc[end - 1]) / max(arc[end] - arc[end - 1], 1e-9)
    return np.vstack((path[:end], path[end - 1] + fraction * (path[end] - path[end - 1])))


def _anchor_axis(new, old, crown_zone, tip_zone, tolerance):
    """Combine a newly traced axis with its established trace.

    Roots grow at the tip, so the established middle of a root stays in place.
    The crown zone (moved by the shoot) and the tip zone are taken from the
    new trace. Returns (axis, follows); follows is False when the new trace
    does not run along the established middle, and the old trace is returned.
    """
    new, _ = _orient_like(new, old)
    arc = _arc_length(old)
    total = arc[-1]
    inside = (arc >= crown_zone) & (arc <= total - tip_zone)
    middle = old[inside]
    if len(middle) < 2 or len(new) < 2:
        return new, True
    distances, nearest = cKDTree(new).query(middle)
    if np.mean(distances <= tolerance) < .5:
        return old, False
    start, end = nearest[0], nearest[-1]
    if start > end:
        return old, False
    head = new[:start] if distances[0] <= tolerance else old[arc < crown_zone]
    old_tip = old[arc > total - tip_zone]
    tail = new[end + 1:] if distances[-1] <= tolerance else old_tip
    # A tip that is fainter in this frame does not make the root shorter.
    if len(tail) and len(old_tip) and (_arc_length(np.vstack((middle[-1:], tail)))[-1]
                                        < _arc_length(np.vstack((middle[-1:], old_tip)))[-1] - tolerance):
        tail = old_tip
    return np.vstack((head, middle, tail)), True


def _grow_from_tips(rows, masks, identities, pixel_scales, px_per_cm, settings):
    """Keep each root's established middle and limit growth to its tip.

    Primary and adventitious roots may move in the crown zone, where the
    shoot can push them from the agar. Laterals attach to their parent and
    keep their origin. New length beyond the established trace is limited by
    the maximum growth rate. A root traced along a different path in
    min_side_root_frames consecutive frames is re-established from the image;
    a trace that only covers part of the root never replaces it. A side root
    missing from a frame is carried over, as roots do not disappear, and a
    "lateral" running alongside the primary (a doubled skeleton line in a
    wide root) is removed.
    """
    native_mm = px_per_cm / 10
    crown_zone = float(settings['crown_zone_mm']) * native_mm
    tip_zone = float(settings['tip_zone_mm']) * native_mm
    rate = float(settings['max_growth_mm_h']) * native_mm
    patience = max(1, int(settings['min_side_root_frames']))
    established, side_roots = {}, {}
    for row in rows:
        overlay = masks.get(row.frame_idx, {}).get(row.seed_id)
        traces = identities.get((row.frame_idx, row.seed_id))
        if row.root_overlap or overlay is None or row.root_length_cm is None or len(overlay.primary) < 2:
            continue
        scale = np.asarray(pixel_scales[row.frame_idx], dtype=float)
        tolerance = max(5.0, 2.5 * float(scale.max()))
        changed = False
        axes = [('primary', (row.seed_id, 'primary'), overlay.primary, crown_zone)]
        if traces is not None:
            along_primary = cKDTree(np.asarray(overlay.primary, dtype=float) * scale)
            for path, trace in zip(overlay.laterals, traces['lateral']):
                native = np.asarray(path, dtype=float) * scale
                distances, _ = along_primary.query(native)
                # A real lateral grows away from its parent. A long branch
                # that ends beside the primary is a doubled skeleton line.
                if (distances[-1] <= 2 * tolerance and np.mean(distances <= 2 * tolerance) >= .6
                        and _arc_length(native)[-1] >= 4 * tolerance):
                    changed = True
                    continue
                axes.append(('laterals', id(trace), path, 0.0))
            axes += [('adventitious', id(trace), path, crown_zone)
                     for path, trace in zip(overlay.adventitious, traces['adventitious'])]
        updated = {'primary': [], 'laterals': [], 'adventitious': []}
        present = set()
        for field, key, path, crown in axes:
            native = np.asarray(path, dtype=float) * scale
            previous = established.get(key)
            axis = native
            if previous is not None and np.array_equal(previous[2], scale):
                old, time, _, misses = previous
                native, _ = _orient_like(native, old)
                axis, follows = _anchor_axis(native, old, crown, tip_zone, tolerance)
                if follows:
                    misses = 0
                elif _arc_length(native)[-1] >= _arc_length(old)[-1] - tolerance:
                    # Only a full trace along another path can replace the root.
                    misses += 1
                    if misses >= patience:
                        axis, misses = native, 0
                limit = _arc_length(old)[-1] + rate * max(0.0, row.elapsed_h - time) + tolerance
                axis = _cut_path(axis, limit)
                established[key] = axis, row.elapsed_h, scale, misses
                changed |= len(axis) != len(native) or not np.allclose(axis, native)
            else:
                established[key] = native, row.elapsed_h, scale, 0
            present.add(key)
            updated[field].append((axis / scale).astype(np.float32))
        if traces is None:
            updated['laterals'], updated['adventitious'] = list(overlay.laterals), list(overlay.adventitious)
        else:
            # Side roots established earlier and not traced in this frame are
            # still there, unless another traced root now covers them.
            seen = cKDTree(np.vstack([path * scale for paths in updated.values() for path in paths]))
            for key, field in side_roots.get(row.seed_id, {}).items():
                old, time, old_scale, misses = established[key]
                if key in present or not np.array_equal(old_scale, scale):
                    continue
                distances, _ = seen.query(old)
                if np.mean(distances <= tolerance) >= .5:
                    continue
                updated[field].append((old / scale).astype(np.float32))
                changed = True
            side_roots.setdefault(row.seed_id, {}).update(
                {key: field for field, key, *_ in axes if field != 'primary'})
        if not changed:
            continue
        overlay = overlay._replace(primary=updated['primary'][0], laterals=tuple(updated['laterals']),
                                   adventitious=tuple(updated['adventitious']))
        masks[row.frame_idx][row.seed_id] = overlay
        pixel_scale = pixel_scales[row.frame_idx]
        row.root_length_cm = _length_in_cm(overlay.primary * pixel_scale, px_per_cm)
        for field, paths in (('lateral_root_length_cm', overlay.laterals),
                             ('adventitious_root_length_cm', overlay.adventitious)):
            if getattr(row, field) is not None:
                setattr(row, field, sum((_length_in_cm(p * pixel_scale, px_per_cm) for p in paths), 0.0))
        lengths = (row.root_length_cm, row.lateral_root_length_cm, row.adventitious_root_length_cm)
        row.total_root_length_cm = sum(lengths) if all(length is not None for length in lengths) else None


def _crossing_axis_lengths(rows, masks, identities, pixel_scales, px_per_cm):
    """Capture lengths of observed axes before tip constraints can carry paths forward."""
    observed = {}
    for row in rows:
        key = row.frame_idx, row.seed_id
        if row.root_status != 'measured' and not row.root_overlap:
            continue
        overlay = masks.get(row.frame_idx, {}).get(row.seed_id)
        axes = identities.get(key)
        if overlay is None or axes is None:
            continue
        scale = np.asarray(pixel_scales[row.frame_idx])
        lengths = {}
        for metric, kind, paths in (
                ('root_length_cm', 'primary', (overlay.primary,)),
                ('lateral_root_length_cm', 'lateral', overlay.laterals),
                ('adventitious_root_length_cm', 'adventitious', overlay.adventitious)):
            lengths[metric] = {id(trace): _length_in_cm(path * scale, px_per_cm)
                               for trace, path in zip(axes[kind], paths) if len(path) >= 2}
        observed[key] = lengths
    return observed


def _extrapolate_crossing_axis(samples, time, horizon, max_rate):
    """Forecast from three reliable lengths, with no shrinking or runaway growth."""
    if len(samples) < 3 or not 0 < time - samples[-1][0] <= horizon:
        return None
    times, lengths = np.asarray(samples).T
    intervals = np.diff(times)
    if np.any(intervals <= 0) or np.any(intervals > horizon):
        return None
    rate = float(np.clip(np.median(np.diff(lengths) / intervals), 0.0, max_rate))
    return float(lengths[-1] + rate * (time - times[-1]))


def _estimate_root_crossings(rows, observed, max_growth_mm_h):
    """Estimate missing category lengths and keep visible and hidden lateral counts distinct."""
    series = {}
    for row in rows:
        series.setdefault(row.seed_id, []).append(row)
    max_rate = max(0.0, float(max_growth_mm_h) / 10)
    audit_fields = {metric: unconfirmed for metric, unconfirmed, *_ in ROOT_GROWTH_TOLERANCES}
    for measurements in series.values():
        if not any(row.root_overlap for row in measurements):
            continue
        measurements.sort(key=lambda row: row.frame_idx)
        intervals = np.diff(sorted({row.elapsed_h for row in measurements}))
        horizon = min(4.0, 2 * float(np.median(intervals))) if intervals.size else 0.0
        # The last complete observation defines which established axes belong to
        # each category. A rejected or estimated frame contributes no history.
        last = {}
        history = {}
        for row in measurements:
            time = row.elapsed_h
            paths = observed.get((row.frame_idx, row.seed_id))
            if not row.root_overlap:
                if paths is None or row.root_quality:
                    continue
                for field, axes in paths.items():
                    if getattr(row, field) is None or (field == 'root_length_cm' and not axes):
                        continue
                    previous = last.get(field)
                    visits = previous[2] + (time > previous[0]) if previous else 1
                    last[field] = time, tuple(axes), visits
                    for axis, length in axes.items():
                        samples = history.setdefault((field, axis), [])
                        if samples and time == samples[-1][0]:
                            samples[-1] = time, length
                        else:
                            samples.append((time, length))
                            del samples[:-3]
                continue
            visible = paths or {}
            if paths is not None and row.unconfirmed_lateral_cm is None:
                row.visible_lateral_root_count = len(visible['lateral_root_length_cm'])
            for field, (seen, axes, visits) in last.items():
                if not 0 < time - seen <= horizon:
                    continue
                # A rejected current measurement is not usable even as a partial trace.
                current = visible.get(field, {}) if getattr(row, audit_fields[field]) is None else {}
                if field == 'lateral_root_length_cm':
                    row.hidden_lateral_root_count = sum(axis not in current and len(history[field, axis]) >= 2
                                                       for axis in axes)
                if getattr(row, field) is not None or visits < 3:
                    continue
                lengths = [current[axis] if axis in current else _extrapolate_crossing_axis(
                           history[field, axis], time, horizon, max_rate) for axis in axes]
                if all(value is not None for value in lengths):
                    setattr(row, f'estimated_{field}', sum(lengths, 0.0))
            if any(getattr(row, f'estimated_{field}') is not None for field in audit_fields):
                row.root_quality = 'estimated_crossing'


def _outside_growth(series, field, minimum, fraction):
    """Rows whose value lies outside a non-decreasing fit of the rest."""
    kept = [row for row in series if getattr(row, field) is not None]
    outside = []
    while len(kept) > 1:
        values = np.array([getattr(row, field) for row in kept], dtype=float)
        fit = _nondecreasing_fit(values)
        excess = np.abs(values - fit) / np.maximum(minimum, fraction * fit)
        worst = int(excess.argmax())
        if excess[worst] <= 1:
            break
        outside.append(kept.pop(worst))
    return outside


def track_growth(plate_id, seeds, germination, seed_measurements, frames, images, display_shape,
                 px_per_cm, progress_cb=None, *, shoot_pixels=None, root_pixels=None,
                 root_candidates=None, segmentation=None, initial_root_guides=None):
    """Track growth, optionally collecting masks in native coordinates."""
    settings = {**ROOT_SEGMENTATION_DEFAULTS, **(segmentation or {})}
    smoothing = float(settings['root_edge_smoothing'])
    # Time-lapse constraints: keep the established primary axis while tracing,
    # then apply the growth and persistence rules to the finished series.
    constrained = settings['growth_constraints']
    rows, masks = [], {}
    pixel_scales = {}
    collect_roots = root_pixels is not None or root_candidates is not None
    root_regions = root_candidates if root_candidates is not None else {}
    onsets = {sid: g for sid, g in germination.items() if g.germinated and g.frame_reported is not None}
    templates, previous = {}, {}
    previous_roots = dict(initial_root_guides or {})
    daylight_shoots, shoot_guides = {}, {}
    last_shape = None
    pending = None
    last_resolved = set()
    for i, (frame, image) in enumerate(zip(frames, images)):
        if progress_cb:
            progress_cb(i + 1, len(frames))
        frame_idx = frame.frame_idx
        active = [s for s in seeds if s['id'] in onsets and onsets[s['id']].frame_reported <= frame_idx]
        if not active:
            continue
        direct, resolved, retry = {}, set(), {}
        if image is not None:
            h, w = image.shape[:2]
            sx, sy = w / display_shape[1], h / display_shape[0]
            pixel_scales[frame_idx] = (sx, sy)
            if (h, w) != last_shape:
                templates = {s['id']: _seed_template(s, seed_measurements.get(s['id'], []),
                             onsets[s['id']].frame_reported if s['id'] in onsets else float('inf'),
                             sx, sy, (h, w)) for s in seeds}
                previous.clear()
                if last_shape is not None:
                    previous_roots.clear()
                daylight_shoots.clear()
                shoot_guides.clear()
                pending = None
                last_resolved.clear()
                last_shape = (h, w)
            foreground, colored, delta, threshold = _foreground(image, frame.mode, max(sx, sy), segmentation)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
            choices = {}
            for s in seeds:
                sid = s['id']
                (x, y), _, anchor = templates[sid]
                candidates = labels[y:y+anchor.shape[0], x:x+anchor.shape[1]][anchor]
                votes = np.bincount(candidates, minlength=count)
                votes[0] = 0
                if votes.max() >= 4:
                    choices[sid] = int(votes.argmax())
                elif sid in previous:
                    overlap = np.bincount(labels[previous[sid]], minlength=count)
                    overlap[0] = 0
                    if overlap.max() >= max(4, len(previous[sid][0]) * .15):
                        choices[sid] = int(overlap.argmax())
            claimed, claims = np.unique(list(choices.values()), return_counts=True)
            shared = set(claimed[claims > 1])
            # A displaced crown can leave its original anchor on a separate
            # object even though two plants now share the same root mask.
            root_claims = {}
            for seed in active:
                guide, _ = previous_roots.get(seed['id'], (None, 0))
                if guide is None or len(guide.primary) < 8 * max(sx, sy):
                    continue
                x, y = np.rint(guide.primary * (sx, sy)).astype(int).T
                valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                values, counts = np.unique(labels[y[valid], x[valid]], return_counts=True)
                for label in values[(values != 0) & (counts > len(x) / 2)]:
                    root_claims.setdefault(int(label), set()).add(seed['id'])
            shared_roots = shared | {label for label, owners in root_claims.items() if len(owners) > 1}
            overlapping_guides = {sid for label in shared_roots for sid in root_claims.get(label, ())}
            claimed_labels = np.zeros(count, dtype=bool)
            claimed_labels[list(choices.values())] = True
            centers = np.array([(s['cx'] * sx, s['cy'] * sy) for s in seeds])

        for seed in active:
            sid = seed['id']
            onset = onsets[sid]
            row = GrowthMeasurement(plate_id, seed.get('genotype') or 'Unassigned', sid,
                                    seed.get('group_num') or sid, frame_idx, onset.frame_reported,
                                    frame.elapsed_h, max(0.0, frame.elapsed_h - onset.t_reported_h), frame.mode)
            rows.append(row)
            if image is None:
                row.root_status = row.shoot_status = 'frame_unavailable'
                continue
            current = GrowthOverlay([], np.empty((0, 2), dtype=np.float32), [])
            shoot_region = root_region = None
            guide, previous_length = previous_roots.get(sid, (None, 0))
            center = seed['cx'] * sx, seed['cy'] * sy
            component = choices.get(sid)
            prior_time, prior = daylight_shoots.get(sid, (-np.inf, None))
            prior = prior if frame.elapsed_h - prior_time <= 18 else None
            row.root_overlap = component in shared_roots or (constrained and sid in overlapping_guides)
            if component in shared_roots:
                row.root_status = row.shoot_status = 'overlapping_seedlings'
            elif row.root_overlap:
                row.root_status = 'overlapping_seedlings'
            elif component is not None:
                result = _plant_measurement(labels, stats, component, colored, templates[sid],
                                            center, sx, sy, px_per_cm, prior, guide, smoothing, delta, threshold,
                                            keep_primary=constrained)
                if result is None:
                    row.root_status = row.shoot_status = 'background_or_overlap'
                else:
                    (length, lateral_length, adventitious_length, area, shoot_status, at_edge,
                     current, samples, shoot_region, root_region) = result
                    if at_edge:
                        row.root_status = row.shoot_status = 'touches_image_edge'
                        masks.setdefault(frame_idx, {})[sid] = current
                        continue
                    if frame.mode == 'day' and current.shoot:
                        daylight_shoots[sid] = (frame.elapsed_h, current.shoot)
                    row.shoot_area_um2, row.shoot_status = area, shoot_status
                    incomplete = previous_length * px_per_cm >= 8 * max(sx, sy) and length < .55 * previous_length
                    if shoot_status == 'no_daylight_overlap':
                        row.root_status = 'uncertain_shoot_separation'
                    elif incomplete:
                        row.root_status = 'incomplete_root'
                    elif length > 0:
                        row.root_length_cm, row.root_status = length, 'measured'
                        row.lateral_root_length_cm = lateral_length
                        row.adventitious_root_length_cm = adventitious_length
                    else:
                        row.root_status = 'no_resolved_root'

            short = (row.root_length_cm or 0) * px_per_cm < 8 * max(sx, sy)
            if short and row.root_status in ('measured', 'no_resolved_root', 'no_seed_connected_mask',
                                             'incomplete_root'):
                root = _root_below_crown(delta, threshold, labels, claimed_labels, component, colored,
                                        templates[sid], current, center, centers, guide, sx, sy, px_per_cm, smoothing,
                                        keep_primary=constrained)
                if root is not None and root[0] > max(.55 * previous_length, row.root_length_cm or 0):
                    length, lateral_length, current, root_region = root
                    row.root_length_cm, row.root_status = length, 'recovered_below_crown'
                    row.lateral_root_length_cm = lateral_length
                    row.adventitious_root_length_cm = 0.0
                    x, y, root_mask = root_region
                    yy, xx = np.where(root_mask[::3, ::3])
                    samples = yy * 3 + y, xx * 3 + x

            if row.root_length_cm is not None:
                previous[sid] = samples
                previous_roots[sid] = current, row.root_length_cm
                direct[sid] = current, row.root_length_cm
            if row.root_length_cm is None:
                current = current._replace(primary=current.primary[:0], laterals=(), adventitious=())
                recovered = (_recover_root(delta, threshold, (guide, previous_length), current, center,
                                           sx, sy, px_per_cm, smoothing, constrained)
                             if guide is not None else None)
                if recovered is not None:
                    current = _record_recovered_root(row, recovered, guide)
                    root_region = recovered[-1]
                    if row.root_length_cm >= previous_length:
                        updated_guide = current._replace(seed=current.seed or guide.seed,
                                                         shoot=current.shoot or guide.shoot,
                                                         laterals=current.laterals or guide.laterals,
                                                         adventitious=current.adventitious or guide.adventitious)
                        previous_roots[sid] = updated_guide, row.root_length_cm
                elif sid in last_resolved:
                    retry[sid] = row, current, center
            # Keep the more permissive shoot measurement independent of the
            # root foreground, exclusions, and temporal root guides.
            shoot_time, shoot_guide = shoot_guides.get(sid, (-np.inf, None))
            shoot_guide = shoot_guide if frame.elapsed_h - shoot_time <= 18 else None
            shoot = None
            if colored is not None and component not in shared:
                shoot = _pale_shoot(colored[2], center, current.shoot, templates[sid], sx, sy, px_per_cm)
                if shoot is not None and (row.shoot_area_um2 is None or shoot[1] > row.shoot_area_um2):
                    shoot_outline, row.shoot_area_um2, shoot_region = shoot
                    current = current._replace(shoot=shoot_outline)
                    row.shoot_status = 'measured'
                if current.shoot:
                    shoot_guides[sid] = (frame.elapsed_h, current.shoot)
            if shoot_guide and (colored is None or not current.shoot):
                shoot = _guided_shoot(delta, colored, shoot_guide, templates[sid], threshold,
                                      sx, sy, px_per_cm)
                if shoot is not None:
                    shoot_outline, row.shoot_area_um2, shoot_region = shoot
                    current = current._replace(shoot=shoot_outline)
                    row.shoot_status = 'estimated_from_daylight' if colored is None else 'guided_daylight'
            if shoot_region is not None and row.shoot_area_um2 and (frame.mode == 'day' or shoot_pixels is not None):
                origin_x, origin_y, region = shoot_region
                height, width = region.shape
                mask = region.astype(np.uint8)
                if frame.mode == 'day':
                    pixels = image[origin_y:origin_y+height, origin_x:origin_x+width]
                    blue, green, red, _ = cv2.mean(pixels, mask=mask)
                    if red > 0:
                        row.shoot_green_red_ratio = green / red
                    if blue > 0:
                        row.shoot_green_blue_ratio = green / blue
                if shoot_pixels is not None:
                    x, y, width, height = cv2.boundingRect(mask)
                    crop = region[y:y+height, x:x+width]
                    shoot_pixels[frame_idx, sid] = ((origin_x+x, origin_y+y), crop.shape, np.packbits(crop))
            if (frame_idx == onset.frame_reported and row.root_status in
                    ('measured', 'no_resolved_root', 'no_seed_connected_mask')
                    and (row.root_length_cm or 0) * px_per_cm < 8 * max(sx, sy)):
                # The first image may already show a developed root with a
                # break near the crown. Retry once with a clearer next frame.
                retry.setdefault(sid, (row, current, center))
            if row.root_length_cm is not None:
                resolved.add(sid)
                if collect_roots:
                    root_regions[frame_idx, sid] = _pack_root_candidate(root_region)
            if (row.root_length_cm is not None and row.lateral_root_length_cm is not None
                    and row.adventitious_root_length_cm is not None):
                row.total_root_length_cm = (row.root_length_cm + row.lateral_root_length_cm
                                            + row.adventitious_root_length_cm)
            if len(current.primary) or current.seed or current.shoot:
                masks.setdefault(frame_idx, {})[sid] = current

        # A following clear frame can guide one retry of an isolated dropout.
        # The recovery still requires contrast on the missing frame itself.
        if pending is not None and pending[0] + 1 == frame_idx and direct:
            missing_idx, missing_delta, missing_threshold, failures = pending
            for sid in failures.keys() & direct.keys():
                row, overlay, center = failures[sid]
                recovery = _recover_root(missing_delta, missing_threshold, direct[sid], overlay,
                                         center, sx, sy, px_per_cm, smoothing, constrained)
                if recovery is not None and recovery[0] > (row.root_length_cm or 0):
                    plate_masks = masks.setdefault(missing_idx, {})
                    displayed = plate_masks.get(sid)
                    row.lateral_root_length_cm = row.adventitious_root_length_cm = None
                    recovered = _record_recovered_root(row, recovery, direct[sid][0])
                    lengths = (row.root_length_cm, row.lateral_root_length_cm, row.adventitious_root_length_cm)
                    row.total_root_length_cm = sum(lengths) if all(length is not None for length in lengths) else None
                    if displayed is not None:
                        recovered = recovered._replace(shoot=displayed.shoot)
                    plate_masks[sid] = recovered
                    if collect_roots:
                        root_regions[missing_idx, sid] = _pack_root_candidate(recovery[-1])
        pending = (frame_idx, delta, threshold, retry) if retry else None
        last_resolved = resolved
    identities = {}
    _preserve_root_types(rows, masks, pixel_scales, px_per_cm, identities)
    crossing_observations = None
    if constrained:
        _drop_transient_side_roots(rows, masks, identities, pixel_scales, px_per_cm,
                                   int(settings['min_side_root_frames']))
        if any(row.root_overlap for row in rows):
            crossing_observations = _crossing_axis_lengths(rows, masks, identities, pixel_scales, px_per_cm)
        _grow_from_tips(rows, masks, identities, pixel_scales, px_per_cm, settings)
    _flag_root_jumps(rows)
    for row in rows:
        if row.root_length_cm is not None and row.lateral_root_length_cm is not None:
            row.lateral_root_count = len(masks[row.frame_idx][row.seed_id].laterals)
    if constrained:
        _enforce_root_growth(rows)
    if crossing_observations is not None:
        _estimate_root_crossings(rows, crossing_observations, settings['max_growth_mm_h'])
    if root_pixels is not None:
        for (frame_idx, sid), candidate in root_regions.items():
            root_pixels[frame_idx, sid] = traced_root_pixels(candidate, masks[frame_idx][sid], *pixel_scales[frame_idx])
    return rows, masks
