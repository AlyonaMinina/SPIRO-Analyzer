"""Combine saved SPIRO assay results from several experiments (SPIROs) into one analysis.

Each experiment is analyzed on its own and saved into timestamped folders under
``<experiment>/Analysis/<tab folder>``; older saves sit directly in ``<experiment>/results``.
This module finds those saves, loads them, and keeps the user's choices: which plates and groups
to include and what to call each group in the combined analysis. Renaming groups from different
experiments to the same name merges them.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from spiro_assays_v2 import GERMINATION, SELECTED_FRAME, assay_chart, metric_name
from spiro_charts import (COLORS, LATERAL_ROOT_COUNT, _change_grid, _chart_foreground, _endpoint_hours,
                          _endpoint_observations, _figure, _group_curve, _group_curve_records,
                          _growth_measurement_excluded, _legend, _seed_series, endpoint_figure, file_name,
                          germination_t50_table, tukey_letters, white_chart_exports)
from spiro_growth import SHOOT_COLOUR_METRICS
from spiro_seeds import SEED_SEGMENTATION_LEGACY

RECIPE_FORMAT = 'SPIRO_combined_recipe_v1'
SETTINGS_FORMAT = 'SPIRO_settings_v1'

ASSAYS = {'germination': 'Germination assay', 'root': 'Root system growth', 'shoot': 'Shoot system growth'}
# Everything the analyzer writes goes into <experiment>/Analysis: one folder per GUI tab, each save a timestamped
# folder in it, and the working session that reopens the experiment where it was left.
ANALYSIS = 'Analysis'
STACKS_FOLDER = 'Time-lapse stacks'
ASSAY_FOLDERS = {'germination': 'Germination', 'root': 'Root system', 'shoot': 'Shoot system'}
SESSION_FOLDER = 'Working session'
# Inside a save: the session, settings and debug files, apart from the results people use.
PARAMETERS = 'Session parameters'
GERMINATION_PER_SEED = 'germination_per_seed.csv'
# Where earlier versions saved; still read.
LEGACY_RESULTS = 'results'
LEGACY_SESSION_FOLDERS = ('SPIRO_sessions_v2', 'SPIRO_sessions')


def latest_session(experiment):
    """The working session of an experiment folder; an older version's when there is no new one yet."""
    experiment = Path(experiment)
    current = experiment / ANALYSIS / SESSION_FOLDER / 'latest_session.json'
    if current.is_file():
        return current
    legacy = experiment / LEGACY_SESSION_FOLDERS[0] / 'latest_session.json'
    return legacy if legacy.is_file() else current
SINCE_GERMINATION = 'since_germination'
SINCE_FRAME = 'since_selected_frame'
NORMALIZATIONS = {SINCE_GERMINATION: 'Germination', SINCE_FRAME: 'Selected frame'}
# The same references as the root and shoot tabs name them.
TIME_REFERENCES = {SINCE_GERMINATION: GERMINATION, SINCE_FRAME: SELECTED_FRAME}
# Each reference's folder in a root or shoot save. Saves made before December 2026 used the tab's name for it.
TIME_FOLDERS = {SINCE_GERMINATION: 'Normalized to the germination time', SINCE_FRAME: 'Normalized to the selected frame'}
_STAMP = re.compile(r'(?:^| )(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})(?:_(?P<us>\d+))?'
                    r'(?: \((?P<coverage>plates? [\d, -]+ out of \d+ plates?)\))?$')


def growth_plate_coverage(processed_plates, total):
    """List the saved plate numbers, compacting only consecutive ranges."""
    numbers = sorted(int(pid.removeprefix('plate')) for pid in processed_plates)
    ranges = []
    start = end = numbers[0]
    for number in numbers[1:]:
        if number != end + 1:
            ranges.append(str(start) if start == end else f'{start}-{end}')
            start = number
        end = number
    ranges.append(str(start) if start == end else f'{start}-{end}')
    subject = 'plate' if len(numbers) == 1 else 'plates'
    return f'{subject} {", ".join(ranges)} out of {total} {"plate" if total == 1 else "plates"}'


def _stamp_key(path):
    match = _STAMP.search(path.name)
    return (*match.group(1, 2, 3, 4), match['us'] or '') if match else ()


def stamped_saves(folder):
    """The timestamped save folders directly in folder, newest first."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    saves = [path for path in folder.iterdir()
             if path.is_dir() and not path.name.startswith('.') and _STAMP.match(path.name)]
    return sorted(saves, key=lambda path: path.name, reverse=True)


def _save_assay(path):
    """The assay a saved results folder belongs to, or None."""
    path = Path(path)
    if not _STAMP.search(path.name):
        return None
    for assay, name in ASSAYS.items():
        if path.parent.name == ASSAY_FOLDERS[assay] and _STAMP.match(path.name):
            return assay
        if path.name.startswith(name + ' '):     # saved before the tab folders
            return assay
    return None


def find_saves(folder, assay):
    """Saved results of one assay, newest first.

    folder may be an experiment folder, its Analysis (or older results) folder, the assay's folder in it, or one
    saved results folder.
    """
    folder, name, tab = Path(folder), ASSAYS[assay], ASSAY_FOLDERS[assay]
    if folder.is_dir() and _save_assay(folder) == assay:
        return [folder]
    if folder.name == tab:
        return stamped_saves(folder)
    saves = set()
    for base in (folder / ANALYSIS, folder / LEGACY_RESULTS, folder):
        saves.update(stamped_saves(base / tab))
        if base.is_dir():
            saves.update(path for path in base.iterdir() if path.is_dir() and path.name.startswith(name + ' ')
                         and _STAMP.search(path.name))
    return sorted(saves, key=_stamp_key, reverse=True)


def experiment_folder(save):
    save = Path(save)
    containers = (ANALYSIS, LEGACY_RESULTS)
    if save.parent.name in ASSAY_FOLDERS.values() and save.parent.parent.name in containers:
        return save.parent.parent.parent
    return save.parent.parent if save.parent.name in containers else save.parent


def saved_at(save, *, include_plates=False):
    """'YYYY-MM-DD HH:MM' from a saved results folder name."""
    match = _STAMP.search(Path(save).name)
    if not match:
        return Path(save).name
    label = f'{match[1]} {match[2]}:{match[3]}'
    return f'{label} ({match["coverage"]})' if include_plates and match['coverage'] else label


def saved_file(save, name):
    """A file of a saved results folder: in its Session parameters folder, or beside the results in older saves."""
    save = Path(save)
    inside = save / PARAMETERS / name
    return inside if inside.is_file() else save / name


def _read_session(save):
    try:
        session = json.loads(saved_file(save, 'session.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return session if isinstance(session, dict) else {}


@dataclass
class Source:
    """One experiment's saved results of the chosen assay."""
    save: Path
    name: str
    seeds: pd.DataFrame                       # one row per seed: plate_id, seed_id, group (+ germination times)
    measurements: dict = field(default_factory=dict)   # growth: normalization -> rows
    settings: dict = field(default_factory=dict)       # label -> value, compared across experiments

    def duration(self, normalization=None):
        """(first, last) hour of the time axis used for this assay."""
        if normalization is None:
            if self.seeds.empty:
                return None
            return float(self.seeds['start_h'].min()), float(self.seeds['end_h'].max())
        rows = self.measurements.get(normalization)
        if rows is None or rows['hours_from_reference'].dropna().empty:
            return None
        hours = rows['hours_from_reference'].dropna()
        return float(hours.min()), float(hours.max())


def load_source(save, assay):
    """Read one saved results folder; raises ValueError if it does not hold the expected files."""
    save = Path(save)
    session = _read_session(save)
    info = session.get('experiment') if isinstance(session.get('experiment'), dict) else {}
    name = info.get('name') or experiment_folder(save).name
    if assay == 'germination':
        seeds, settings = _load_germination(save, session)
        return Source(save, name, seeds, settings=settings)
    slug = 'root' if assay == 'root' else 'shoot'
    measurements = {}
    for normalization, folder in TIME_FOLDERS.items():
        file = f'{slug}_measurements_{normalization}.csv'
        # Saves keep each time reference in its own folder, named by the tab's label before December 2026;
        # older saves still have the files side by side.
        path = next((path for path in (save / folder / file, save / TIME_REFERENCES[normalization] / file,
                                       save / file) if path.exists()), None)
        if path is not None:
            # Older saves name the column group.
            table = pd.read_csv(path).rename(columns={'group_name': 'group'})
            table['group'] = _with_condition(table['group'].astype(str), table)
            measurements[normalization] = table
    if not measurements:
        raise ValueError(f'{save.name} has no {slug} measurement files.')
    rows = measurements.get(SINCE_FRAME, next(iter(measurements.values())))
    seeds = rows[['plate_id', 'seed_id', 'group']].drop_duplicates().reset_index(drop=True)
    settings = {}
    v2 = session.get('growth_change', {}).get('v2_assays', {}).get(assay, {}) if isinstance(
        session.get('growth_change'), dict) else {}
    if isinstance(v2, dict) and 'segmentation' in v2:
        settings['Segmentation settings'] = v2['segmentation']
    if 'total_components' in rows:
        settings['Parts included in the total'] = sorted(rows['total_components'].dropna().unique().tolist())
    return Source(save, name, seeds, measurements, settings)


def _with_condition(groups, table):
    """Group names with the condition from the table's condition column, if it has one: 'Col-0 · Drought'.
    Saves that keep conditions apart from group names so stay apart here; rename the groups to pool them."""
    if 'condition' not in table:
        return groups
    condition = table['condition'].fillna('').astype(str).str.strip()
    return groups.where(condition == '', groups + ' · ' + condition)


def _load_germination(save, session):
    times_path, measured_path = save / GERMINATION_PER_SEED, save / 'seed_measurements.csv'
    if not times_path.exists():
        times_path = save / 'germination_times.csv'     # its name in older saves
    if not times_path.exists() or not measured_path.exists():
        raise ValueError(f'{save.name} has no germination result files.')
    times = pd.read_csv(times_path).rename(columns={'genotype': 'group_name'})   # older saves say genotype
    if 'excluded' in times:     # seeds left out of the analysis in the seed table
        times = times[~times['excluded'].astype(str).str.lower().isin(('true', '1', '1.0'))]
    measured = pd.read_csv(measured_path)
    usable = measured[measured['area_px'].notna()]
    spans = usable.groupby(['plate_id', 'seed_id'])['elapsed_h'].agg(start_h='min', end_h='max').reset_index()
    seeds = times.merge(spans, on=['plate_id', 'seed_id'], how='inner')
    reported = seeds['t_confirmed_h'].where(seeds['t_confirmed_h'].notna(), seeds['t_earliest_h'])
    germinated = seeds['germinated'].astype(str).str.lower().isin(('true', '1', '1.0'))
    seeds = pd.DataFrame({
        'plate_id': seeds['plate_id'], 'seed_id': seeds['seed_id'],
        'group': _with_condition(seeds['group_name'].fillna('').replace('', 'Unassigned'), seeds),
        'start_h': seeds['start_h'], 'end_h': seeds['end_h'],
        'germinated': germinated & reported.notna(),
        'germination_h': reported.where(germinated),
    })
    params = session.get('germination_params') if isinstance(session.get('germination_params'), dict) else {}
    settings = {'Consecutive frames to confirm': params.get('persist_n'),
                'Minimum perimeter (× baseline)': params.get('perim_thresh')}
    used = {json.dumps(result.get('settings', {}).get('segmentation'), sort_keys=True)
            for result in (session.get('germination_results') or {}).values() if isinstance(result, dict)}
    if used:
        settings['Seed mask settings'] = sorted(json.loads(value) or 'defaults before these settings'
                                                for value in used) if len(used) > 1 else json.loads(used.pop())
    return seeds.reset_index(drop=True), settings


class Selection:
    """Which plates and groups go into the combined analysis, what they are called, with undo."""

    def __init__(self, sources):
        self.sources = list(sources)
        self.rows = {}      # (experiment, plate, original group) -> {'include', 'name', 'seeds'}
        for source in self.sources:
            counts = source.seeds.groupby(['plate_id', 'group']).size()
            for (plate, group), seeds in counts.items():
                self.rows[(source.name, str(plate), str(group))] = {
                    'include': True, 'name': str(group), 'seeds': int(seeds)}
        self._history = []

    def keys(self):
        return sorted(self.rows)

    def can_undo(self):
        return bool(self._history)

    def _remember(self, description):
        self._history.append((description, {key: dict(row) for key, row in self.rows.items()}))

    def undo(self):
        """Revert the last change; returns its description, or None if there was none."""
        if not self._history:
            return None
        description, self.rows = self._history.pop()
        return description

    def rename(self, keys, name):
        name = name.strip()
        keys = [key for key in keys if key in self.rows and self.rows[key]['name'] != name]
        if not name or not keys:
            return False
        self._remember(f'rename to “{name}”')
        for key in keys:
            self.rows[key]['name'] = name
        return True

    def set_included(self, keys, include):
        keys = [key for key in keys if key in self.rows and self.rows[key]['include'] != include]
        if not keys:
            return False
        self._remember('include' if include else 'exclude')
        for key in keys:
            self.rows[key]['include'] = include
        return True

    def merged_with(self, name):
        """Included rows that a group with this name would contain."""
        return [key for key, row in self.rows.items() if row['include'] and row['name'] == name]

    def summary(self):
        """One entry per combined group: seeds, plates and experiments, in name order."""
        groups = {}
        for (experiment, plate, _), row in self.rows.items():
            if row['include']:
                entry = groups.setdefault(row['name'], {'seeds': 0, 'plates': set(), 'experiments': set()})
                entry['seeds'] += row['seeds']
                entry['plates'].add((experiment, plate))
                entry['experiments'].add(experiment)
        return [{'group': name, 'seeds': entry['seeds'], 'plates': len(entry['plates']),
                 'experiments': len(entry['experiments'])} for name, entry in sorted(groups.items())]


def _hours(span):
    return f'{span[0]:.0f}–{span[1]:.0f} h'


def _active(sources, selection):
    included = {experiment for (experiment, _, _), row in selection.rows.items() if row['include']}
    return [source for source in sources if source.name in included]


def duration_spans(sources, selection, assay, normalization=None):
    """Experiment name -> (first, last) hour, for the experiments that take part."""
    spans = {source.name: source.duration(None if assay == 'germination' else normalization)
             for source in _active(sources, selection)}
    return {name: span for name, span in spans.items() if span is not None}


def durations_differ(spans):
    ends = [span[1] for span in spans.values()]
    return len(ends) > 1 and max(ends) - min(ends) > max(1.0, 0.05 * max(ends))


def duration_message(spans, assay):
    """(what differs, what it means) for time-lapses of different length."""
    shortest = min(spans, key=lambda name: spans[name][1])
    longer = [name for name, span in spans.items() if span[1] > spans[shortest][1] + 1]
    covered = '; '.join(f'{name} covers {_hours(span)}' for name, span in spans.items())
    if assay == 'germination':
        consequence = (f'Seeds that had not germinated when a time-lapse ended count as not germinated '
                       f'at that time, so the curves remain correct; after {spans[shortest][1]:.0f} h '
                       f'they rest on {", ".join(longer)} only.')
    else:
        consequence = (f'After {spans[shortest][1]:.0f} h, group means include only '
                       f'{", ".join(longer)}, which can make curves jump.')
    return f'Time-lapses differ in length: {covered}.', consequence


def warnings(sources, selection, assay, normalization=None):
    """Plain-language problems with combining these results, most important first."""
    found = []
    active = _active(sources, selection)
    if assay != 'germination':
        label = NORMALIZATIONS[normalization].lower()
        missing = [source.name for source in active if normalization not in source.measurements]
        if missing:
            found.append(f'No results normalized to {label} in {", ".join(missing)}. In the '
                         f'{ASSAYS[assay].lower()} tab there, choose this time reference and save the results again'
                         f'{" (it needs germination tracking first)" if normalization == SINCE_GERMINATION else ""}, '
                         'or switch the time axis. These experiments are left out until then.')
    spans = duration_spans(sources, selection, assay, normalization)
    if durations_differ(spans):
        found.append(' '.join(duration_message(spans, assay)))
    for label in sorted({label for source in active for label in source.settings}):
        values = {source.name: json.dumps(source.settings.get(label), sort_keys=True) for source in active}
        if len(set(values.values())) > 1:
            detail = '; '.join(f'{name}: {_describe(source.settings.get(label))}'
                               for name, source in ((s.name, s) for s in active))
            found.append(f'Settings differ between experiments: {label} ({detail}). Pooled results then mix '
                         'measurements made in different ways.')
    single = [entry['group'] for entry in selection.summary() if entry['plates'] == 1]
    if single:
        found.append(f'On a single plate: {", ".join(single)}. Differences involving these groups cannot be '
                     'separated from plate effects.')
    return found


def _describe(value):
    if value is None:
        return 'not recorded'
    if isinstance(value, dict):
        return ', '.join(f'{key} {item}' for key, item in value.items())
    if isinstance(value, list):
        return ' / '.join(_describe(item) for item in value)
    return str(value)


def combined_rows(sources, selection, assay, normalization=None):
    """The included data with experiment, plate, original_group and the combined group name.

    Plate ids are prefixed with the experiment so plates of different SPIROs never collide.
    """
    frames = []
    for source in sources:
        table = source.seeds if assay == 'germination' else source.measurements.get(normalization)
        if table is None or table.empty:
            continue
        table = table.copy()
        keys = list(zip([source.name] * len(table), table['plate_id'].astype(str), table['group'].astype(str)))
        rows = [selection.rows.get(key) for key in keys]
        keep = np.array([row is not None and row['include'] for row in rows], dtype=bool)
        if not keep.any():
            continue
        table.insert(0, 'experiment', source.name)
        table.insert(1, 'source_plate', table['plate_id'].astype(str))
        table['plate_id'] = source.name + ' · ' + table['source_plate']
        table.insert(3, 'original_group', table['group'].astype(str))
        table['group'] = [row['name'] if row else '' for row in rows]
        frames.append(table[keep])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def unique_names(sources):
    """Give experiments with the same name distinct labels (name, name (2), …)."""
    seen = {}
    for source in sources:
        base = source.name
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            source.name = f'{base} ({seen[base]})'
    return sources


# ── combined analysis ────────────────────────────────────────────────────

def default_colors(order, existing=None):
    """Keep colours already given; new groups take the next unused palette colour."""
    colors = {name: color for name, color in (existing or {}).items() if name in order}
    free = [color for color in COLORS if color not in colors.values()] or list(COLORS)
    for index, name in enumerate(name for name in order if name not in colors):
        colors[name] = free[index % len(free)]
    return colors


def limit_to(rows, assay, cutoff):
    """Cut every experiment at the same hour (the end of the shortest time-lapse)."""
    if cutoff is None or rows.empty:
        return rows
    rows = rows.copy()
    if assay == 'germination':
        late = rows['germinated'] & (rows['germination_h'] > cutoff)
        rows.loc[late, 'germinated'] = False
        rows.loc[late, 'germination_h'] = np.nan
        rows['end_h'] = rows['end_h'].clip(upper=cutoff)
        return rows[rows['start_h'] <= cutoff].reset_index(drop=True)
    return rows[~(rows['hours_from_reference'] > cutoff)].reset_index(drop=True)


def _describe_values(values):
    n = len(values)
    return dict(n=n, mean=float(np.mean(values)) if n else None,
                std_dev=float(np.std(values, ddof=1)) if n >= 2 else None,
                sem=float(np.std(values, ddof=1) / np.sqrt(n)) if n >= 2 else None,
                median=float(np.median(values)) if n else None,
                min=float(np.min(values)) if n else None, max=float(np.max(values)) if n else None)


def experiment_colors(names):
    return {name: COLORS[(index + 3) % len(COLORS)] for index, name in enumerate(names)}


# Germination: Kaplan–Meier, so seeds of a shorter time-lapse are censored, not counted as failures.

def km_curve(seeds):
    """(hours, % germinated); seeds that never germinated are censored at their last usable frame."""
    if seeds.empty:
        return np.array([]), np.array([])
    start = seeds['start_h'].to_numpy(float)
    germinated = seeds['germinated'].to_numpy(bool)
    end = np.where(germinated, seeds['germination_h'].to_numpy(float), seeds['end_h'].to_numpy(float))
    survival, x, y = 1.0, [start.min()], [0.0]
    for time in np.unique(end[germinated]):
        at_risk = ((start <= time) & (end >= time)).sum()
        if at_risk:
            survival *= 1 - (germinated & (end == time)).sum() / at_risk
        x.append(time)
        y.append(100 * (1 - survival))
    x.append(end.max())
    y.append(y[-1])
    return np.asarray(x), np.asarray(y)


def germination_t50(rows, order):
    """The T50 table of the germination tab for the combined seeds: Coolbear T50 with its 95% CI, final
    germination and the bootstrap comparison letters, one row per group."""
    events = {}
    for group in order:
        seeds = rows[rows['group'] == group]
        if not seeds.empty:
            end = seeds['germination_h'].where(seeds['germinated'], seeds['end_h'])
            events[group] = list(zip(seeds['start_h'].astype(float), end.astype(float), seeds['germinated']))
    table = {row['group_name']: row for row in germination_t50_table(events)} if events else {}
    return [table[group] for group in order if group in table]


def germination_statistics(rows, order, plates=False):
    """One row per group: counts, final germination, germination times of germinated seeds and Tukey HSD letters.

    Tukey compares germination times of germinated seeds, or plate means of them with plates=True. T50 is in
    germination_t50.
    """
    stats, samples = [], {}
    for group in order:
        seeds = rows[rows['group'] == group]
        if seeds.empty:
            continue
        _, y = km_curve(seeds)
        germinated = seeds[seeds['germinated']]
        values = (germinated.groupby('plate_id')['germination_h'].mean() if plates
                  else germinated['germination_h']).to_numpy(float)
        samples[group] = values
        described = _describe_values(germinated['germination_h'].to_numpy(float))
        stats.append(dict(
            group=group, seeds=len(seeds), plates=seeds['plate_id'].nunique(),
            experiments=seeds['experiment'].nunique(), germinated=len(germinated),
            final_germination_pct=100 * len(germinated) / len(seeds), km_germinated_pct=float(y[-1]),
            observed_until_h=float(seeds['end_h'].max()),
            mean_germination_h=described['mean'], std_dev_h=described['std_dev'], sem_h=described['sem'],
            median_germination_h=described['median'], min_germination_h=described['min'],
            max_germination_h=described['max'], compared_unit='plate means' if plates else 'seeds',
            n_compared=len(values), single_plate=seeds['plate_id'].nunique() == 1))
    letters = tukey_letters(samples)
    for row in stats:
        row['tukey_hsd_cld'] = letters.get(row['group'], '')
    return stats


def germination_chart(rows, order, colors):
    fig, ax = _figure('Germination for all groups', 'Germinated (%)', 'Elapsed time (h)')
    for group in order:
        seeds = rows[rows['group'] == group]
        if not seeds.empty:
            x, y = km_curve(seeds)
            ax.step(x, y, where='post', color=colors[group], linewidth=2, label=f'{group} (n = {len(seeds)})')
    _finish(ax, ylim=(-2, 102))
    return fig


def germination_group_chart(rows, group, experiments):
    """One group: each experiment separately (to spot batch effects) and pooled."""
    seeds = rows[rows['group'] == group]
    fig, ax = _figure(f'Germination for {group} · By experiment', 'Germinated (%)', 'Elapsed time (h)')
    palette = experiment_colors(experiments)
    for experiment, part in seeds.groupby('experiment', sort=False):
        x, y = km_curve(part)
        ax.step(x, y, where='post', color=palette.get(experiment, '#aaaaaa'), linewidth=1.5, alpha=.9,
                label=f'{experiment} (n = {len(part)})')
    if seeds['experiment'].nunique() > 1:
        x, y = km_curve(seeds)
        ax.step(x, y, where='post', color=_chart_foreground(), linewidth=2.5, linestyle='--', zorder=1,
                label=f'Pooled (n = {len(seeds)})')
    _finish(ax, ylim=(-2, 102))
    return fig


def germination_time_chart(stats, order, colors):
    fig, ax = _figure('Germination time of germinated seeds · Mean ± SD', 'Germination time (h)', '')
    lookup = {row['group']: row for row in stats}
    groups = [group for group in order if group in lookup]
    for index, group in enumerate(groups):
        row = lookup[group]
        if not row['germinated']:
            continue
        error = row['std_dev_h'] or 0
        ax.bar(index, row['mean_germination_h'], width=.7, yerr=error or None, capsize=4, color=colors[group],
               error_kw=dict(ecolor=_chart_foreground()))
        if row['tukey_hsd_cld']:
            ax.annotate(row['tukey_hsd_cld'], (index, row['mean_germination_h'] + error), xytext=(0, 5),
                        textcoords='offset points', ha='center', va='bottom', color=_chart_foreground())
    ax.set_xticks(range(len(groups)), labels=[f'{group}\n{lookup[group]["germinated"]}/{lookup[group]["seeds"]} '
                                              'germinated' for group in groups])
    ax.margins(y=.12)
    _finish(ax, ylim=(0, None), legend=False)
    return fig


# Growth: per-seed tracks aligned to a common time grid.

def growth_tracks(rows, metric):
    if metric not in rows:
        return {}
    data = rows[rows['hours_from_reference'].notna()]
    return _seed_series(data.to_dict('records'), lambda r: None if pd.isna(r[metric]) else float(r[metric]),
                        lambda r: float(r['hours_from_reference']), lambda r: (r['plate_id'], r['group'], r['seed_id']),
                        excluded=lambda r: _growth_measurement_excluded(r, metric)
                        or (r.get('root_overlap') is True and pd.isna(r[metric])),
                        keep_missing=metric == LATERAL_ROOT_COUNT, daylight_only=metric in SHOOT_COLOUR_METRICS)


def growth_metrics(rows, metrics):
    """The metrics (key -> label) that have any measurement in the combined data."""
    return {key: label for key, label in metrics.items() if key in rows and rows[key].notna().any()}


def growth_curves(tracks, metric, order):
    """Group statistics at each point on the common time grid."""
    return _group_curve_records(tracks, metric, order)


def growth_endpoints(tracks, metric, order, plates=False):
    """Descriptive statistics and Tukey HSD letters at available 24-hour endpoints."""
    output = []
    discrete = metric == LATERAL_ROOT_COUNT
    for hour in _endpoint_hours(tracks, discrete=discrete):
        values = {}
        for (plate, group, _), value in _endpoint_observations(tracks, hour, discrete=discrete):
            values.setdefault(group, {}).setdefault(plate, []).append(value)
        samples = {group: np.asarray([np.mean(v) for v in values[group].values()] if plates
                                     else [item for v in values[group].values() for item in v])
                   for group in order if group in values}
        if not samples:
            continue
        letters = tukey_letters(samples)
        for group in order:
            described = _describe_values(samples.get(group, np.array([])))
            output.append(dict(metric=metric, group=group, hours_from_reference=hour,
                               unit='plate means' if plates else 'seeds', plates=len(values.get(group, {})),
                               **described, tukey_hsd_cld=letters.get(group, '')))
    return output


def growth_chart(tracks, label, normalization, order, colors, *, metric=None):
    """All groups, drawn as in the root and shoot tabs, with the combined order and colours."""
    return assay_chart(tracks, label, TIME_REFERENCES[normalization], groups=order, metric=metric, colors=colors)


def growth_group_chart(tracks, group, label, xlabel, experiment_of, experiments, *, metric=None):
    """One group: the mean of each experiment separately (to spot batch effects) and pooled."""
    fig, ax = _figure(f'{metric_name(label)} for {group} · By experiment · Mean and 95% CI', label, xlabel)
    mine = {key: track for key, track in tracks.items() if key[1] == group}
    if mine:
        discrete = metric == LATERAL_ROOT_COUNT
        grid, palette = _change_grid(mine, discrete=discrete), experiment_colors(experiments)
        present = [name for name in experiments if any(experiment_of[key[0]] == name for key in mine)]
        for name in present:
            part = {key: track for key, track in mine.items() if experiment_of[key[0]] == name}
            count, mean, lower, upper = _group_curve(part, group, grid, discrete=discrete)
            if count.any():
                ax.plot(grid, mean, color=palette[name], linewidth=1.5, label=f'{name} (n = {len(part)})')
                ax.fill_between(grid, lower, upper, where=count >= 3, color=palette[name], alpha=.15)
        if len(present) > 1:
            count, mean, _, _ = _group_curve(mine, group, grid, discrete=discrete)
            ax.plot(grid, mean, color=_chart_foreground(), linewidth=2.5, linestyle='--', zorder=1,
                    label=f'Pooled (n = {len(mine)})')
    _finish(ax, ylim=(0, None))
    return fig


def endpoint_chart(endpoints, metric, metrics, time_label, order, plates=False):
    return endpoint_figure(endpoints, metric, 'hours_from_reference', metrics, time_label, order,
                           unit='plate averages' if plates else 'seedlings')


# ── saving ───────────────────────────────────────────────────────────────

def km_table(rows, order):
    """Kaplan–Meier steps per group, pooled and per experiment."""
    output = []
    for group in order:
        seeds = rows[rows['group'] == group]
        parts = [('All experiments', seeds)] + list(seeds.groupby('experiment', sort=False))
        for experiment, part in parts if seeds['experiment'].nunique() > 1 else parts[:1]:
            x, y = km_curve(part)
            output.extend(dict(group=group, experiment=experiment, hours=float(hour), germinated_pct=float(pct),
                               seeds=len(part)) for hour, pct in zip(x, y))
    return output


@white_chart_exports()
def write_combined(out, built, order, colors, summary, recipe, tick=lambda done, total: None):
    """Write data, statistics, charts (PNG and PDF), a summary and the recipe into the folder out."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows, plates, experiments = built['rows'], built['plates'], built['experiments']
    groups = [group for group in order if group in set(rows['group'])]
    tables, charts = {}, []
    # Chart and file names follow the germination, root and shoot tabs.
    if built['assay'] == 'germination':
        tables['combined_germination_data.csv'] = rows
        tables['germination_T50_per_group.csv'] = pd.DataFrame(germination_t50(rows, groups))
        tables['germination_time_statistics.csv'] = pd.DataFrame(germination_statistics(rows, groups, plates))
        tables['germination_curves.csv'] = pd.DataFrame(km_table(rows, groups))
        stats = tables['germination_time_statistics.csv'].to_dict('records')
        charts += [('Germination for all groups', lambda: germination_chart(rows, groups, colors)),
                   ('Germination time of germinated seeds', lambda: germination_time_chart(stats, groups, colors))]
        charts += [(f'Germination for group {file_name(group)} by experiment',
                    lambda group=group: germination_group_chart(rows, group, experiments)) for group in groups]
    else:
        slug, normalization = built['assay'], built['normalization']
        xlabel = f'Hours since {NORMALIZATIONS[normalization].lower()}'
        tables[f'combined_{slug}_measurements_{normalization}.csv'] = rows
        curves, endpoints = [], []
        for metric, label in built['metrics'].items():
            tracks = growth_tracks(rows, metric)
            curves += growth_curves(tracks, metric, groups)
            ends = growth_endpoints(tracks, metric, groups, plates)
            endpoints += ends
            name = file_name(metric_name(label))
            charts += [(f'{name} for all groups', lambda t=tracks, l=label, m=metric: growth_chart(
                            t, l, normalization, groups, colors, metric=m)),
                       (f'{name} at 24-hour intervals', lambda e=ends, m=metric: endpoint_chart(
                           e, m, built['metrics'], xlabel, groups, plates))]
            charts += [(f'{name} for group {file_name(group)} by experiment',
                        lambda t=tracks, l=label, g=group, m=metric: growth_group_chart(
                            t, g, l, xlabel, built['experiment_of'], experiments, metric=m)) for group in groups]
        tables[f'{slug}_curve_statistics_{normalization}.csv'] = pd.DataFrame(curves)
        tables[f'{slug}_endpoint_statistics_{normalization}.csv'] = pd.DataFrame(endpoints)
    total, done = len(tables) + len(charts) + 1, 0

    def step():
        nonlocal done
        done += 1
        tick(done, total)

    for name, table in tables.items():
        # The combined group is called group_name, as in the files of each experiment.
        table.rename(columns={'group': 'group_name'}).to_csv(out / name, index=False)
        step()
    charts_dir = out / 'charts'
    charts_dir.mkdir()
    for stem, make in charts:
        figure = make()
        figure.savefig(charts_dir / f'{stem}.png')
        figure.savefig(charts_dir / f'{stem}.pdf')
        step()
    (out / 'summary.txt').write_text(summary, encoding='utf-8')
    (out / 'recipe.json').write_text(json.dumps(recipe, indent=2, ensure_ascii=False), encoding='utf-8')
    step()
    return out


def summary_text(built, sources, selection, order, warnings_found, created):
    """A plain-text account of what was combined and how."""
    rows, assay = built['rows'], built['assay']
    lines = [f'SPIRO combined analysis · {ASSAYS[assay]}', f'Created {created}', '']
    if assay != 'germination':
        lines.append(f'Time measured from: {NORMALIZATIONS[built["normalization"]].lower()}')
    if built['cutoff'] is not None:
        lines.append(f'Limited to the shortest time-lapse: data after {built["cutoff"]:.1f} h were left out'
                     + (' (later germination counted as not germinated by then).' if assay == 'germination' else '.'))
    unit = 'plate averages' if built['plates'] else 'individual seeds'
    if assay == 'germination':
        lines += ['T50 (Coolbear et al. 1984): time to half of the seeds that germinate, compared between groups '
                  'by resampling seeds 2,000 times (Holm-adjusted, α = 0.05), as in the germination tab.',
                  f'Germination times of germinated seeds compare {unit}: Tukey HSD (α = 0.05).']
    else:
        lines.append(f'Statistics compare {unit}: Tukey HSD (α = 0.05).')
    lines += ['Groups sharing a letter do not differ.', '', 'Experiments']
    used = set(rows['experiment'])
    for source in sources:
        lines.append(f'  {source.name}: results saved {saved_at(source.save)} ({source.save})'
                     + ('' if source.name in used else ' · not used'))
    lines += ['', 'Groups (seeds / plates / experiments)']
    entries = {entry['group']: entry for entry in selection.summary()}
    for group in order:
        if group in entries and group in set(rows['group']):
            entry = entries[group]
            lines.append(f'  {group}: {entry["seeds"]} / {entry["plates"]} / {entry["experiments"]}'
                         + (' · single plate' if entry['plates'] == 1 else ''))
    renamed = [f'  {experiment} · {plate}: {original} → {row["name"]}'
               for (experiment, plate, original), row in sorted(selection.rows.items())
               if row['include'] and row['name'] != original]
    excluded = [f'  {experiment} · {plate}: {original}'
                for (experiment, plate, original), row in sorted(selection.rows.items()) if not row['include']]
    lines += ['', 'Renamed'] + (renamed or ['  none'])
    lines += ['', 'Excluded'] + (excluded or ['  none'])
    lines += ['', 'Warnings'] + ([f'  {line}' for line in warnings_found] or ['  none'])
    return '\n'.join(lines) + '\n'


# ── reusing settings of saved analyses ───────────────────────────────────

def saved_settings(path, assay):
    """Segmentation (and, for germination, tracking) settings from a saved analysis.

    path may be a settings.json or session.json file, or a saved results folder holding one.
    """
    path = Path(path)
    files = [saved_file(path, 'settings.json'), saved_file(path, 'session.json')] if path.is_dir() else [path]
    for file in files:
        if not file.is_file():
            continue
        try:
            data = json.loads(file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            raise ValueError(f'{file.name} could not be read.')
        if not isinstance(data, dict):
            continue
        if data.get('format') == SETTINGS_FORMAT:
            if data.get('assay') != assay:
                raise ValueError(f'These are {ASSAYS.get(data.get("assay"), "other").lower()} settings, '
                                 f'not {ASSAYS[assay].lower()} settings.')
            return data
        if assay == 'germination':
            params = data.get('germination_params') if isinstance(data.get('germination_params'), dict) else {}
            if params or 'seed_segmentation' in data:
                return {'segmentation': data.get('seed_segmentation') or dict(SEED_SEGMENTATION_LEGACY),
                        'germination': {key: params[key] for key in ('persist_n', 'perim_thresh') if key in params}}
        else:
            change = data.get('growth_change') if isinstance(data.get('growth_change'), dict) else {}
            setup = (change.get('v2_assays') or {}).get(assay)
            if isinstance(setup, dict) and isinstance(setup.get('segmentation'), dict):
                return {'segmentation': setup['segmentation']}
    raise ValueError(f'No saved {ASSAYS[assay].lower()} settings were found there.')


def _finish(ax, ylim=None, legend=True):
    if not ax.lines and not ax.patches:
        ax.text(.5, .5, 'No usable measurements', transform=ax.transAxes, ha='center', color=_chart_foreground())
    if ylim:
        ax.set_ylim(*ylim)
    if legend:
        _legend(ax)
