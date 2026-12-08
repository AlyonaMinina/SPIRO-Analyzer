"""SPIRO Analyzer (OpenCV) v1. Start it with `python spiro_analyzer_openCV_v1.py`."""

import gzip
import hashlib
import json
import pickle
import math
import re
import sys
import threading
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import cv2
import numpy as np
import pandas as pd

from spiro_assays_v2 import (GERMINATION, LATERAL_ROOT_COUNT, ROOT_LAYERS, ROOT_METRICS, ROOT_TOTAL_COMPONENTS,
                            SELECTED_FRAME, SHOOT_LAYERS, SHOOT_METRICS, assay_chart, assay_crossing_estimates, assay_endpoints,
                            assay_night_fills, assay_statistics, assay_tracks, load_growth_normalization, metric_name,
                            night_spans, selected_system_total, track_identities)
from spiro_growth import SHOOT_COLOUR_METRICS, night_gap_fills
from spiro_charts import condition_panels, endpoint_figure, file_name, white_chart_exports
from spiro_combine import (ASSAY_FOLDERS, ASSAYS, NORMALIZATIONS, PARAMETERS, RECIPE_FORMAT, SESSION_FOLDER, SETTINGS_FORMAT,
                           SINCE_GERMINATION, STACKS_FOLDER, Selection, _save_assay, combined_rows, default_colors,
                           duration_message, duration_spans, durations_differ, endpoint_chart, experiment_folder,
                           find_saves, germination_chart, germination_group_chart, germination_statistics,
                           germination_time_chart, growth_chart, growth_endpoints, growth_group_chart, growth_metrics,
                           growth_plate_coverage, growth_tracks, latest_session, limit_to, load_source, saved_at,
                           saved_file, saved_settings, stamped_saves, summary_text, unique_names, warnings as combine_warnings,
                           write_combined)
from spiro_data import DISPLAY_SCALE, count_frames, load_display, load_full
from spiro_drift import (MOVIE_FPS, MOVIE_MAX_SIDE, STACK_FORMATS, apply_warp, export_drift_stacks,
                         night_grayscale_bgr, scale_warp)
from PIL import Image, ImageFilter

from spiro_growth import (GROWTH_SEGMENTATION_DEFAULTS, LOCAL_MEDIAN, ROLLING_BALL, ROOT_SEGMENTATION_DEFAULTS,
                          GrowthMeasurement, GrowthOverlay, _foreground, _length_in_cm, traced_root_pixels, track_growth)
from spiro_growth_debug import growth_debug_steps, write_growth_debug
from spiro_base import (ACCENT, BG, FG, GREEN, PANEL, ROI_OUTLINE, SEED_TABLE_VIEW, SELECTED, UI_FONT, GradientBar, UI_FONT_BOLD,
                       UI_FONT_SM, YELLOW, RoundedButton, SpiroBase,
                       _preview_geometry, _preview_zoom, cv2pil, piltk, playback_delay, rounded_piltk,
                       ask_label, respell, tidy_label, unique_labels)
from spiro_info import INFO_TOPICS
import spiro_live
from spiro_live import LIVE_CHART_VIEW, GrowthHost, LivePanel
from spiro_seeds import (DEFAULT_PERIM_THRESH, DEFAULT_PERSIST_N, SEED_SEGMENTATION_DEFAULTS,
                         SEED_SEGMENTATION_LEGACY, GerminationResult, detect_seedlings_in_roi,
                         measure_seed_full, number_in_groups)
import spiro_style
from spiro_style import (HEADING, HINT, MASK_CASING, PILL, WARNING, SleekSlider, apply_sleek_theme,
                         mask_swatch, share_fonts, use_sleek_style)
from spiro_timeshift import apply_shift, describe_offset, plan_shift, update_saved_names


def _sensitivity_text(value):
    return 'Default' if value == 0 else f'{value:+.1f}'


# key, title, minimum, maximum, step, left end, right end, value text
SENSITIVITY = ('sensitivity', 'Mask sensitivity', -1, 1, .1, 'Stricter', 'Fainter tissue', _sensitivity_text)
SEED_SETTINGS = (
    SENSITIVITY,
    ('halo', 'Ignore moisture halo', 0, .5, .05, 'Keep faint glow', 'Ignore glow',
     lambda value: 'Off' if value == 0 else f'{value:.0%} of seed contrast'),
    ('smoothing', 'Seed outline smoothing', 0, 5, .5, 'Raw outline', 'Smooth outline',
     lambda value: 'Off' if value == 0 else f'{value:g}'),
)
SPECKS = ('min_speck_px', 'Remove specks smaller than', 0, 40, 1, 'Keep all', 'Larger specks',
          lambda value: 'Off' if value == 0 else f'{value:g} px')
ROOT_SETTINGS = (
    SENSITIVITY,
    ('root_edge_smoothing', 'Root edge smoothing', 0, 1, .1, 'Raw edges', 'Smoother edges',
     lambda value: 'Off' if value == 0 else f'{value:g} px'),
    ('background_scale', 'Background scale', .6, 1.8, .1, 'Local shading', 'Broad shading',
     lambda value: 'Default' if value == 1 else f'{value:g}×'),
    ('rolling_ball_radius_px', 'Rolling ball radius', 24, 128, 4, 'Local shading', 'Broad shading',
     lambda value: f'{value:g} px'),
    SPECKS,
    ('min_side_root_frames', 'Keep lateral/adventitious roots seen in', 1, 20, 1, 'Keep all', 'More frames',
     lambda value: 'All frames' if value <= 1 else f'≥ {value:g} frames'),
    ('tip_zone_mm', 'Growing tip zone', .5, 5, .5, 'Short', 'Long', lambda value: f'{value:g} mm'),
    ('crown_zone_mm', 'Upper root moved by the shoot', 0, 40, 1, 'None', 'Long',
     lambda value: 'Off' if value == 0 else f'{value:g} mm'),
    ('max_growth_mm_h', 'Maximum root growth', .1, 2, .1, 'Slow', 'Fast', lambda value: f'{value:g} mm/h'),
    ('lateral_tip_gap_mm', 'No new laterals near the primary tip', 0, 30, 1, 'Anywhere', 'Far from tip',
     lambda value: 'Off' if value == 0 else f'within {value:g} mm'),
    ('lateral_min_growth_mm', 'Laterals must grow in their first 24 h', 0, 3, .1, 'Keep all', 'More growth',
     lambda value: 'Off' if value == 0 else f'≥ {value:g} mm'),
)
# Earlier defaults whose meaning changed: a saved session holding one gets the
# current default. The crown zone was the moved top (3 mm); it is now the upper
# root left out when judging whether a new trace is the same root.
REPLACED_DEFAULTS = {'crown_zone_mm': 3.0}
# Settings that only apply with the time-lapse constraints switched on.
CONSTRAINT_SETTINGS = {'min_side_root_frames', 'tip_zone_mm', 'crown_zone_mm', 'max_growth_mm_h',
                       'lateral_tip_gap_mm', 'lateral_min_growth_mm', 'lateral_landmarks'}
SHOOT_SETTINGS = (
    SENSITIVITY,
    ('green_sensitivity', 'Green tissue sensitivity', -1, 1, .1, 'Clearly green', 'Pale or yellowing',
     _sensitivity_text),
    SPECKS,
)
# Settings always shown; every other one sits in the collapsed Advanced settings section.
BASIC_SETTINGS = {'sensitivity', 'green_sensitivity', 'min_speck_px', 'growth_constraints', 'halo', 'smoothing'}
# On/off settings shown as checkboxes below the sliders.
TOGGLE_SETTINGS = {'growth_constraints': 'Apply time-lapse constraints (roots cannot shrink or vanish)',
                   'lateral_landmarks': 'Use lateral roots as landmarks for the primary root'}
ROOT_ANCHOR_DETECTOR_VERSION = 8   # 8: no stemless seed blobs away from the seedling row; 7: no anchors beside pen marks; 6: shoot specks on a root don't pull the anchor down

GROUP_ROWS = 8      # the group list grows to this many rows before it scrolls

# Tracking results kept on disk per plate (in the experiment's analysis folder), so a crash or closing the
# Analyzer costs no re-tracking. Raise the version when the cached result's layout changes.
TRACKING_CACHE_FOLDER = '.tracking cache'
TRACKING_CACHE_VERSION = 1
_CODE_VERSION = []


def tracking_code_version():
    """A digest of the tracking code: results tracked by older code are never reused."""
    if not _CODE_VERSION:
        _CODE_VERSION.append(hashlib.sha1(Path(track_growth.__code__.co_filename).read_bytes()).hexdigest())
    return _CODE_VERSION[0]


def _full_resolution_view(full, display_shape, interior, scale, crop, size):
    """Render the view that _preview_geometry produced from the preview, from the full-resolution image."""
    rows, cols = interior
    zx, zy = scale * display_shape[1] / full.shape[1], scale * display_shape[0] / full.shape[0]
    ox, oy = cols.start * scale + crop[0], rows.start * scale + crop[1]
    width, height = size
    if zx < 1 and zy < 1:
        # Shrinking: average the source pixels instead of sampling them.
        x0, y0 = int(ox / zx), int(oy / zy)
        x1, y1 = math.ceil((ox + width) / zx), math.ceil((oy + height) / zy)
        region = full[max(0, y0):y1, max(0, x0):x1]
        if region.size:
            return cv2.resize(region, (width, height), interpolation=cv2.INTER_AREA)
    matrix = np.float32([[zx, 0, -ox], [0, zy, -oy]])
    return cv2.warpAffine(full, matrix, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _write_debug_bundle(path, rows, plates, image_loader, scale, progress=None):
    """progress() is called growth_debug_steps(rows, plates) times, unless writing fails."""
    try:
        write_growth_debug(path, rows, plates, image_loader, scale, progress)
    except (OSError, ValueError, cv2.error) as error:
        path.unlink(missing_ok=True)
        path.with_name(f'{path.stem}_error.txt').write_text(str(error), encoding='utf-8')


class _HoverChart(tuple):
    """A rasterized chart (image, axes bounds, x limits) with its hover labels."""
    hover = None


def _chart_hover(figure, size):
    """Convert the figure's hover labels to fractions of the rendered image."""
    width, height = size
    points, point_labels, boxes, box_labels = [], [], [], []
    for ax, xy, labels, is_box in getattr(figure, 'spiro_hover', ()):
        x0, y0, x1, y1 = ax.bbox.extents
        pixels = ax.transData.transform(xy)
        if is_box:
            pixels = pixels.reshape(-1, 4)
            pixels = np.column_stack((np.clip(np.minimum(pixels[:, 0], pixels[:, 2]), x0, x1),
                                      np.clip(np.minimum(pixels[:, 1], pixels[:, 3]), y0, y1),
                                      np.clip(np.maximum(pixels[:, 0], pixels[:, 2]), x0, x1),
                                      np.clip(np.maximum(pixels[:, 1], pixels[:, 3]), y0, y1)))
            keep = np.isfinite(pixels).all(axis=1)
            boxes.append(pixels[keep][:, [0, 3, 2, 1]] / (width, height, width, height))
            box_labels.extend(label for label, kept in zip(labels, keep) if kept)
        else:
            keep = (np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= x0 - .5) & (pixels[:, 0] <= x1 + .5)
                    & (pixels[:, 1] >= y0 - .5) & (pixels[:, 1] <= y1 + .5))
            points.append(pixels[keep] / (width, height))
            point_labels.extend(label for label, kept in zip(labels, keep) if kept)
    if not point_labels and not box_labels:
        return None
    # Image rows run downwards; matplotlib's display y runs upwards.
    points = np.vstack(points) if points else np.empty((0, 2))
    points[:, 1] = 1 - points[:, 1]
    boxes = np.vstack(boxes) if boxes else np.empty((0, 4))
    boxes[:, [1, 3]] = 1 - boxes[:, [1, 3]]
    return points, point_labels, boxes, box_labels


def _show_chart_hover(canvas, event, reach=12, pad=8):
    canvas.delete('chart_hover')
    state = getattr(canvas, '_chart_hover', None)
    if not state or not canvas.find_withtag(state[0]):
        return
    _, left, top, width, height, (points, point_labels, boxes, box_labels) = state
    scale = (width, height)
    text = None
    if len(points):
        xy = points * scale + (left, top)
        distance = ((xy - (event.x, event.y)) ** 2).sum(axis=1)
        index = int(distance.argmin())
        if distance[index] <= reach ** 2:
            text = point_labels[index]
            x, y = xy[index]
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, outline=FG, width=2, tags='chart_hover')
    if text is None and len(boxes):
        corners = boxes * (*scale, *scale) + (left, top, left, top)
        inside = np.flatnonzero((corners[:, 0] - pad <= event.x) & (event.x <= corners[:, 2] + pad)
                                & (corners[:, 1] - pad <= event.y) & (event.y <= corners[:, 3] + pad))
        if inside.size:
            # Later boxes are drawn on top.
            index = int(inside[-1])
            text = box_labels[index]
            x0, y0, x1, y1 = corners[index]
            canvas.create_rectangle(x0 - 1, y0 - 1, x1 + 1, y1 + 1, outline=FG, width=2, tags='chart_hover')
    if text is None:
        return
    label = canvas.create_text(event.x + 14, event.y + 16, anchor='nw', text=text, fill=FG, font=UI_FONT_SM,
                               tags='chart_hover')
    x0, y0, x1, y1 = canvas.bbox(label)
    # Keep the tooltip inside the canvas, flipping it to the other side of the pointer.
    dx = event.x - 14 - x1 if x1 + 6 > canvas.winfo_width() else 0
    dy = event.y - 12 - y1 if y1 + 6 > canvas.winfo_height() else 0
    canvas.move(label, dx, dy)
    box = canvas.create_rectangle(x0 + dx - 6, y0 + dy - 4, x1 + dx + 6, y1 + dy + 4, fill=PANEL,
                                  outline='#5a5a5a', tags='chart_hover')
    canvas.tag_lower(box, label)


class StepSidebar(ttk.Frame):
    """Collapsible workflow steps with a scrollbar for the open content."""

    def __init__(self, pane):
        super().__init__(pane, padding=(8, 6))
        pane.add(self, weight=0)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.viewport = tk.Canvas(self, bg=BG, width=340, height=1, highlightthickness=0)
        self.viewport.grid(row=0, column=0, sticky='nsew')
        self.scrollbar = ttk.Scrollbar(self, orient='vertical', command=self.viewport.yview)
        self.viewport.configure(yscrollcommand=self.scrollbar.set)
        self.body = ttk.Frame(self.viewport)
        self._window = self.viewport.create_window(0, 0, window=self.body, anchor='nw')
        self._steps = {}
        self.current = None
        self._scroll_update = None
        self.viewport.bind('<Configure>', self._resize)
        self.body.bind('<Configure>', self._queue_scroll_update)
        ttk.Style(self).configure('SidebarStep.TButton', anchor='w', font=UI_FONT_BOLD)
        self._bind_wheel(self.viewport)
        self._bind_wheel(self.body)

    def step(self, title, *, on_open=None):
        section = ttk.Frame(self.body, style='Card.TFrame')
        section.pack(fill='x', pady=(0, 6))
        content = ttk.Frame(section, style='CardBody.TFrame', padding=(12, 8))

        def toggle():
            opened = not content.winfo_manager()
            self._set_open(content, opened)
            if opened and on_open is not None:
                on_open()
            if opened:
                # Settle nested widget geometry before revealing a step at the
                # bottom, where the canvas may have clipped all of its controls.
                self.update_idletasks()
                self._reveal_step(content)

        header = ttk.Button(section, text=f'{title}  ▾', style='SidebarStep.TButton', command=toggle)
        header.pack(fill='x')
        self._steps[content] = (title, header)
        section.bind('<Configure>', self._queue_scroll_update)
        content.bind('<Configure>', self._queue_scroll_update)
        for widget in (section, header, content):
            self._bind_wheel(widget)
        return content

    def _reveal_step(self, content):
        if not self.scrollbar.winfo_manager():
            return
        top = self.viewport.canvasy(0)
        available = self.viewport.winfo_height()
        start = content.master.winfo_y()
        end = start + content.master.winfo_reqheight()
        if start < top or end > top + available:
            target = min(start, end - available) if start >= top else start
            height = float(self.viewport.cget('scrollregion').split()[-1])
            self.viewport.yview_moveto(max(0, target) / height)

    def _set_open(self, content, opened):
        title, header = self._steps[content]
        if opened:
            content.pack(fill='x')
        else:
            content.pack_forget()
        # The step opened last is the one being worked in; closing it leaves none.
        current = content if opened else (None if self.current is content else self.current)
        if current is not self.current:
            self.current = current
            self.event_generate('<<StepChanged>>')
        # An open step's header is rounded only on top, so it joins its content below.
        header.configure(text=f'{title}  {"▴" if opened else "▾"}',
                         style='Open.SidebarStep.TButton' if opened else 'SidebarStep.TButton')
        self._queue_scroll_update()

    def set_enabled(self, content, enabled):
        _, header = self._steps[content]
        header.state(['!disabled'] if enabled else ['disabled'])
        if not enabled and content.winfo_manager():
            self._set_open(content, False)

    def _resize(self, event):
        self.viewport.itemconfigure(self._window, width=event.width)
        self._queue_scroll_update()

    def _queue_scroll_update(self, _event=None):
        if self._scroll_update is None:
            self._scroll_update = self.after_idle(self._sync_scrollbar)

    def _watch_children(self, widget):
        """Re-measure when any control inside a step changes size, such as a label whose text grows."""
        for child in widget.winfo_children():
            if not getattr(child, '_sidebar_watched', False):
                child._sidebar_watched = True
                child.bind('<Configure>', self._queue_scroll_update, add='+')
            self._watch_children(child)

    def _sync_scrollbar(self):
        self._scroll_update = None
        for content in self._steps:
            self._watch_children(content)
        # A clipped canvas child can retain its previous size. Measure the
        # requested heights of the open steps independently of that size.
        height = sum(header.winfo_reqheight() + 6 +
                     (content.winfo_reqheight() if content.winfo_manager() else 0)
                     for content, (_, header) in self._steps.items())
        width = self.viewport.winfo_width()
        self.viewport.itemconfigure(self._window, height=height)
        self.viewport.configure(scrollregion=(0, 0, width, height))
        if height > self.viewport.winfo_height():
            self.scrollbar.grid(row=0, column=1, sticky='ns')
        else:
            self.scrollbar.grid_remove()
            self.viewport.yview_moveto(0)

    def _bind_wheel(self, widget):
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            widget.bind(event, self._wheel)

    def _wheel(self, event):
        if self.scrollbar.winfo_manager():
            delta = getattr(event, 'delta', 0) or (1 if event.num == 4 else -1)
            self.viewport.yview_scroll(-1 if delta > 0 else 1, 'units')
            return 'break'


class GroupEditor:
    """List and edit the group rectangles of the displayed plate."""

    def __init__(self, app, panel, get_rois, save_rois, can_add, canvas, *, show=None, redraw=None, apply=None,
                 has_results=lambda: False):
        self.app, self.get_rois, self.save_rois = app, get_rois, save_rois
        self.apply = apply          # saves results again, so the exported charts and tables carry new labels
        self.has_results = has_results      # whether there are tracked results that apply would save
        self.can_add, self.canvas = can_add, canvas
        self.redraw = redraw        # draws the plate preview again, with the selected group highlighted
        self.highlighted = None
        self.edit = None
        self.toggle = None
        self.drag = None
        holder = ttk.Frame(panel, style='Panel.TFrame')
        holder.pack(fill='x')
        self.list = ttk.Treeview(holder, columns=('group', 'condition'), show='headings', height=3)
        self.list.heading('group', text='Group')
        self.list.heading('condition', text='Condition')
        self.list.column('group', width=150)
        self.list.column('condition', width=100)
        # The Condition column shows only with conditions switched on (see refresh).
        self.list.configure(displaycolumns=('group', 'condition') if app.separate_conditions.get() else ('group',))
        # The list grows with the groups up to GROUP_ROWS rows; beyond that it scrolls (see refresh).
        self.scrollbar = ttk.Scrollbar(holder, orient='vertical', command=self.list.yview)
        self.list.configure(yscrollcommand=self.scrollbar.set)
        self.list.pack(side='left', fill='x', expand=True)
        self.list.bind('<Configure>', self._split_columns, add='+')
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self.list.bind(event, self._wheel)
        self._finish_edit = None    # commits the cell being edited, if any (see edit_cell)
        # One setting for the whole experiment, shown in every assay's group step.
        self.conditions = ttk.Checkbutton(panel, text='Indicate condition separately from the group name',
                                          variable=app.separate_conditions, command=app._conditions_changed,
                                          style='Panel.TCheckbutton')
        self.conditions.pack(anchor='w', pady=(5, 0))
        app.separate_conditions.trace_add('write', lambda *_: self.refresh())
        bar = ttk.Frame(panel, style='Panel.TFrame')
        bar.pack(fill='x', pady=(5, 0))
        if show is not None:
            self.edit = tk.BooleanVar(value=False)
            self.toggle = ttk.Checkbutton(bar, text='Edit group ROIs', variable=self.edit,
                                          command=show, style='Panel.TCheckbutton')
            self.toggle.pack(side='left')
        self.delete = ttk.Button(bar, text='Remove', command=self.remove)
        self.delete.pack(side='right')
        # Shown after a name or condition changes: the charts here are already redrawn, the saved files are not.
        self.pending = ttk.Frame(panel, style='Panel.TFrame')
        self.pending_note = tk.StringVar()
        ttk.Label(self.pending, textvariable=self.pending_note, style='Sidebar.TLabel', foreground=YELLOW,
                  wraplength=260, justify='left').pack(anchor='w', fill='x')
        if apply is not None:
            RoundedButton(self.pending, text='Save results', primary=True, bg=PANEL,
                          command=self._apply).pack(fill='x', pady=(4, 0))
        self.list.bind('<<TreeviewSelect>>', self.selected)
        self.list.bind('<Delete>', self.remove)
        self.list.bind('<Double-1>', self.rename)
        self.list.bind('<Button-1>', self.clicked, add='+')
        # The highlight belongs to this step: moving on to another step releases it.
        self.panel = panel
        self.sidebar = panel
        while self.sidebar is not None and not isinstance(self.sidebar, StepSidebar):
            self.sidebar = self.sidebar.master
        if self.sidebar is not None:
            self.sidebar.bind('<<StepChanged>>', self._step_changed, add='+')
        self.update_state()

    def active(self):
        return self.sidebar is None or self.sidebar.current is self.panel

    def _step_changed(self, _event=None):
        if not self.active() and self.list.selection():
            # Clearing the selection redraws the preview without the highlight (see selected).
            self.list.selection_remove(*self.list.selection())

    def selected(self, _event=None):
        self.update_state()
        chosen = self.list.selection()
        chosen = chosen[0] if chosen else None
        if chosen != self.highlighted and self.redraw is not None:
            self.highlighted = chosen
            self.redraw()

    def highlight(self, to_canvas, pad, size):
        """Mark the group selected in the list, or being dragged, on the plate preview: a bolder outline
        and its name, so it is clear which group a resize or rename changes."""
        chosen = self.list.selection() if self.active() else ()
        dragged = self.drag[0] if self.drag is not None else None
        target = str(dragged['id']) if dragged else (chosen[0] if chosen else None)
        roi = next((r for r in self.get_rois() if str(r['id']) == target), None)
        if roi is None:
            return
        canvas = self.canvas()
        x, y, w, h = roi['rect']
        (x0, y0), (x1, y1) = to_canvas(x, y), to_canvas(x + w, y + h)
        x0, y0 = max(pad[0], x0), max(pad[1], y0)
        x1, y1 = min(pad[0] + size[0], x1), min(pad[1] + size[1], y1)
        if x1 <= x0 or y1 <= y0:
            return
        canvas.create_rectangle(x0, y0, x1, y1, outline=ROI_OUTLINE, width=3, tags='group_highlight')
        name = roi['name'] + (f' · {roi["condition"]}' if self.app.separate_conditions.get()
                              and roi.get('condition') else '')
        # At the bottom, away from the seeds along the top of a group.
        label = canvas.create_text(x0 + 8, y1 - 6, anchor='sw', text=name, fill='#ffffff', font=UI_FONT_SM,
                                   tags='group_highlight')
        left, top, right, bottom = canvas.bbox(label)
        backing = canvas.create_rectangle(left - 4, top - 2, right + 4, bottom + 2, fill='#1b1b1b',
                                          outline=ROI_OUTLINE, tags='group_highlight')
        canvas.tag_lower(backing, label)

    def update_state(self):
        locked = self.app.inputs_locked()
        if self.toggle is not None:
            self.toggle.configure(state='disabled' if locked else 'normal')
        self.conditions.configure(state='disabled' if locked else 'normal')
        self.delete.configure(state='normal' if self.list.selection() and not locked else 'disabled')
        if locked:
            self.drag = None
            self.canvas().delete('group_drag')

    def refresh(self):
        selected = self.list.selection()
        self.list.delete(*self.list.get_children())
        shown = self.app.separate_conditions.get()
        self.list.configure(displaycolumns=('group', 'condition') if shown else ('group',))
        self._split_columns()
        rois = self.get_rois()
        for roi in rois:
            self.list.insert('', 'end', iid=str(roi['id']), values=(roi['name'], roi.get('condition', '')))
        self.list.configure(height=max(3, min(len(rois), GROUP_ROWS)))
        if len(rois) > GROUP_ROWS:
            self.scrollbar.pack(side='right', fill='y')
        else:
            self.scrollbar.pack_forget()
        if selected and self.list.exists(selected[0]):
            self.list.selection_set(selected[0])
        self.update_state()

    def _wheel(self, event):
        """The wheel scrolls the list when it has rows out of view, and otherwise the sidebar, as anywhere else
        in it: never both, never neither."""
        if len(self.list.get_children()) > GROUP_ROWS:
            delta = getattr(event, 'delta', 0) or (1 if event.num == 4 else -1)
            self.list.yview_scroll(-1 if delta > 0 else 1, 'units')
        elif self.sidebar is not None:
            self.sidebar._wheel(event)
        return 'break'

    def _split_columns(self, _event=None):
        """With conditions shown, Group and Condition each take half the list, so Condition is always in view
        (a long group name may be cut; widening the sidebar shows more of it)."""
        width = self.list.winfo_width()
        if width <= 1:
            return
        if self.app.separate_conditions.get():
            half = max(40, width // 2 - 1)
            self.list.column('group', width=half, minwidth=40)
            self.list.column('condition', width=half, minwidth=40)
        else:
            self.list.column('group', width=max(40, width - 2))

    def remove(self, _event=None):
        selected = self.list.selection()
        if selected and not self.app.inputs_locked():
            self.save_rois([r for r in self.get_rois() if str(r['id']) != selected[0]])
            self.refresh()

    def rename(self, event):
        # Names and conditions only label the groups, so they stay editable after tracking and on groups
        # taken over from germination: results are kept and the charts and statistics drawn again.
        if self.app.inputs_locked():
            return
        row = self.list.identify_row(event.y)
        # The condition cell is edited in place on a single click (see clicked).
        if row and self.list.identify_column(event.x) != '#2':
            self.list.after_idle(self.edit_cell, row, 'group')

    def clicked(self, event):
        """A click on a Condition cell opens a box there to type a condition or pick one used before."""
        if (not self.app.separate_conditions.get() or self.app.inputs_locked()
                or self.list.identify_region(event.x, event.y) != 'cell'
                or self.list.identify_column(event.x) != '#2'):
            return
        row = self.list.identify_row(event.y)
        if row:
            self.list.after_idle(self.edit_cell, row, 'condition')

    def edit_cell(self, row, column):
        """Edit a Group or Condition cell in place: type, or pick a name used before from the dropdown."""
        # A cell still being edited is committed first, so a name just typed there is in this dropdown already.
        if self._finish_edit is not None:
            self._finish_edit(True)
        roi = next((r for r in self.get_rois() if str(r['id']) == row), None)
        cell = self.list.bbox(row, column)
        if roi is None or not cell:
            return
        group = column == 'group'
        known = self.app._known_group_names() if group else self.app._known_conditions()
        value = tk.StringVar(value=roi['name'] if group else roi.get('condition', ''))
        box = ttk.Combobox(self.list, textvariable=value, values=known, font=UI_FONT_SM)
        x, y, width, height = cell
        box.place(x=x, y=y, width=max(width, 90), height=height)
        box.focus_set()
        box.select_range(0, 'end')
        finished = False

        def finish(keep):
            nonlocal finished
            if finished:
                return
            finished = True
            self._finish_edit = None
            text = tidy_label(value.get())      # the typed spelling stands; see set_label
            box.destroy()
            if keep:
                self.set_label(row, 'name' if group else 'condition', text)

        def left(_event):
            # Opening the list of earlier conditions moves the focus into it; only leaving both ends editing.
            def check():
                focus = self.app.focus_get()
                if focus is None or not str(focus).startswith(str(box)):
                    finish(True)
            box.after(100, check)

        self._finish_edit = finish
        box.bind('<Return>', lambda _e: finish(True))
        box.bind('<<ComboboxSelected>>', lambda _e: finish(True))
        box.bind('<Escape>', lambda _e: finish(False))
        box.bind('<FocusOut>', left)

    def labels_changed(self, what):
        """After a rename of tracked groups, offer to save: the charts in the window follow at once, the saved
        files only on saving. Before tracking there is nothing to save, so nothing is said."""
        if self.apply is None or not self.has_results():
            self.pending.pack_forget()
            return
        self.pending_note.set(f'{what} The saved results still show the old labels.')
        self.pending.pack(fill='x', pady=(6, 0))

    def _apply(self):
        self.pending.pack_forget()
        self.apply()

    def set_label(self, row, field, text):
        """Set a group's name (field 'name') or condition exactly as typed. Groups on any plate spelled the same
        but for case or spaces take this spelling too, so correcting one typo corrects it everywhere."""
        rois = self.app._copy_rois(self.get_rois())
        roi = next((r for r in rois if str(r['id']) == row), None)
        if roi is None or (field == 'name' and not text):
            return
        changed = roi.get(field, '') != text
        roi[field] = text
        if field == 'condition' and text:
            # A plate usually carries one treatment: groups on it without a condition take this one too.
            for other in rois:
                if not other.get('condition'):
                    other['condition'] = text
                    changed = True
        changed = respell(rois, field, text) + self.app._respell_everywhere(field, text) + changed
        if not changed:
            return
        self.save_rois(rois)
        self.refresh()
        what = ((f'Group renamed to “{text}”.' if field == 'name' else f'Condition set to “{text}”.')
                if text else 'Condition cleared.')
        self.labels_changed(what)

    def begin(self, point, scale):
        self.drag = None
        if point is None or self.app.inputs_locked():
            return
        roi, handle = self.app._roi_hit(self.get_rois(), point, 7 / scale)
        if roi:
            self.list.selection_set(str(roi['id']))
            if not handle:
                return
        if roi or self.can_add():
            self.drag = roi, handle, point

    def move(self, point, image_size, to_canvas):
        if self.drag is None or point is None or self.app.inputs_locked():
            return
        roi, handle, origin = self.drag
        x, y, w, h = self.app._dragged_rect(roi, handle, origin, point, image_size)
        canvas = self.canvas()
        canvas.delete('group_drag')
        canvas.create_rectangle(*to_canvas(x, y), *to_canvas(x+w, y+h),
                                outline=GREEN, dash=(4, 3), tags='group_drag')
        return x, y, w, h

    def finish(self, point, scale, image_size, to_canvas):
        rect = self.move(point, image_size, to_canvas)
        drag, self.drag = self.drag, None
        self.canvas().delete('group_drag')
        if rect is not None:
            roi, _, origin = drag
            before = self.get_rois()
            updated = self.app._dropped_rois(before, roi, origin, point, rect, scale, 'Test group')
            if updated is not None:
                # A new group takes the plate's condition when its other groups share one.
                known = {r['id'] for r in before}
                shared = {r.get('condition', '') for r in before}
                for new in updated:
                    if new['id'] not in known and len(shared) == 1:
                        new['condition'] = shared.pop()
                self.save_rois(updated)
                self.refresh()

    def handles(self, to_canvas, pad, size):
        if self.app.inputs_locked() or (self.edit is not None and not self.edit.get()):
            return
        canvas = self.canvas()
        for roi in self.get_rois():
            for _, x, y in self.app._growth_roi_handles(roi['rect']):
                x, y = to_canvas(x, y)
                if pad[0] <= x < pad[0]+size[0] and pad[1] <= y < pad[1]+size[1]:
                    canvas.create_rectangle(x-3, y-3, x+3, y+3, fill=ROI_OUTLINE, width=0,
                                            tags='group_handle')


class SaveIndicator:
    """Saving status and progress, centred in a tab footer."""

    def __init__(self, footer):
        box = ttk.Frame(footer)
        box.place(relx=.5, rely=.5, anchor='center')
        self.text = tk.StringVar()
        ttk.Label(box, textvariable=self.text, font=UI_FONT_SM, foreground=GREEN).pack(side='left')
        self.bar = GradientBar(box, mode='indeterminate', length=140)

    def start(self, text):
        self.text.set(text)
        self.bar.stop()
        self.bar.configure(mode='indeterminate', value=0)
        self.bar.pack(side='left', padx=(8, 0))
        self.bar.start(15)

    def update(self, done, total):
        if not self.bar.winfo_manager():
            return
        if str(self.bar['mode']) == 'indeterminate':
            self.bar.stop()
            self.bar.configure(mode='determinate')
        percent = 100 * min(done, total) / max(1, total)
        self.bar['value'] = percent
        self.text.set(f'Saving results… {percent:.0f}%')

    def paused(self):
        self.text.set('Saving paused while tracking…')

    def finish(self, text=''):
        self.bar.stop()
        self.bar.pack_forget()
        self.text.set(text)


class SegmentationSettings:
    """Sliders for one assay's segmentation settings, applied on the next tracking run."""

    def __init__(self, parent, specs, defaults, on_change, on_preview, on_load=None):
        self.defaults, self.current, self.on_change = dict(defaults), dict(defaults), on_change
        self.specs = {spec[0]: spec for spec in specs}
        self.vars, self.values, self.scales = {}, {}, {}
        self.background_mode = self.background_picker = None
        self.enabled = True
        # Settings beyond the basic ones go into a section that starts collapsed.
        self.advanced_keys = {key for key in defaults if key not in BASIC_SETTINGS}
        basic = parent
        self.advanced = self.advanced_header = None
        if self.advanced_keys:
            self.advanced = ttk.Frame(parent, style='Panel.TFrame')
            self.advanced_open = False
            ttk.Label(self.advanced, text='The defaults suit standard Arabidopsis plates. Change these for unusual '
                      'images (lighting, camera) or roots (mutants, slow or short roots).',
                      style='Sidebar.TLabel', foreground=HINT, wraplength=265).pack(anchor='w', pady=(4, 2))

        def holder(key):
            return self.advanced if key in self.advanced_keys else basic

        if 'background_method' in defaults:
            self.background_mode = tk.StringVar(value=self.current['background_method'])
            ttk.Label(holder('background_method'), text='Background method', style='Sidebar.TLabel').pack(anchor='w')
            self.background_picker = ttk.Combobox(holder('background_method'), textvariable=self.background_mode,
                                                  values=(LOCAL_MEDIAN, ROLLING_BALL), state='readonly')
            self.background_picker.pack(fill='x', pady=(0, 4))
            self.background_picker.bind('<<ComboboxSelected>>', self._background_changed)
        for key, title, low, high, _step, left, right, text in specs:
            box = holder(key)
            head = ttk.Frame(box, style='Panel.TFrame')
            head.pack(fill='x', pady=(6, 0))
            ttk.Label(head, text=title, style='Sidebar.TLabel').pack(side='left')
            self.values[key] = ttk.Label(head, text=text(self.current[key]), style='Sidebar.TLabel')
            self.values[key].pack(side='right')
            self.vars[key] = tk.DoubleVar(value=self.current[key])
            scale = ttk.Scale(box, from_=low, to=high, variable=self.vars[key],
                              command=lambda _value, key=key: self._moved(key))
            scale.pack(fill='x')
            self.scales[key] = scale
            ends = ttk.Frame(box, style='Panel.TFrame')
            ends.pack(fill='x')
            ttk.Label(ends, text=left, style='Small.Sidebar.TLabel').pack(side='left')
            ttk.Label(ends, text=right, style='Small.Sidebar.TLabel').pack(side='right')
        self.toggles, self.checks = {}, {}
        for key, value in defaults.items():
            if isinstance(value, bool) and key in TOGGLE_SETTINGS:
                self.toggles[key] = tk.BooleanVar(value=self.current[key])
                self.checks[key] = ttk.Checkbutton(holder(key), text=TOGGLE_SETTINGS[key], variable=self.toggles[key],
                                                   command=lambda key=key: self._toggled(key),
                                                   style='Panel.TCheckbutton')
                self.checks[key].pack(anchor='w', pady=(8, 0))
        if self.advanced is not None:
            self.advanced_header = ttk.Button(parent, command=self._toggle_advanced)
            self.advanced_header.pack(anchor='w', fill='x', pady=(10, 0))
            self._show_advanced_state()
        self.note = tk.StringVar()
        ttk.Label(parent, textvariable=self.note, style='Sidebar.TLabel', foreground=HINT,
                  wraplength=265).pack(anchor='w', pady=(6, 0))
        buttons = ttk.Frame(parent, style='Panel.TFrame')
        buttons.pack(fill='x', pady=(4, 0))
        # Quick check of the settings on the frame and zoom shown in the preview.
        self.preview_button = ttk.Button(buttons, text='Apply to current frame', command=on_preview)
        self.preview_button.pack(side='left')
        self.reset_button = ttk.Button(buttons, text='Reset to defaults', command=self.reset)
        self.reset_button.pack(side='right')
        self.load_button = ttk.Button(parent, text='Load from saved results…', command=on_load)
        if on_load is not None:
            self.load_button.pack(anchor='w', pady=(6, 0))
        self.set_enabled(True)

    def _toggle_advanced(self):
        self.advanced_open = not self.advanced_open
        if self.advanced_open:
            self.advanced.pack(fill='x', after=self.advanced_header)
        else:
            self.advanced.pack_forget()
        self._show_advanced_state()

    def _show_advanced_state(self):
        """Header text: open or closed, and whether any advanced setting differs from its default."""
        if self.advanced_header is None:
            return
        changed = any(self.current.get(key) != self.defaults[key] for key in self.advanced_keys)
        arrow = '▾' if self.advanced_open else '▸'
        self.advanced_header.configure(text=f'{arrow} Advanced settings' + (' (changed)' if changed else ''))

    def _background_changed(self, _event=None):
        method = self.background_mode.get()
        if method != self.current['background_method']:
            self.current['background_method'] = method
            self.set_enabled(self.enabled)
            self._show_advanced_state()
            self.on_change()

    def _toggled(self, key):
        value = bool(self.toggles[key].get())
        if value != self.current[key]:
            self.current[key] = value
            self.set_enabled(self.enabled)
            self._show_advanced_state()
            self.on_change()

    def _moved(self, key):
        step = self.specs[key][4]
        value = round(round(self.vars[key].get() / step) * step, 2)
        value = int(value) if float(step).is_integer() else value
        self.vars[key].set(value)
        if value != self.current[key]:
            self.current[key] = value
            self.values[key].configure(text=self.specs[key][7](value))
            self._show_advanced_state()
            self.on_change()

    def set(self, values):
        """Show saved values without reporting a change."""
        values = {**self.defaults, **(values if isinstance(values, dict) else {})}
        for key, old_default in REPLACED_DEFAULTS.items():
            if key in self.defaults and values.get(key) == old_default:
                values[key] = self.defaults[key]
        if self.background_mode is not None:
            method = values['background_method']
            self.current['background_method'] = (method if method in (LOCAL_MEDIAN, ROLLING_BALL)
                                                  else self.defaults['background_method'])
            self.background_mode.set(self.current['background_method'])
        for key, (_, _, low, high, step, *_rest, text) in self.specs.items():
            value = values[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not low <= value <= high:
                value = self.defaults[key]
            value = int(value) if float(step).is_integer() else round(float(value), 2)
            self.current[key] = value
            self.vars[key].set(value)
            self.values[key].configure(text=text(value))
        for key, variable in self.toggles.items():
            value = values[key]
            self.current[key] = value if isinstance(value, bool) else self.defaults[key]
            variable.set(self.current[key])
        self.set_enabled(self.enabled)
        self._show_advanced_state()

    def reset(self):
        if self.current != self.defaults:
            self.set(self.defaults)
            self.on_change()

    def set_enabled(self, enabled):
        self.enabled = enabled
        if self.background_picker is not None:
            self.background_picker.configure(state='readonly' if enabled else 'disabled')
        rolling = self.current.get('background_method') == ROLLING_BALL
        inactive = {'background_scale' if rolling else 'rolling_ball_radius_px'}
        if not self.current.get('growth_constraints', True):
            inactive |= CONSTRAINT_SETTINGS
        for key, scale in self.scales.items():
            scale.state(['!disabled'] if enabled and key not in inactive else ['disabled'])
        for key, check in self.checks.items():
            check.state(['!disabled'] if enabled and key not in inactive else ['disabled'])
        for button in (self.reset_button, self.preview_button, self.load_button):
            button.configure(state='normal' if enabled else 'disabled')


class SystemAssay:
    """One independently configured and processed root or shoot assay."""

    def __init__(self, app, name, metrics, layers):
        self.app, self.name, self.metrics, self.layers = app, name, metrics, layers
        self.is_shoot = name.startswith('Shoot')
        self.total_metric = 'shoot_area_um2' if self.is_shoot else 'total_root_length_cm'
        self.total_components = {} if self.is_shoot else ROOT_TOTAL_COMPONENTS
        self.total_selections = {}
        self.ranges, self.groups, self.anchors = {}, {}, {}
        self.inherited_group_edits = set()
        self.results = {}
        self.exclusions = {}              # single values of one frame, from earlier versions
        self.seedling_exclusions = {}     # {plate: {seed id: (x, y)}}: seedlings left out of the analysis
        self._review_target = None
        self.trial = None
        self._previewing = None
        self._chart = None
        self._updating = False
        self.zoom, self.pan = 1.0, (0.0, 0.0)
        self.geometry = None
        self.frame_idx, self.playing = 0, False
        self.tab = ttk.Frame(app.nb)
        app.nb.add(self.tab, text=f'  {name}  ')
        self.status, self.progress_text, self.frame_text = tk.StringVar(), tk.StringVar(), tk.StringVar()
        footer, self.progress = app._progress_footer(self.tab, self.progress_text)
        ttk.Label(footer, textvariable=self.status, font=UI_FONT_SM).pack(side='left', padx=(0, 10))
        ttk.Label(footer, textvariable=self.frame_text, font=UI_FONT_SM).pack(side='left')
        self.saving = SaveIndicator(footer)
        self.pane = pane = ttk.PanedWindow(self.tab, orient='horizontal')
        pane.pack(fill='both', expand=True)
        sidebar = StepSidebar(pane)
        picker = sidebar.step('Select plate')
        self.plate = tk.StringVar()
        self.plate_combo = app._plate_picker(picker, self.plate, self.plate_chosen)
        groups = sidebar.step('Select groups')
        self.group_editor = GroupEditor(app, groups, self.get_groups, self.set_groups,
                                        lambda: not self.inherited(), lambda: self.canvas, show=self.edit_groups,
                                        redraw=lambda: self.render(), apply=self.export,
                                        has_results=lambda: any(self.current(pid) for pid in self.results))
        self.group_editor.edit.set(True)

        timing = sidebar.step('Adjust time-lapse')
        controls, self.subset, self.first, self.last, self.range_fields, self.range_toggle = (
            app._build_frame_range(timing, self.range_changed))
        controls.pack(fill='x')

        normalization = sidebar.step('Normalize growth to')
        self.mode = tk.StringVar(value=SELECTED_FRAME)
        self.since_germ = ttk.Radiobutton(normalization, text='Germination event', variable=self.mode,
                                         value=GERMINATION, command=self.time_changed, style='Panel.TRadiobutton')
        self.since_germ.pack(anchor='w')
        self.since_frame = ttk.Radiobutton(normalization, text='User-defined time point', variable=self.mode,
                                          value=SELECTED_FRAME, command=self.time_changed, style='Panel.TRadiobutton')
        self.since_frame.pack(anchor='w')
        zero_row = ttk.Frame(normalization, style='Panel.TFrame')
        zero_row.pack(fill='x', pady=(4, 0))
        self.zero = tk.StringVar(value='1')
        ttk.Label(zero_row, text='Frame at t = 0', style='Sidebar.TLabel').pack(side='left')
        self.zero_field = ttk.Spinbox(zero_row, from_=1, to=1, width=5, textvariable=self.zero,
                                      command=self.time_changed)
        self.zero_field.pack(side='left', padx=4)
        self.zero_field.bind('<Return>', self.time_changed)
        self.zero_field.bind('<FocusOut>', self.time_changed)
        self.use_here = ttk.Button(zero_row, text='Use current', command=self.use_current_frame)
        self.use_here.pack(side='right')
        self.time_override = tk.BooleanVar()
        self.time_override_button = ttk.Checkbutton(normalization, text='Override for this plate',
                                                   variable=self.time_override, command=self.normalization_override_changed,
                                                   style='Panel.TCheckbutton')
        self.time_override_button.pack(anchor='w', pady=(6, 0))
        self.time_note = tk.StringVar()
        ttk.Label(normalization, textvariable=self.time_note, style='Sidebar.TLabel',
                  wraplength=255, justify='left').pack(anchor='w')
        self.segmentation = SegmentationSettings(
            sidebar.step('Segmentation settings'), SHOOT_SETTINGS if self.is_shoot else ROOT_SETTINGS,
            GROWTH_SEGMENTATION_DEFAULTS if self.is_shoot else ROOT_SEGMENTATION_DEFAULTS,
            self.segmentation_changed, self.preview_segmentation,
            on_load=self.load_settings)
        title = 'Track shoot systems' if self.is_shoot else 'Track root systems'
        tracking = sidebar.step(title)
        self.save_masks = tk.BooleanVar(value=False)
        ttk.Checkbutton(tracking, text='Save masks for debugging', variable=self.save_masks,
                        style='Panel.TCheckbutton').pack(anchor='w')
        self.run_button = RoundedButton(tracking, text=title, primary=True, bg=PANEL, command=self.run)
        self.run_button.pack(fill='x', pady=8)
        self.total_checks, self.total_options = {}, []
        if self.total_components:
            ttk.Label(tracking, text='Include in total', style='Sidebar.TLabel').pack(anchor='w')
            for component, label in self.total_components.items():
                variable = tk.BooleanVar(value=True)
                self.total_checks[component] = variable
                checkbox = ttk.Checkbutton(tracking, text=label, variable=variable,
                                           style='Panel.TCheckbutton', state='disabled')
                checkbox.pack(anchor='w')
                self.total_options.append(checkbox)
            recalculate = ttk.Button(tracking, text='Recalculate total length',
                                     command=self.recalculate_total, state='disabled')
            recalculate.pack(fill='x', pady=(4, 8))
            self.total_options.append(recalculate)
        # Filling uses the measured rows only, so switching it needs no new tracking.
        self.fill_nights = tk.BooleanVar(value=False)
        if not self.is_shoot:
            fill = ttk.Checkbutton(tracking, text='Fill night gaps between measured frames',
                                   variable=self.fill_nights, command=self.fill_nights_changed,
                                   style='Panel.TCheckbutton')
            fill.pack(anchor='w', pady=(0, 6))
            self.total_options.append(fill)
        self.save_button = ttk.Button(tracking, text='Save results', command=self.export)
        self.save_button.pack(anchor='w')

        preview = ttk.Frame(pane, padding=(4, 4))
        pane.add(preview, weight=1)
        self.hint = tk.StringVar()
        ttk.Label(preview, textvariable=self.hint, foreground=HINT).pack(anchor='center')
        bar = ttk.Frame(preview)
        bar.pack(pady=(4, 0))
        self.playback = ttk.Frame(bar)
        self.playback.pack(side='left')
        self.frame_number = tk.StringVar(value='—')
        self.play, self.slider, self.speed = app._build_playback(
            self.playback, self.toggle_play, self.slide, frame_number=self.frame_number,
            frame_width=150, speed_width=53)
        self.interior = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.playback, text='Plate interior only', variable=self.interior,
                        command=self.reset_zoom).pack(side='left', padx=5)
        self.view = tk.StringVar(value='Plate preview')
        views = ('Plate preview', 'Measurements', 'Plate chart', 'All groups', '24 h bar chart', LIVE_CHART_VIEW)
        self.view_combo = ttk.Combobox(bar, textvariable=self.view, width=18, state='readonly',
                                       values=views, font=UI_FONT)
        self.view_combo.pack(side='left', padx=6)
        self.view_combo.bind('<<ComboboxSelected>>', self.view_changed)
        labels = tuple(metrics.values())
        self.metric = tk.StringVar(value=labels[0])
        self.metric_combo = ttk.Combobox(bar, textvariable=self.metric, values=labels, width=28,
                                         state='readonly', font=UI_FONT)
        self.metric_combo.bind('<<ComboboxSelected>>', lambda _e: self.render())
        self.legend = ttk.Frame(preview)
        self.legend.pack(anchor='center', pady=4)
        self.visible = {}
        self._swatches = []
        for key, (title, color) in layers.items():
            var = self.visible[key] = tk.BooleanVar(value=True)
            # Neutral text; the swatch beside it shows the mask colour as drawn on the plate.
            self._swatches.append(piltk(mask_swatch(color, BG)))
            ttk.Checkbutton(self.legend, text=title, variable=var, image=self._swatches[-1], compound='right',
                            command=self.render).pack(side='left', padx=(2, 8))
        self.night_greyscale = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.legend, text='Night in greyscale', variable=self.night_greyscale,
                        command=self.render).pack(side='left', padx=(6, 2))
        self.full_resolution = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.legend, text='Full resolution', variable=self.full_resolution,
                        command=self.render).pack(side='left', padx=(6, 2))
        self.canvas = tk.Canvas(preview, bg=BG, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _e: self.render())
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<ButtonRelease-1>', self.release)
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self.canvas.bind(event, self.scroll)
        # Shown in place of the canvas for the Live chart view.
        self.live = LivePanel(preview, app, GrowthHost(self))
        self._build_measurement_review(preview)

    def _build_measurement_review(self, parent):
        """The seedlings of the plate, one row each. A seedling left out is left out of every
        measurement, chart, statistic and saved file of this assay."""
        panel = self.review_panel = ttk.Frame(parent)
        self.review_note = tk.StringVar()
        ttk.Label(panel, textvariable=self.review_note, font=UI_FONT_SM).pack(anchor='w', pady=(4, 6))
        columns = (('include', 'Include', 70), ('group', 'Group', 220), ('condition', 'Condition', 160),
                   ('seed', 'Seedling', 80))
        self.review_table = table = ttk.Treeview(panel, columns=[key for key, _, _ in columns],
                                                  show='headings', selectmode='browse')
        for key, label, width in columns:
            table.heading(key, text=label)
            table.column(key, width=width, minwidth=width, stretch=key in ('group', 'condition'),
                         anchor='w' if key in ('group', 'condition') else 'center')
        scroll = ttk.Scrollbar(panel, orient='vertical', command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        table.pack(fill='both', expand=True)
        table.tag_configure('excluded', foreground='#909090')
        table.bind('<Button-1>', self._measurement_click)
        table.bind('<space>', self._toggle_selected_measurement)
        self.review_rows = {}

    def _refresh_measurements(self):
        table = self.review_table
        table.configure(displaycolumns=('include', 'group', 'condition', 'seed')
                        if self.app.separate_conditions.get() else ('include', 'group', 'seed'))
        selected, top = table.selection(), table.yview()[0]
        table.delete(*table.get_children())
        self.review_rows.clear()
        order = {roi['id']: index for index, roi in enumerate(self.get_groups())}
        for seed in sorted(self.assigned(), key=lambda s: (order.get(s['roi_id'], len(order)), s['group_num'])):
            self.review_rows[seed['id']] = seed
            table.insert('', 'end', iid=str(seed['id']))
            self._draw_measurement_row(seed['id'])
        if selected and table.exists(selected[0]):
            table.selection_set(selected[0])
            table.yview_moveto(top)
        if not self.review_rows:
            self.review_note.set('Draw groups and find the seedlings on this plate to list them here.')
            return
        note = 'Click Include to leave a seedling out of all measurements, charts and statistics of this assay.'
        earlier = len(self.exclusions.get(self.pid, {}))
        if earlier:
            note += f' {earlier} single measurement{"s" if earlier > 1 else ""} excluded earlier still apply.'
        self.review_note.set(note)

    def _draw_measurement_row(self, sid):
        seed = self.review_rows[sid]
        included = sid not in self._excluded_seedlings(self.pid)
        self.review_table.item(str(sid), values=('☑' if included else '☐', seed['genotype'],
                                                 seed.get('condition') or '—', seed['group_num']),
                               tags=() if included else ('excluded',))

    def _measurement_click(self, event):
        table = self.review_table
        if table.identify_region(event.x, event.y) != 'cell':
            return None
        if table.column(table.identify_column(event.x), 'id') != 'include':
            return None
        iid = table.identify_row(event.y)
        if iid:
            table.focus_set()
            table.focus(iid)
            table.selection_set(iid)
            self._set_seedling_excluded(int(iid))
        return 'break'

    def _toggle_selected_measurement(self, _event):
        selected = self.review_table.selection()
        if selected:
            self._set_seedling_excluded(int(selected[0]))
        return 'break'

    def _excluded_seedlings(self, pid):
        """Ids of the seedlings left out of the analysis. One is left out only while its anchor stays where it was
        when it was left out: re-detected anchors may number the plants differently."""
        saved = self.seedling_exclusions.get(pid, {})
        if not saved:
            return set()
        return {seed['id'] for seed in self.seeds(pid) if seed['id'] in saved
                and np.hypot(float(seed['cx']) - saved[seed['id']][0], float(seed['cy']) - saved[seed['id']][1]) <= 4}

    def _set_seedling_excluded(self, sid):
        if self.app.inputs_locked() or sid not in self.review_rows:
            return
        plate = self.seedling_exclusions.setdefault(self.pid, {})
        if sid in self._excluded_seedlings(self.pid):
            plate.pop(sid, None)
        else:
            seed = self.review_rows[sid]
            plate[sid] = (float(seed['cx']), float(seed['cy']))
        if not plate:
            del self.seedling_exclusions[self.pid]
        self._data_changed()
        self._draw_measurement_row(sid)
        self.app._autosave_soon()
        self.status.set('Seedling selection updated. Use Save results to export your changes.')

    @property
    def pid(self):
        return self.plate.get()

    def frames(self, pid=None):
        return self.app._plate_frames(pid or self.pid)

    def inherited(self, pid=None):
        return bool(self.app.plate_germ.get(pid or self.pid))

    def get_groups(self, pid=None):
        pid = pid or self.pid
        if self.inherited(pid):
            inherited = self.app.plate_rois.get(pid, [])
            if pid not in self.inherited_group_edits:
                return inherited
            names = {r['id']: (r['name'], r.get('condition', '')) for r in inherited}
            return [dict(r, name=names[r['id']][0], condition=names[r['id']][1])
                    for r in self.groups.get(pid, []) if r['id'] in names]
        return self.groups.get(pid, self.app.plate_rois.get(pid, []))

    def set_groups(self, rois):
        if self.app._only_labels_differ(self.app._copy_rois(self.get_groups()), self.app._copy_rois(rois)):
            if self.inherited():
                # Groups taken over from germination carry its names: rename them there, for every assay.
                self.app._relabel_plate(self.pid, rois)
            self.groups[self.pid] = self.app._copy_rois(rois)
            self.app._conditions_changed()
            return
        if self.inherited():
            self.inherited_group_edits.add(self.pid)
        else:
            # Seedlings are found automatically inside the groups, so new
            # groups need a fresh detection on the next run.
            self.anchors.pop(self.pid, None)
        self.groups[self.pid] = self.app._copy_rois(rois)
        self.invalidate([self.pid])
        self.app._autosave_session()
        self.render()

    def seeds(self, pid=None):
        pid = pid or self.pid
        if not self.inherited(pid) and pid in self.anchors:
            return self.anchors[pid]
        return self.app.plate_seeds.get(pid, [])

    def assigned(self):
        return self._assign_seeds(self.seeds(), self.get_groups())

    def _assign_seeds(self, anchors, rois):
        """Assign seedlings to groups and number them within each group as the germination tab
        does: rows top to bottom, each row left to right."""
        seeds = []
        for seed in anchors:
            roi = self.app._roi_for(rois, (float(seed['cx']), float(seed['cy'])), seed.get('roi_id'))
            if roi:
                seeds.append(dict(seed, roi_id=roi['id'], genotype=roi['name'], color=roi['color'],
                                  condition=roi.get('condition', '')))
        return number_in_groups(seeds)

    def germination_available(self, pid=None):
        pid = pid or self.pid
        return (bool(self.app.experiment) and self.app._tracking_is_current(pid)
                and any(g.germinated and g.frame_reported is not None
                        for g in self.app.plate_germ.get(pid, {}).values()))

    def switch(self):
        if self.app.experiment:
            plates = sorted(self.app.experiment.plates)
            self.plate_combo.set_plates(plates)
            if self.pid not in plates and plates:
                preferred = self.app._seed_plate_var.get()
                self.plate.set(preferred if preferred in plates else plates[0])
        frames = self.frames()
        if self.trial is not None and self.trial['pid'] != self.pid:
            self.trial = None
            self.refresh_progress()
        self._updating = True
        first, last, subset = self.app._frame_range_values(self.ranges, self.pid, len(frames))
        self.first.set(first)
        self.last.set(last)
        self.subset.set(subset)
        self._show_normalization()
        included = self._included_components(self.pid)
        for component, variable in self.total_checks.items():
            variable.set(component in included)
        self._updating = False
        self.frame_idx = 0
        self.slider.configure(from_=0, to=max(0, len(frames)-1))
        self.slider.set(0)
        self.frame_number.set('1' if frames else '—')
        self.group_editor.refresh()
        self.update_state()
        self.reset_zoom()
        self.refresh_progress()

    def plate_chosen(self):
        """The user picked a plate: show its plate preview. A plate without groups is offered the groups of the
        first plate that has some. Changes made while reviewing the previous plate are saved now, in the
        background, so quick edits stay quick and moving on keeps the saved files up to date."""
        if getattr(self, 'unsaved', False) and not self.app.inputs_locked():
            self.export()
        if self.view.get() != 'Plate preview':
            self.view.set('Plate preview')
            self.view_changed()
        self.switch()
        pid = self.pid
        if not pid or self.inherited(pid) or self.get_groups(pid) or self.app.inputs_locked():
            return
        candidates = [*self.groups, *(other for other in self.app.plate_rois if other not in self.groups)]
        source = next((other for other in candidates if other != pid and self.get_groups(other)), None)
        rois = source and self.app._ask_copied_groups(pid, source, self.get_groups(source))
        if rois and self.pid == pid:
            self.set_groups(rois)
            self.group_editor.refresh()

    def _time_settings(self, pid):
        default = self.app.growth_normalization_default
        if default is None:
            mode = GERMINATION if self.germination_available(pid) else SELECTED_FRAME
            default = (mode, 1)
        return self.app.growth_normalization_overrides.get(pid, default)

    def _show_normalization(self):
        mode, reference = self._time_settings(self.pid)
        self.time_override.set(self.pid in self.app.growth_normalization_overrides)
        self.mode.set(mode)
        self.zero.set(str(reference))

    def _normalization_issue(self, pid):
        mode, reference = self._time_settings(pid)
        if mode == GERMINATION and not self.germination_available(pid):
            return 'No germination timings for this plate.'
        if mode == SELECTED_FRAME and reference > len(self.frames(pid)):
            return f'Frame {reference} is outside this plate’s time-lapse.'
        return ''

    def update_state(self):
        busy = self.app.inputs_locked()
        frame_count = len(self.frames())
        maximum = max(1, frame_count)
        self.plate_combo.configure(state='disabled' if busy else 'readonly')
        self.run_button.configure(command=None if busy else self.run)
        self.range_toggle.configure(state='disabled' if busy else 'normal')
        for field in self.range_fields:
            field.configure(to=maximum, state='normal' if self.subset.get() and not busy else 'disabled')
        self.since_germ.configure(state='normal' if not busy and self.germination_available() else 'disabled')
        self.since_frame.configure(state='normal' if frame_count and not busy else 'disabled')
        self.time_override_button.configure(state='normal' if frame_count > 0 and not busy else 'disabled')
        zero_enabled = self.mode.get() == SELECTED_FRAME and frame_count and not busy
        self.zero_field.configure(to=maximum, state='normal' if zero_enabled else 'disabled')
        self.use_here.configure(state='normal' if zero_enabled else 'disabled')
        note = self._normalization_issue(self.pid) if frame_count else ''
        if note and not self.time_override.get():
            note += ' Enable the plate override to choose a reference here.'
        elif not note and frame_count:
            note = ('Used for this plate in both growth tabs.' if self.time_override.get()
                    else 'Shared across growth tabs and plates without an override.')
        self.time_note.set(note)
        self.segmentation.set_enabled(not busy)
        total_state = 'normal' if not busy and self.current(self.pid) else 'disabled'
        for widget in self.total_options:
            widget.configure(state=total_state)
        self.group_editor.update_state()

    def _included_components(self, pid):
        return self.total_selections.get(pid, tuple(self.total_components))

    def _total_scope(self, pid):
        if self.is_shoot:
            return 'All projected shoot tissue'
        selected = self._included_components(pid)
        return ', '.join(self.total_components[component] for component in selected) or 'No components selected'

    def recalculate_total(self):
        if not self.total_components or self.app.inputs_locked() or not self.current(self.pid):
            return
        selected = tuple(component for component, variable in self.total_checks.items() if variable.get())
        self.total_selections[self.pid] = selected
        self._data_changed()
        self.metric.set(self.metrics[self.total_metric])
        self.render()
        self.app._autosave_session()
        self._note_unsaved('Total recalculated.')

    def fill_nights_changed(self):
        if self.app.inputs_locked():
            return
        self._data_changed()
        self.render()
        self.app._autosave_session()
        self._note_unsaved('Night gaps ' + ('filled.' if self.fill_nights.get() else 'left empty.'))

    def _note_unsaved(self, what):
        """Quick changes during review redraw the charts only; writing every chart and table waits for Save."""
        if self.results:
            self.status.set(f'{what} Charts are updated; click Save results to update the saved files.')

    def range_changed(self, *_):
        if not self.pid or self._updating or self.app.inputs_locked():
            return
        self.ranges[self.pid] = (self.first.get(), self.last.get(), self.subset.get())
        if not self.is_shoot:
            self.trial = None
        self._data_changed()
        self.update_state()
        self.refresh_progress()
        self.render()

    def preview_segmentation(self):
        """Preview the current segmentation settings on the displayed frame."""
        frames = self.frames()
        if not frames or self.app.inputs_locked() or self._previewing is not None:
            return
        app, pid = self.app, self.pid
        frame = frames[min(len(frames)-1, self.frame_idx)]
        drift = app._analysis_drift(pid)
        settings = dict(self.segmentation.current)
        if not self.is_shoot:
            groups = app._copy_rois(self.get_groups())
            if not groups:
                self.segmentation.note.set('Draw at least one group to preview its root systems.')
                return
            try:
                tracking_frames = app._frames_in_range(pid, self.ranges)
            except ValueError as error:
                self.segmentation.note.set(str(error))
                return
            seeds = [dict(seed) for seed in self.seeds()]
            auto_detect = not self.inherited(pid) and not self._assign_seeds(seeds, groups)
            actual, measurements = self._growth_history(pid)
            px_per_cm = app.px_per_cm if np.isfinite(app.px_per_cm) and app.px_per_cm > 0 else 1.0
            previous_overlays = self.results.get(pid, {}).get('overlays', {})
            tracked = self.results[pid] if self.current(pid) else None
            if tracked is not None and not tracked['range'][0] <= frame.frame_idx <= tracked['range'][1]:
                tracked = None
        token = object()
        # The part of the preview image on screen, in preview pixels: only that part is tinted.
        region = None
        if self.geometry is not None and self.view.get() == 'Plate preview':
            scale, pad, _, (width, height) = self.geometry
            x0, y0 = (pad[0] - self.origin[0]) / scale, (pad[1] - self.origin[1]) / scale
            region = (x0, y0, x0 + width / scale, y0 + height / scale)
        self.trial = dict(token=token, pid=self.pid, frame=frame.frame_idx, mask=None, region=region)
        if self.view.get() != 'Plate preview':
            self.view.set('Plate preview')
            self.view_changed()
        self.segmentation.note.set(f'Applying to frame {frame.frame_idx + 1}…')
        self.status.set(f'Applying the segmentation settings to frame {frame.frame_idx + 1}…')
        self.segmentation.preview_button.configure(state='disabled', text='Applying…')
        self.canvas.configure(cursor='watch')
        self._previewing = token

        def done(mask, error):
            if self._previewing is token:
                self._previewing = None
                self.segmentation.preview_button.configure(
                    state='disabled' if app.inputs_locked() else 'normal', text='Apply to current frame')
                self.canvas.configure(cursor='')
                self.status.set('')
            if self.trial is None or self.trial['token'] is not token:
                return
            if error is not None:
                self.trial = None
                self.segmentation.note.set(error)
                return
            self.trial['mask'] = mask
            if self.is_shoot:
                note = ('Tinted: what these settings count as plant in the area shown when you applied them. '
                        'Run tracking to apply them to every frame.')
            elif mask.any():
                note = ('Tinted pixels belong to the tracked roots.' if tracked is not None else
                        'Tinted pixels show the root mask for this preview. Run tracking to review it across frames.')
            else:
                note = 'No root system was resolved in the previewed area of this frame.'
            self.segmentation.note.set(note)
            self.render()

        def worker():
            try:
                full = app._full_cache.get((frame.path, id(drift)))
                if full is None:
                    full = app._analysis_image(frame, drift, full=True)
                display = app._analysis_image(frame, drift)
                if full is None or display is None:
                    raise ValueError('This frame is unavailable for analysis.')
                scale = max(full.shape[1] / display.shape[1], full.shape[0] / display.shape[0])
                if self.is_shoot:
                    mask = _foreground(full, frame.mode, scale, settings)[0] * np.uint8(255)
                else:
                    anchors = self._find_anchors(tracking_frames, groups, drift) if auto_detect else seeds
                    assigned = self._assign_seeds(anchors, groups)
                    if not assigned:
                        raise ValueError('No seedlings were detected in the selected groups.')
                    mask = self._preview_root_mask(pid, frame, full, display.shape, drift, tracking_frames,
                                                   anchors, assigned, actual, {} if auto_detect else measurements,
                                                   px_per_cm, settings, tracked, previous_overlays)
                if region is not None:
                    fx, fy = full.shape[1] / display.shape[1], full.shape[0] / display.shape[0]
                    x0, x1 = (min(full.shape[1], max(0, round(value * fx))) for value in region[0::2])
                    y0, y1 = (min(full.shape[0], max(0, round(value * fy))) for value in region[1::2])
                    kept = np.zeros_like(mask)
                    kept[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
                    mask = kept
            except (ValueError, OSError, cv2.error) as error:
                app.after(0, done, None, str(error))
            else:
                app.after(0, done, mask, None)

        threading.Thread(target=worker, daemon=True).start()

    def _preview_root_mask(self, pid, frame, full, display_shape, drift, tracking_frames,
                           anchors, assigned, actual, measurements, px_per_cm, settings, tracked=None,
                           previous_overlays=None):
        if tracked is not None:
            height, width = full.shape[:2]
            sx, sy = width / display_shape[1], height / display_shape[0]
            mask = np.zeros((height, width), np.uint8)
            for sid, overlay in tracked['overlays'].get(frame.frame_idx, {}).items():
                candidate = tracked['root_candidates'].get((frame.frame_idx, sid))
                if candidate is not None:
                    x, y, root = traced_root_pixels(candidate, overlay, sx, sy)
                    h, w = root.shape
                    mask[y:y+h, x:x+w][root] = 255
            return mask
        frames, images = [frame], [full]
        if frame.mode == 'night':
            # Use recent daylight to exclude the shoot, as tracking does.
            for earlier in reversed(tracking_frames):
                if earlier.frame_idx >= frame.frame_idx or earlier.mode != 'day':
                    continue
                if frame.elapsed_h - earlier.elapsed_h > 18:
                    break
                try:
                    daylight = self.app._analysis_image(earlier, drift, full=True)
                except (OSError, cv2.error):
                    continue
                if daylight is not None:
                    frames.insert(0, earlier)
                    images.insert(0, daylight)
                    break
        first = frames[0]
        onsets = self._growth_onsets(assigned, actual, first)
        guides = {}
        if previous_overlays:
            native_scale = (full.shape[1] / display_shape[1], full.shape[0] / display_shape[0])
            for earlier in reversed(tracking_frames):
                if earlier.frame_idx >= first.frame_idx:
                    continue
                if first.elapsed_h - earlier.elapsed_h > 6:
                    break
                for sid, overlay in previous_overlays.get(earlier.frame_idx, {}).items():
                    if sid not in guides and len(overlay.primary) >= 2:
                        length = _length_in_cm(overlay.primary * native_scale, px_per_cm)
                        guides[sid] = overlay, length
        root_pixels = {}
        track_growth(pid, anchors, onsets, measurements, frames, images, display_shape, px_per_cm,
                     root_pixels=root_pixels, segmentation=settings, initial_root_guides=guides)
        mask = np.zeros(full.shape[:2], np.uint8)
        for (frame_idx, _), (x, y, root) in root_pixels.items():
            if frame_idx == frame.frame_idx:
                h, w = root.shape
                mask[y:y+h, x:x+w][root] = 255
        return mask

    def _tint_trial(self, pic, frame, image_shape, interior, scale, crop):
        trial = self.trial
        if not (trial and trial['mask'] is not None and trial['pid'] == self.pid
                and trial['frame'] == frame.frame_idx):
            return pic
        mask = _full_resolution_view(trial['mask'], image_shape, interior, scale, crop, pic.size) >= 128
        pixels = np.asarray(pic.convert('RGB')).copy()
        pixels[mask] = (pixels[mask] * .4 + np.array((255, 0, 220)) * .6).astype(np.uint8)
        return Image.fromarray(pixels)

    def load_settings(self):
        key = 'shoot' if self.is_shoot else 'root'
        settings = self.app._ask_saved_settings(key)
        if settings is None:
            return
        values, source = settings
        before = dict(self.segmentation.current)
        self.segmentation.set(values['segmentation'])
        if self.segmentation.current != before:
            self.segmentation_changed()
        self.status.set(f'Segmentation settings loaded from {source}.')

    def segmentation_changed(self):
        self.trial = None
        self._data_changed()
        self.update_state()
        self.refresh_progress()
        self.render()
        # Saving the session takes about half a second; dragging a slider changes it many times.
        self.app._autosave_soon()

    def use_current_frame(self):
        self.zero.set(str(self.frame_idx + 1))
        self.time_changed()

    def normalization_override_changed(self):
        if self.time_override.get():
            settings = self._time_settings(self.pid)
            if self.app.growth_normalization_default is None:
                self.app.growth_normalization_default = settings
            self.app.growth_normalization_overrides[self.pid] = settings
        else:
            self.app.growth_normalization_overrides.pop(self.pid, None)
        self._normalization_changed()

    def time_changed(self, _event=None):
        if not self.pid or self._updating or self.app.inputs_locked():
            return
        old_mode, old_reference = self._time_settings(self.pid)
        try:
            value = int(self.zero.get())
        except ValueError:
            value = 0
        if not 1 <= value <= len(self.frames()):
            value = old_reference
        self.zero.set(str(value))
        mode = self.mode.get()
        if (mode, value) == (old_mode, old_reference):
            return
        if self.time_override.get():
            self.app.growth_normalization_overrides[self.pid] = (mode, value)
        else:
            self.app.growth_normalization_default = (mode, value)
        self._normalization_changed()

    def _normalization_changed(self):
        for system in self.app.systems.values():
            system._data_changed()
            system._show_normalization()
            system.update_state()
        self.render()
        self.app._autosave_session()

    def _find_anchors(self, frames, groups, drift, existing=()):
        for frame in frames:
            try:
                image = self.app._analysis_image(frame, drift)
            except (OSError, cv2.error):
                continue
            if image is not None:
                break
        else:
            return []
        found = []
        remaining = {s['id']: s for s in existing}
        next_id = max(remaining, default=0) + 1
        # A plant at the edge of an overlapping group is detected from there too. It belongs to the group
        # it lies deeper inside, and that group's own detection of it, which sees the whole plant, comes first.
        candidates = []
        for roi in groups:
            for seed in detect_seedlings_in_roi(image, roi['rect'], frame.mode):
                owner = self.app._roi_for(groups, (seed['cx'], seed['cy']))
                if owner is not None:
                    candidates.append((owner is not roi, owner, seed))
        candidates.sort(key=lambda c: c[0])
        for _, roi, seed in candidates:
            point = (seed['cx'], seed['cy'])
            if any(np.hypot(s['cx']-point[0], s['cy']-point[1]) <= 4 for s in found):
                continue
            same = min(remaining.values(), key=lambda s: np.hypot(s['cx']-point[0], s['cy']-point[1]),
                       default=None)
            if same is not None and np.hypot(same['cx']-point[0], same['cy']-point[1]) <= 3:
                anchor = remaining.pop(same['id'])
            else:
                anchor = dict(seed, id=next_id)
                next_id += 1
            found.append(dict(anchor, roi_id=roi['id'], detector_version=ROOT_ANCHOR_DETECTOR_VERSION))
        return found

    def _growth_history(self, pid):
        actual = self.app.plate_germ.get(pid, {}).copy() if self.germination_available(pid) else {}
        independent = not self.inherited(pid) and pid in self.anchors
        measurements = {} if independent else self.app.plate_meas.get(pid, {}).copy()
        return actual, measurements

    @staticmethod
    def _growth_onsets(assigned, actual, first):
        onsets = {}
        for seed in assigned:
            sid = seed['id']
            germ = actual.get(sid)
            if germ and germ.germinated and germ.frame_reported is not None:
                onsets[sid] = germ
            else:
                onsets[sid] = GerminationResult(sid, seed['genotype'], t_confirmed_h=first.elapsed_h,
                                                frame_confirmed=first.frame_idx, germinated=True)
        return onsets

    def edit_groups(self):
        self.view.set('Plate preview')
        self.view_changed()

    def point(self, event, clamp=False):
        if self.geometry is None:
            return None
        scale, pad, _, size = self.geometry
        if not clamp and not (pad[0] <= event.x < pad[0]+size[0] and pad[1] <= event.y < pad[1]+size[1]):
            return None
        return ((np.clip(event.x, pad[0], pad[0]+size[0])-self.origin[0])/scale,
                (np.clip(event.y, pad[1], pad[1]+size[1])-self.origin[1])/scale)

    def press(self, event):
        if self.app.inputs_locked() or self.geometry is None:
            return
        if self.group_editor.edit.get():
            self.group_editor.begin(self.point(event), self.geometry[0])

    def drag(self, event):
        if self.geometry:
            self.group_editor.move(self.point(event, True), self.image_size, self.to_canvas)

    def release(self, event):
        if self.geometry:
            self.group_editor.finish(self.point(event, True), self.geometry[0], self.image_size, self.to_canvas)

    def to_canvas(self, x, y):
        scale = self.geometry[0]
        return x*scale+self.origin[0], y*scale+self.origin[1]

    def reset_zoom(self):
        self.zoom, self.pan = 1.0, (0.0, 0.0)
        self.render()

    def scroll(self, event):
        if self.geometry and self.group_editor.drag is None:
            updated = _preview_zoom(event, self.canvas, self.zoom, *self.geometry)
            if updated:
                self.zoom, self.pan = updated
                self.render()

    def slide(self, frame):
        self.frame_idx = int(float(frame))
        self.render()

    def pause_playback(self):
        self.playing = False
        self.play.configure(text='▶')

    def toggle_play(self):
        self.playing = not self.playing
        self.play.configure(text='⏸' if self.playing else '▶')
        if self.playing:
            self.tick()

    def tick(self):
        if self.playing and self.frames():
            # Loop within the slider's range, which the live chart can limit to the analysed frames.
            first, last = int(self.slider.from_), min(len(self.frames()) - 1, int(self.slider.to))
            self.frame_idx = self.frame_idx + 1 if first <= self.frame_idx < last else first
            self.slider.set(self.frame_idx)
            self.render()
            self.app.after(playback_delay(self.speed.get()), self.tick)

    def view_changed(self, _event=None):
        view = self.view.get()
        live = view == LIVE_CHART_VIEW
        if not live:
            self.live.leave()
        for widget in (self.legend, self.canvas, self.live, self.review_panel):
            widget.pack_forget()
        if view in ('Plate preview', LIVE_CHART_VIEW):
            # The frame player and the mask layers drive the live chart too.
            self.legend.pack(anchor='center', pady=4)
        content = self.review_panel if view == 'Measurements' else self.live if live else self.canvas
        content.pack(fill='both', expand=True)
        if view in ('Plate preview', LIVE_CHART_VIEW):
            self.metric_combo.pack_forget()
            self.playback.pack(side='left', before=self.view_combo)
            if live:
                self.hint.set('Play or move the frame slider · Click the chart to open that frame')
                self.live.invalidate()
        else:
            self.pause_playback()
            self.playback.pack_forget()
            self.legend.pack_forget()
            if view == 'Measurements':
                self.metric_combo.pack_forget()
                self.hint.set('')
            else:
                self.metric_combo.pack(side='left')
                self.hint.set('Point at the chart to identify its data')
        self.render()

    def render(self):
        self.geometry = None
        kind = self.view.get()
        if kind == 'Measurements':
            self.frame_text.set('')
            self._refresh_measurements()
            return
        frames = self.frames()
        self.canvas.delete('all')
        if not frames or self.app._loading_experiment:
            return
        frame = frames[min(len(frames)-1, self.frame_idx)]
        self.frame_text.set(f'Frame {frame.frame_idx+1}/{len(frames)} · {frame.datetime:%Y-%m-%d %H:%M} '
                            f'[{frame.mode}] · {frame.elapsed_h:.1f} h')
        if kind == LIVE_CHART_VIEW:
            self.live.render()
            return
        if kind != 'Plate preview':
            mode, _ = self._time_settings(self.pid)
            key = (kind, self.pid, self.metric.get(), mode)
            if self._chart is None or self._chart[0] != key:
                metric = next(k for k, label in self.metrics.items() if label == self.metric.get())
                data = self.records(mode, use_plate_normalization=True)
                groups = {r['group'] for r in data}
                scope = ''
                if metric == self.total_metric:
                    scope = self._total_scope(self.pid)
                    if kind != 'Plate chart' and data:
                        available = {r['total_components'] for r in data}
                        if scope not in available:
                            scope = min(available)
                        data = [r for r in data if r['total_components'] == scope]
                plate = kind == 'Plate chart'

                def draw(data):
                    # Seedling charts draw filled nights dashed; group means and statistics include them.
                    tracks = assay_tracks(data, metric, night_fills=not plate)
                    if kind == '24 h bar chart':
                        endpoints = assay_endpoints(tracks, metric, sorted(groups))
                        return endpoint_figure(endpoints, metric, 'hours_from_reference', self.metrics,
                                               f'Hours {mode.lower()}', sorted(groups), scope=scope)
                    nights = _colour_nights([r for r in data if r['plate_id'] == self.pid] if plate else data,
                                            metric, mode)
                    return assay_chart(tracks, self.metrics[metric], mode, self.pid if plate else None, groups,
                                       scope, metric=metric, identities=track_identities(data) if plate else None,
                                       estimates=assay_crossing_estimates(data, metric) if plate else None,
                                       fills=assay_night_fills(data, metric) if plate else None,
                                       nights=nights)

                chart = _by_condition(draw, [r for r in data if r['plate_id'] == self.pid] if plate else data,
                                      share_x=kind != '24 h bar chart')
                self._chart = key, self.app._raster_chart(chart)
            self.app._draw_chart_canvas(self.canvas, self._chart[1], '')
            return
        drift = self.app._analysis_drift(self.pid)
        try:
            image = self.app._analysis_image(frame, drift)
        except (OSError, cv2.error):
            image = None
        if image is None:
            self.canvas.create_text(15, 15, anchor='nw', text='Frame unavailable for analysis', fill=FG)
            return
        greyscale = self.night_greyscale.get() and frame.mode == 'night'
        if greyscale:
            image = night_grayscale_bgr(image)
        if self.group_editor.edit.get():
            self.hint.set('Drag a group edge to resize' + (' or draw a new group' if not self.inherited() else ''))
        else:
            self.hint.set('Scroll to zoom')
        pic, scale, pad, crop, self.pan, (rows, cols) = _preview_geometry(
            image, self.canvas, self.zoom, self.pan, self.interior.get())
        if self.full_resolution.get():
            pic = self.app._full_resolution_pic(pic, frame, drift, image.shape, (rows, cols), scale, crop,
                                                greyscale, self.render,
                                                lambda text: self.hint.set(f'{self.hint.get()} · {text}'))
        pic = self._tint_trial(pic, frame, image.shape, (rows, cols), scale, crop)
        self.geometry = scale, pad, crop, pic.size
        self.image_size = image.shape[1], image.shape[0]
        self.origin = pad[0]-crop[0]-cols.start*scale, pad[1]-crop[1]-rows.start*scale
        self.canvas._photo = rounded_piltk(pic, self.canvas)
        self.canvas.create_image(*pad, image=self.canvas._photo, anchor='nw')
        for roi in self.get_groups():
            x, y, w, h = roi['rect']
            polygon = roi.get('corners', ((x, y), (x+w, y), (x+w, y+h), (x, y+h)))
            self.canvas.create_polygon(*(self.to_canvas(*p) for p in polygon), fill='', outline=ROI_OUTLINE)
        # Under the seedlings and traces, so they stay readable.
        self.group_editor.highlight(self.to_canvas, pad, pic.size)
        highlight = None
        for seed in self.assigned():
            x, y = self.to_canvas(seed['cx'], seed['cy'])
            if pad[0] <= x < pad[0]+pic.width and pad[1] <= y < pad[1]+pic.height:
                self.canvas.create_oval(x-3, y-3, x+3, y+3, outline=seed['color'])
                # Seedling number above the seed, as in the germination tab, with a dark edge for contrast.
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    self.canvas.create_text(x + dx, y - 6 + dy, anchor='s', text=str(seed['group_num']),
                                            fill=MASK_CASING, font=UI_FONT_SM)
                self.canvas.create_text(x, y - 6, anchor='s', text=str(seed['group_num']), fill=HEADING,
                                        font=UI_FONT_SM)
                if self._review_target == (self.pid, frame.frame_idx, seed['id']):
                    highlight = x, y, seed['group_num']
        if self.current(self.pid):
            result = self.results[self.pid]
            for overlay in result['overlays'].get(frame.frame_idx, {}).values():
                if self.is_shoot:
                    items = {'shoot': overlay.shoot}
                else:
                    items = {'primary': (overlay.primary,), 'laterals': overlay.laterals,
                             'adventitious': overlay.adventitious}
                for layer, paths in items.items():
                    if self.visible[layer].get():
                        self.draw_paths(layer, paths)
        if highlight:
            x, y, number = highlight
            self.canvas.create_oval(x-10, y-10, x+10, y+10, outline=YELLOW, width=3)
            self.canvas.create_text(x, y-13, anchor='s', fill=YELLOW, text=f'Seedling {number}', font=UI_FONT_SM)
        self._outline_trial(frame, pad, pic.size)
        self.group_editor.handles(self.to_canvas, pad, pic.size)

    def _outline_trial(self, frame, pad, size):
        """Outline the area the settings were applied to when the view shows more than that."""
        trial = self.trial
        if not (trial and trial['mask'] is not None and trial.get('region') and trial['pid'] == self.pid
                and trial['frame'] == frame.frame_idx):
            return
        x0, y0 = self.to_canvas(*trial['region'][:2])
        x1, y1 = self.to_canvas(*trial['region'][2:])
        if x0 > pad[0] + 2 or y0 > pad[1] + 2 or x1 < pad[0] + size[0] - 2 or y1 < pad[1] + size[1] - 2:
            self.canvas.create_rectangle(x0, y0, x1, y1, outline='#ff00dc', dash=(6, 4), width=1.5)

    def draw_paths(self, layer, paths):
        color = self.layers[layer][1]
        _, pad, _, size = self.geometry
        closed = layer == 'shoot'
        for path in paths:
            if len(path) < 2:
                continue
            vertices = [self.to_canvas(x, y) for x, y in path]
            if closed:
                vertices.append(vertices[0])
            if all(pad[0] <= x < pad[0]+size[0] and pad[1] <= y < pad[1]+size[1] for x, y in vertices):
                segments = [vertices]
            else:
                segments = []
                for a, b in zip(vertices, vertices[1:]):
                    inside, start, end = cv2.clipLine((*pad, *size), tuple(map(round, a)), tuple(map(round, b)))
                    if inside:
                        segments.append([start, end])
            for segment in segments:
                self.canvas.create_line(*segment, fill=color, width=1, capstyle='round', joinstyle='round')

    def reset(self):
        for state in (self.ranges, self.groups, self.anchors, self.results, self.total_selections, self.exclusions,
                      self.seedling_exclusions):
            state.clear()
        self._review_target = None
        self.inherited_group_edits.clear()
        self.segmentation.set(self.segmentation.defaults)
        self.trial = None
        self._data_changed()
        self.plate.set('')
        self.pause_playback()
        self.group_editor.edit.set(True)
        self.status.set('')
        self.saving.finish()
        self.view.set('Plate preview')
        self.view_changed()
        self.switch()

    def setup(self):
        return {'ranges': self.ranges.copy(),
                'inherited_group_edits': sorted(self.inherited_group_edits),
                'total_selections': self.total_selections.copy(),
                'fill_night_gaps': bool(self.fill_nights.get()),
                'measurement_exclusions': {pid: [[*identity, sorted(metrics)] for identity, metrics in rows.items()]
                                           for pid, rows in self.exclusions.items()},
                'seedling_exclusions': {pid: [[sid, x, y] for sid, (x, y) in sorted(seeds.items())]
                                        for pid, seeds in self.seedling_exclusions.items()},
                'segmentation': dict(self.segmentation.current),
                'groups': {pid: self.app._copy_rois(rois) for pid, rois in self.groups.items()},
                'anchors': {pid: [dict(s) for s in seeds] for pid, seeds in self.anchors.items()}}

    def restore(self, setup, plates):
        if not isinstance(setup, dict):
            return
        self.segmentation.set(setup.get('segmentation'))
        self.fill_nights.set(setup.get('fill_night_gaps') is True and not self.is_shoot)
        self.app._restore_frame_ranges(self.ranges, setup.get('ranges'), plates)
        self.inherited_group_edits.update(pid for pid in setup.get('inherited_group_edits', [])
                                          if pid in plates)
        selections = setup.get('total_selections', {})
        if self.total_components and isinstance(selections, dict):
            for pid, saved in selections.items():
                if pid in plates and isinstance(saved, (list, tuple)) and all(
                        isinstance(component, str) and component in self.total_components for component in saved):
                    self.total_selections[pid] = tuple(component for component in self.total_components
                                                       if component in saved)
        self.groups.update({pid: self.app._copy_rois(rois) for pid, rois in setup.get('groups', {}).items()
                            if pid in plates and isinstance(rois, list) and all(
                                isinstance(r, dict) and {'id', 'rect', 'name', 'color'} <= r.keys()
                                and len(r['rect']) == 4 for r in rois)})
        self.anchors.update({pid: [dict(s) for s in seeds] for pid, seeds in setup.get('anchors', {}).items()
                             if pid in plates and isinstance(seeds, list) and all(
                                 isinstance(s, dict) and isinstance(s.get('id'), int)
                                 and all(isinstance(s.get(k), (int, float)) for k in ('cx', 'cy'))
                                 for s in seeds)})
        exclusions = setup.get('measurement_exclusions', {})
        if isinstance(exclusions, dict):
            known = {'all', *self.metrics}
            for pid, entries in exclusions.items():
                if pid not in plates or not isinstance(entries, list):
                    continue
                for entry in entries:
                    if not isinstance(entry, list) or len(entry) != 5:
                        continue
                    name, seed, x, y, metrics = entry
                    if (isinstance(name, str) and type(seed) is int and isinstance(x, (int, float))
                            and isinstance(y, (int, float)) and isinstance(metrics, list)):
                        accepted = {metric for metric in metrics if isinstance(metric, str) and metric in known}
                        if accepted:
                            self.exclusions.setdefault(pid, {})[(name, seed, x, y)] = accepted
        left_out = setup.get('seedling_exclusions', {})
        if isinstance(left_out, dict):
            for pid, entries in left_out.items():
                if pid in plates and isinstance(entries, list):
                    for entry in entries:
                        if (isinstance(entry, list) and len(entry) == 3 and type(entry[0]) is int
                                and all(isinstance(v, (int, float)) for v in entry[1:])):
                            self.seedling_exclusions.setdefault(pid, {})[entry[0]] = (float(entry[1]), float(entry[2]))

    def _data_changed(self):
        """Results, groups, exclusions or time settings changed: every chart is drawn again when next shown."""
        self._chart = None
        self.unsaved = bool(getattr(self, 'results', None))     # asked about on closing (see _unsaved_assays)
        live = getattr(self, 'live', None)      # not made yet while the tab is being built
        if live is not None:
            live.invalidate()

    def invalidate(self, plates=None):
        for pid in list(self.results) if plates is None else plates:
            self.results.pop(pid, None)
        if not self.is_shoot and self.trial and (plates is None or self.trial['pid'] in plates):
            self.trial = None
        if self.view.get() == 'Measurements':
            self._refresh_measurements()
        self._data_changed()
        self.refresh_progress()

    def current(self, pid):
        if pid not in self.results or not self.app.experiment:
            return False
        try:
            frames = self.app._frames_in_range(pid, self.ranges)
        except ValueError:
            return False
        return bool(frames and self.results[pid]['range'] == (frames[0].frame_idx, frames[-1].frame_idx)
                    and self.results[pid].get('segmentation') == self.segmentation.current)

    def refresh_progress(self):
        total = len(self.app.experiment.plates) if self.app.experiment else 0
        complete = sum(self.current(pid) for pid in self.results)
        outdated = any(result.get('segmentation') != self.segmentation.current for result in self.results.values())
        self.segmentation.note.set('Rerun tracking to apply these settings.' if outdated else '')
        self.progress['value'] = 100 if complete else 0
        self.progress_text.set(f'{complete} out of {total} plates processed' if total else '')

    def run(self):
        if not self.pid or self.app.inputs_locked():
            return
        app, pid = self.app, self.pid
        if not np.isfinite(app.px_per_cm) or app.px_per_cm <= 0:
            messagebox.showwarning('Scale needed', 'Set the scale bar in Image preparation first.', parent=app)
            return
        groups = self.get_groups()
        if not groups:
            messagebox.showinfo('Select groups', 'Draw at least one group in the plate preview.', parent=app)
            return
        try:
            frames = app._frames_in_range(pid, self.ranges, keep=True)
        except ValueError as error:
            messagebox.showwarning('Frame range', str(error), parent=app)
            return
        if not frames:
            return
        self.time_changed()
        issue = self._normalization_issue(pid)
        if issue:
            messagebox.showwarning('Choose a time reference',
                                   issue + ' Choose an available reference or set an override for this plate.',
                                   parent=app)
            return
        drift = app._analysis_drift(pid)
        assigned = self.assigned()
        existing = self.anchors.get(pid, ())
        needs_update = not self.is_shoot and any(
            s.get('detector_version') != ROOT_ANCHOR_DETECTOR_VERSION for s in existing)
        if not self.inherited() and (not assigned or needs_update):
            try:
                found = self._find_anchors(frames, groups, drift, existing)
            except (ValueError, OSError, cv2.error) as error:
                messagebox.showwarning('Root tracking', str(error), parent=app)
                return
            if found:
                self.anchors[pid] = found
                self.invalidate([pid])
                assigned = self.assigned()
        if not assigned:
            messagebox.showinfo('Seedling anchors', 'Draw groups around the seedlings, including where the roots '
                                'meet the shoots, or start the frame range at a clearer image.', parent=app)
            return
        if self.app.growth_normalization_default is None:
            self.app.growth_normalization_default = self._time_settings(pid)
        seeds, onsets, measurements, scale, segmentation, key = self._tracking_inputs(pid, frames, assigned, drift)
        full_frames = self.frames()
        job = app._system_job = object()
        app._system_job_pane = self
        app._assay_controls_changed()
        app._drift_set_running(False)
        app._show_assay_plate(self.progress, self.progress_text, pid)
        self.status.set('')

        def finish(result=None, error=None):
            if app._system_job is not job:
                return
            app._system_job = None
            app._assay_controls_changed()
            app._drift_set_running(False)
            if error is not None:
                self.refresh_progress()
                messagebox.showerror('Growth tracking failed', error, parent=app)
                return
            if not result['rows']:
                self.refresh_progress()
                self.status.set('No seedlings reached the selected frame range')
                return
            self.results[pid] = result
            self._cache_result(pid, result, key)
            self._data_changed()
            self.update_state()
            self.refresh_progress()
            self.slide(result['rows'][0].frame_idx)
            self.slider.set(self.frame_idx)
            app._autosave_session()
            self.export()

        def progress(i, n):
            def update():
                if app._system_job is job:
                    self.progress['value'] = 95*i/n
            if i == n or i % 4 == 0:
                app.after(0, update)

        def images():
            for frame in frames:
                try:
                    yield app._analysis_image(frame, drift, full=True)
                except (OSError, cv2.error):
                    yield None

        def worker():
            try:
                reference = full_frames[drift.reference_idx] if drift is not None else frames[0]
                for candidate in (reference, *frames):
                    try:
                        display = app._analysis_image(candidate, drift)
                        native = app._analysis_image(candidate, drift, full=True)
                    except (OSError, cv2.error):
                        continue
                    if display is not None and native is not None:
                        break
                else:
                    raise ValueError('The selected frames contain no usable images.')
                candidates = None if self.is_shoot else {}
                rows, overlays = track_growth(pid, seeds, onsets, measurements, frames, images(), display.shape,
                                              scale, progress, root_candidates=candidates, segmentation=segmentation)
                result = dict(rows=rows, overlays=overlays,
                              root_candidates=candidates,
                              range=(frames[0].frame_idx, frames[-1].frame_idx), segmentation=segmentation)
            except Exception as error:
                app.after(0, finish, None, str(error))
            else:
                app.after(0, finish, result)

        threading.Thread(target=worker, daemon=True).start()

    def _tracking_inputs(self, pid, frames, assigned, drift):
        """What tracking a plate uses, and a key that changes whenever any of it does: frames, seedlings,
        germination onsets, scale, drift correction, segmentation settings and the tracking code."""
        # All existing anchors help reject merged components. Only seedlings
        # selected by a group receive an onset and generate measurements.
        included = {s['id']: s for s in assigned}
        seeds = [dict(included.get(s['id'], s)) for s in self.seeds(pid)]
        actual, measurements = self._growth_history(pid)
        onsets = self._growth_onsets(assigned, actual, frames[0])
        scale = self.app.px_per_cm
        segmentation = dict(self.segmentation.current)
        # Rounded summaries, identical whether the inputs were just computed or reloaded from the session.
        # Group names and conditions only label results, so they stay out of the key.
        r = lambda value: None if value is None else round(float(value), 3)
        key = self.app._fingerprint({
            'cache': TRACKING_CACHE_VERSION, 'code': tracking_code_version(), 'plate': pid,
            'frames': [Path(frame.path).name for frame in frames],
            'seeds': sorted((int(s['id']), r(s['cx']), r(s['cy']), s.get('roi_id'), s['id'] in included)
                            for s in seeds),
            'onsets': sorted((int(sid), o.frame_reported, r(o.t_confirmed_h), bool(o.germinated))
                             for sid, o in onsets.items()),
            'measurements': sorted((int(sid), [(m.frame_idx, r(m.area_px), bool(m.excluded)) for m in rows])
                                   for sid, rows in measurements.items()),
            'scale': r(scale), 'segmentation': segmentation,
            'drift': None if drift is None else (drift.reference_idx, bool(drift.enabled), list(drift.frame_status),
                                                 [np.round(w, 4).tolist() for w in drift.warps])})
        return seeds, onsets, measurements, scale, segmentation, key

    def _cache_path(self, pid):
        folder = self.app._analysis_dir()
        if folder is None:
            return None
        return folder / TRACKING_CACHE_FOLDER / f'{"shoot" if self.is_shoot else "root"}_{pid}.pkl.gz'

    def _cache_result(self, pid, result, key):
        """Write a plate's tracking result to disk at once, in the background: a few seconds instead of the
        minutes the charts take, so a crash before the next save costs no re-tracking."""
        path = self._cache_path(pid)
        if path is None:
            return

        def write():
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix('.partial')
                with gzip.open(partial, 'wb', compresslevel=3) as file:
                    pickle.dump({'key': key, 'result': result}, file, protocol=pickle.HIGHEST_PROTOCOL)
                partial.replace(path)
            except Exception as error:      # the cache only saves time; tracking and saving go on without it
                print(f'[Tracking cache] {path.name}: {error}')

        threading.Thread(target=write, daemon=True).start()

    def load_cached(self):
        """On opening an experiment: take each plate's cached tracking result whose inputs all still match,
        so plates tracked before need no re-tracking. Anything changed since is tracked again as usual."""
        if not self.app.experiment:
            return
        loaded = []
        for pid in sorted(self.app.experiment.plates):
            path = self._cache_path(pid)
            if pid in self.results or path is None or not path.is_file():
                continue
            try:
                frames = self.app._frames_in_range(pid, self.ranges, keep=True)
                assigned = self._assign_seeds(self.seeds(pid), self.get_groups(pid))
                if not frames or not assigned:
                    continue
                *_, key = self._tracking_inputs(pid, frames, assigned, self.app._analysis_drift(pid))
                with gzip.open(path, 'rb') as file:
                    cached = pickle.load(file)
            except Exception as error:
                print(f'[Tracking cache] {path.name} not used: {error}')
                continue
            if cached.get('key') == key:
                self.results[pid] = cached['result']
                loaded.append(pid)
        if loaded:
            self._data_changed()
            # Saved already, unless the Analyzer stopped between tracking and saving: then closing asks.
            self.unsaved = not set(loaded) <= self._saved_plates()
            self.update_state()
            self.refresh_progress()
            self.render()
            self.status.set(f'Tracking results restored for plate{"s" if len(loaded) > 1 else ""} '
                            f'{", ".join(loaded)}.')

    def _saved_plates(self):
        """The plates in this assay's newest save."""
        slug = next((key for key, name in ASSAYS.items() if name == self.name), None)
        saves = stamped_saves(self.app._analysis_dir() / ASSAY_FOLDERS[slug]) if slug else []
        try:
            settings = json.loads(saved_file(saves[0], 'settings.json').read_text(encoding='utf-8-sig'))
            return set(settings.get('processed_plates', []))
        except (IndexError, OSError, ValueError, AttributeError):
            return set()

    def _measurement_values(self, row, components):
        values = {metric: getattr(row, metric) for metric in self.metrics}
        if components != tuple(self.total_components):
            values[self.total_metric] = selected_system_total(values, components)
        return values

    def _unmeasured_values(self, row, values, components):
        """Estimated or filled values per root category (values); the total adds them to the
        measured categories, and is given only when one of them stands in for a missing measurement."""
        values = {metric: values.get(metric) for metric in self.total_components}
        combined = {metric: getattr(row, metric) if getattr(row, metric) is not None else value
                    for metric, value in values.items()}
        values[self.total_metric] = (selected_system_total(combined, components)
                                     if any(values[metric] is not None for metric in components) else None)
        return values

    def _crossing_values(self, row, components):
        if self.is_shoot:
            return {}
        return self._unmeasured_values(
            row, {metric: getattr(row, f'estimated_{metric}') for metric in self.total_components}, components)

    def _measurement_exclusions(self, pid, identity, components):
        manual = self.exclusions.get(pid, {}).get(identity, set())
        if 'all' in manual:
            return manual, self.metrics.keys()
        if manual.intersection(components):
            return manual, manual | {self.total_metric}
        return manual, manual

    def records(self, normalization, *, use_plate_normalization=False):
        records = []
        time_from_frame = normalization == SELECTED_FRAME
        for pid, result in self.results.items():
            if not self.current(pid):
                continue
            plate_mode, reference = self._time_settings(pid)
            if use_plate_normalization and plate_mode != normalization:
                continue
            selected = self._included_components(pid)
            scope = self._total_scope(pid)
            frames = self.frames(pid)
            zero = frames[reference - 1].elapsed_h if time_from_frame and reference <= len(frames) else None
            names = [Path(frame.path).name for frame in frames] if pid in self.exclusions else []
            positions = ({seed['id']: (float(seed['cx']), float(seed['cy'])) for seed in self.seeds(pid)}
                         if names else {})
            actual = (self.app.plate_germ.get(pid, {})
                      if not time_from_frame and self.germination_available(pid) else {})
            # Today's group names, conditions and seedling numbers: editing them needs no new run.
            current = {seed['id']: seed for seed in self._assign_seeds(self.seeds(pid), self.get_groups(pid))}
            numbers = {sid: seed['group_num'] for sid, seed in current.items()}
            conditions = ({sid: seed['condition'] for sid, seed in current.items()}
                          if self.app.separate_conditions.get() else None)
            left_out = self._excluded_seedlings(pid)
            filling = not self.is_shoot and self.fill_nights.get()
            fills = night_gap_fills(result['rows']) if filling else {}
            for row in result['rows']:
                onset = actual.get(row.seed_id)
                germ_h = (onset.t_reported_h if onset and onset.germinated and onset.frame_reported is not None
                          else None)
                if time_from_frame:
                    relative = row.elapsed_h - zero if zero is not None else None
                    zero_frame = reference if zero is not None else None
                else:
                    relative = row.elapsed_h - germ_h if germ_h is not None and row.elapsed_h >= germ_h else None
                    zero_frame = onset.frame_reported + 1 if germ_h is not None else None
                record = dict(plate_id=pid, group=current[row.seed_id]['genotype'] if row.seed_id in current
                              else row.group,
                              **({} if conditions is None else {'condition': conditions.get(row.seed_id, '')}),
                              seed_id=row.seed_id,
                              seed_number=numbers.get(row.seed_id, row.group_num),
                              frame_number=row.frame_idx+1, elapsed_h=row.elapsed_h, mode=row.mode,
                              normalization=normalization, hours_from_reference=relative,
                              time_zero_frame=zero_frame, selected_normalization=plate_mode)
                raw = self._measurement_values(row, selected)
                point = positions.get(row.seed_id)
                identity = (names[row.frame_idx], row.seed_id, *point) if point is not None else None
                if row.seed_id in left_out:
                    manual, excluded = {'all'}, self.metrics.keys()
                else:
                    manual, excluded = self._measurement_exclusions(pid, identity, selected)
                record.update({metric: None if metric in excluded else value for metric, value in raw.items()})
                record.update(total_components=scope, measurement_excluded='all' in manual,
                              excluded_metrics=','.join(metric for metric in self.metrics if metric in excluded))
                record.update({f'raw_{metric}': value if metric in excluded else None
                               for metric, value in raw.items()})
                full_total = getattr(row, self.total_metric)
                omit_full = self.total_metric in excluded or bool(manual.intersection(self.total_components))
                if self.is_shoot:
                    record.update(full_projected_shoot_area_um2=None if omit_full else full_total,
                                  shoot_status=row.shoot_status)
                else:
                    record.update(full_root_system_length_cm=None if omit_full else full_total,
                                  raw_full_root_system_length_cm=full_total if omit_full else None,
                                  root_status=row.root_status, root_quality=row.root_quality,
                                  unconfirmed_primary_cm=row.unconfirmed_primary_cm,
                                  unconfirmed_lateral_cm=row.unconfirmed_lateral_cm,
                                  unconfirmed_adventitious_cm=row.unconfirmed_adventitious_cm,
                                  root_overlap=row.root_overlap,
                                  visible_lateral_root_count=None if LATERAL_ROOT_COUNT in excluded
                                  else row.visible_lateral_root_count,
                                  hidden_lateral_root_count=None if LATERAL_ROOT_COUNT in excluded
                                  else row.hidden_lateral_root_count)
                    record.update({f'estimated_{metric}': None if metric in excluded else value
                                   for metric, value in self._crossing_values(row, selected).items()})
                    if filling:
                        filled = self._unmeasured_values(row, fills.get((row.frame_idx, row.seed_id), {}), selected)
                        record.update({f'night_filled_{metric}': None if metric in excluded else value
                                       for metric, value in filled.items()})
                records.append(record)
        return records

    def export(self):
        if self.app._system_job is not None:
            return
        self.time_changed()
        valid = {pid: result for pid, result in self.results.items() if self.current(pid)}
        # Only the time references the plates use; with plates on different ones, every plate is saved under each.
        chosen = {self._time_settings(pid)[0] for pid in valid}
        aligned = {}
        for mode, suffix in ((SELECTED_FRAME, 'since_selected_frame'), (GERMINATION, 'since_germination')):
            if mode in chosen:
                records = [r for r in self.records(mode) if mode == SELECTED_FRAME
                           or r['hours_from_reference'] is not None]
                if records:
                    aligned[mode] = suffix, records
        self.unsaved = False
        if not aligned:
            return
        self.status.set('')
        self.group_editor.pending.pack_forget()
        app = self.app
        snapshot = app._collect_session_data()
        debug = self.save_masks.get()
        scale = app.px_per_cm
        plates = {pid: (app.experiment.plates[pid].frames, app._analysis_drift(pid), result['overlays'])
                  for pid, result in valid.items()}
        slug = 'shoot' if self.is_shoot else 'root'

        raw_rows = [row for result in valid.values() for row in result['rows']] if debug else []

        def write(out, report):
            # One step for the session, one per metric and time reference, and one per frame of the optional
            # masks, which take far longer than the rest.
            total = (1 + len(self.metrics) * len(aligned)
                     + (growth_debug_steps(raw_rows, plates) if debug else 0))
            done = 0

            def tick():
                nonlocal done
                done += 1
                report(min(done, total), total)

            app._write_session(out/PARAMETERS/'session.json', snapshot)
            tick()
            for mode, (suffix, records) in aligned.items():
                self._write_aligned_results(out, slug, mode, suffix, records, tick)
            if debug:
                _write_debug_bundle(out/PARAMETERS/f'{slug}_masks.zip', raw_rows, plates, app._analysis_image,
                                    scale, tick)

        fingerprints = {pid: app._fingerprint({mode: [r for r in records if r['plate_id'] == pid]
                                               for mode, (_, records) in aligned.items()})
                        for pid in valid}
        settings = {**app._assay_settings(self.name), 'px_per_cm': scale, 'masks_saved': debug}
        app._save_assay_snapshot(self.name, write, fingerprints, progress=True, settings=settings)

    @white_chart_exports()
    def _write_aligned_results(self, out, slug, mode, suffix, records, tick=None):
        """Write one time reference's CSVs and charts into its own folder of the save, named after mode."""
        out = out / mode
        out.mkdir(exist_ok=True)
        groups = {r['group'] for r in records}
        total_cohorts = {}
        for row in records:
            total_cohorts.setdefault(row['total_components'], []).append(row)
        self.app._write_rows(out/f'{slug}_measurements_{suffix}.csv', _named_groups(records))
        all_curves, all_endpoints = [], []
        for metric, label in self.metrics.items():
            # Totals summed from different root parts are kept apart.
            cohorts = sorted(total_cohorts.items()) if metric == self.total_metric else [('', records)]
            for index, (scope, cohort) in enumerate(cohorts, 1):
                name = metric_name(label) + (f' (selection {index})' if len(cohorts) > 1 else '')
                # Group means and statistics include filled nights (when filling is on); seedling charts
                # draw them dashed beside the measured values. With conditions, each gets its own panel.
                chart = _by_condition(lambda part: assay_chart(
                    assay_tracks(part, metric, night_fills=True), label, mode, groups=groups, scope=scope,
                    metric=metric, nights=_colour_nights(part, metric, mode)), cohort)
                chart.savefig(out/f'{file_name(name)} for all groups.png')
                for group in sorted({r['group'] for r in cohort}):
                    chart = _by_condition(lambda part: assay_chart(
                        assay_tracks(part, metric), label, mode, groups=groups, scope=scope, metric=metric,
                        estimates=assay_crossing_estimates(part, metric), fills=assay_night_fills(part, metric),
                        group=group, nights=_colour_nights(part, metric, mode)),
                        [r for r in cohort if r['group'] == group])
                    chart.savefig(out/f'{file_name(name)} for group {file_name(group)}.png')
                # Groups are compared within each condition.
                endpoints = []
                for condition, part in _condition_parts(cohort):
                    within = {} if condition is None else {'condition': condition}
                    curves, ends = assay_statistics(assay_tracks(part, metric, night_fills=True), metric,
                                                    {r['group'] for r in part})
                    all_curves.extend({**within, **row, 'total_components': scope} for row in curves)
                    endpoints.extend({**within, **row} for row in ends)
                all_endpoints.extend(dict(row, total_components=scope) for row in endpoints)
                if endpoints:
                    chart = _by_condition(lambda rows: endpoint_figure(
                        rows, metric, 'hours_from_reference', self.metrics, f'Hours {mode.lower()}', sorted(groups),
                        scope=scope), endpoints, share_x=False)
                    chart.savefig(out/f'{file_name(name)} at 24-hour intervals.png')
            if tick is not None:
                tick()
        if LATERAL_ROOT_COUNT in self.metrics:
            for row in all_curves:
                row.setdefault('total_lateral_roots', None)
        for rows, name in ((all_curves, 'curve_statistics'), (all_endpoints, 'endpoint_statistics')):
            if rows:
                self.app._write_rows(out/f'{slug}_{name}_{suffix}.csv', _named_groups(rows))


def _condition_parts(records):
    """[(condition, its records)] when the records carry conditions, else [(None, records)]."""
    if not records or 'condition' not in records[0]:
        return [(None, records)]
    return [(condition, [r for r in records if r['condition'] == condition])
            for condition in sorted({r['condition'] for r in records})]


def _by_condition(draw, records, *, share_x=True):
    """The chart draw(records) makes; with conditions in the records, one panel of it per condition."""
    parts = dict(_condition_parts(records))
    if None in parts:
        return draw(records)
    return condition_panels(parts, lambda condition: draw(parts[condition]), share_x=share_x)


def _colour_nights(records, metric, mode):
    """Night spans to shade on a colour-ratio chart: colour is measured in daylight only.

    Only on the time-lapse clock (since a selected frame), where nights fall at the same hours for every
    seedling; since germination each seedling has its own time zero.
    """
    if metric not in SHOOT_COLOUR_METRICS or mode != SELECTED_FRAME:
        return []
    return night_spans((r['hours_from_reference'], r['mode']) for r in records)


def _named_groups(rows):
    """rows for a CSV, with the group column called group_name as in the germination files."""
    return [{('group_name' if key == 'group' else key): value for key, value in row.items()} for row in rows]


class CombinedTab:
    """Combine saved results of several experiments (SPIROs) into one analysis."""

    COLUMNS = (('include', 'Include', 62), ('experiment', 'Experiment', 170), ('plate', 'Plate', 80),
               ('original', 'Original group', 150), ('group', 'Combined group', 150), ('seeds', 'Seeds', 60))

    def __init__(self, app):
        self.app = app
        self.folders = []          # experiment folders, in the order they were added
        self.chosen = {}           # (folder, assay) -> chosen saved results folder
        self.sources, self.problems = [], {}
        self.selection = Selection([])
        self.tab = ttk.Frame(app.nb)
        app.nb.add(self.tab, text='  Combined analysis  ')
        self.status, progress_text = tk.StringVar(), tk.StringVar()
        footer, self.progress = app._progress_footer(self.tab, progress_text)
        ttk.Label(footer, textvariable=self.status, font=UI_FONT_SM).pack(side='left')
        self.saving = SaveIndicator(footer)
        self.pane = pane = ttk.PanedWindow(self.tab, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=4)
        sidebar = StepSidebar(pane)

        step = sidebar.step('Choose the assay')
        self.assay = tk.StringVar(value='germination')
        for key, label in ASSAYS.items():
            ttk.Radiobutton(step, text=label.replace(' assay', ''), value=key, variable=self.assay,
                            command=self.assay_changed, style='Panel.TRadiobutton').pack(anchor='w')
        self.time_controls = ttk.Frame(step, style='Panel.TFrame')
        ttk.Label(self.time_controls, text='Time measured from', style='Sidebar.TLabel').pack(anchor='w', pady=(8, 0))
        self.normalization = tk.StringVar(value=SINCE_GERMINATION)
        for key, label in NORMALIZATIONS.items():
            ttk.Radiobutton(self.time_controls, text=label, value=key, variable=self.normalization,
                            command=self.refresh, style='Panel.TRadiobutton').pack(anchor='w')

        step = sidebar.step('Select analyses')
        RoundedButton(step, text='Add experiment…', bg=PANEL, command=self.add).pack(fill='x')
        self.source_list = ttk.Treeview(step, columns=('experiment', 'saved'), show='headings', height=5)
        self.source_list.heading('experiment', text='Experiment')
        self.source_list.heading('saved', text='Results saved')
        self.source_list.column('experiment', width=150)
        self.source_list.column('saved', width=120, anchor='center')
        self.source_list.pack(fill='x', pady=(8, 4))
        self.source_list.bind('<<TreeviewSelect>>', lambda _e: self.show_saves())
        picker = ttk.Frame(step, style='Panel.TFrame')
        picker.pack(fill='x')
        ttk.Label(picker, text='Use results from', style='Sidebar.TLabel').pack(side='left')
        self.save_choice = tk.StringVar()
        self.save_combo = ttk.Combobox(picker, textvariable=self.save_choice, state='disabled', width=40,
                                       font=UI_FONT)
        self.save_combo.pack(side='right')
        self.save_combo.bind('<<ComboboxSelected>>', lambda _e: self.choose_save())
        self.remove_button = ttk.Button(step, text='Remove experiment', command=self.remove, state='disabled')
        self.remove_button.pack(anchor='w', pady=(6, 0))
        ttk.Label(step, text='The newest saved results are used unless you pick others.',
                  style='Small.Sidebar.TLabel', wraplength=265).pack(anchor='w', pady=(6, 0))

        step = sidebar.step('Build charts')
        self.limit = tk.BooleanVar(value=False)
        ttk.Checkbutton(step, text='Limit to the shortest time-lapse', variable=self.limit,
                        style='Panel.TCheckbutton', command=self.refresh).pack(anchor='w')
        ttk.Label(step, text='Compare groups using', style='Sidebar.TLabel').pack(anchor='w', pady=(8, 0))
        self.unit = tk.StringVar(value='seeds')
        ttk.Radiobutton(step, text='Individual seeds', value='seeds', variable=self.unit,
                        command=self.refresh, style='Panel.TRadiobutton').pack(anchor='w')
        self.plate_unit = ttk.Radiobutton(step, text='Plate averages', value='plates', variable=self.unit,
                                          command=self.refresh, style='Panel.TRadiobutton')
        self.plate_unit.pack(anchor='w')
        self.unit_note = tk.StringVar()
        ttk.Label(step, textvariable=self.unit_note, style='Small.Sidebar.TLabel',
                  wraplength=265).pack(anchor='w', pady=(2, 0))
        self.build_button = RoundedButton(step, text='Build charts', primary=True, bg=PANEL, command=self.build)
        self.build_button.pack(fill='x', pady=8)

        step = sidebar.step('Save results')
        self.save_button = RoundedButton(step, text='Save combined results', primary=True, bg=PANEL,
                                         command=self.save)
        self.save_button.pack(fill='x')
        ttk.Label(step, text='Saved into a new “Combined …” folder: charts as PNG and PDF, the combined data, '
                             'statistics with comparison letters, a summary and a recipe.',
                  style='Small.Sidebar.TLabel', wraplength=265).pack(anchor='w', pady=(6, 0))
        ttk.Button(step, text='Load recipe…', command=self.load_recipe).pack(anchor='w', pady=(8, 0))
        ttk.Label(step, text='A recipe repeats a saved combination: experiments, results, names, exclusions, '
                             'order and colours.', style='Small.Sidebar.TLabel', wraplength=265).pack(anchor='w')
        self.output_dir = None
        self._saving = False

        right = ttk.Frame(pane, padding=(8, 4))
        pane.add(right, weight=1)
        self.warning_text = tk.StringVar()
        self.warning_label = ttk.Label(right, textvariable=self.warning_text, foreground=WARNING,
                                       font=UI_FONT_SM, justify='left')
        self.warning_label.pack(fill='x', pady=(0, 6))
        right.bind('<Configure>', lambda event: self.warning_label.configure(wraplength=max(200, event.width - 20)))
        self.pages = ttk.Notebook(right)
        self.pages.pack(fill='both', expand=True)
        groups_page = ttk.Frame(self.pages, padding=(0, 6))
        self.pages.add(groups_page, text='  Plates and groups  ')
        charts_page = ttk.Frame(self.pages, padding=(0, 6))
        self.pages.add(charts_page, text='  Charts  ')
        right = groups_page
        ttk.Label(right, text='Click a tick to include or exclude a row. Double-click a combined group name to '
                              'rename it. Rows given the same name are merged into one group.',
                  font=UI_FONT_SM, foreground=HINT).pack(anchor='w', pady=(0, 4))
        table = ttk.Frame(right)
        table.pack(fill='both', expand=True)
        self.table = ttk.Treeview(table, columns=[c[0] for c in self.COLUMNS], show='headings',
                                  selectmode='extended')
        for key, title, width in self.COLUMNS:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor='center' if key in ('include', 'seeds', 'plate') else 'w')
        scroll = ttk.Scrollbar(table, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        self.table.tag_configure('excluded', foreground='#777777')
        self.table.bind('<Button-1>', self.table_click)
        self.table.bind('<Double-1>', self.table_double_click)
        self.table.bind('<<TreeviewSelect>>', lambda _e: self.update_buttons())
        self.table.bind('<Control-z>', lambda _e: self.undo())
        buttons = ttk.Frame(right)
        buttons.pack(fill='x', pady=(4, 8))
        self.include_button = ttk.Button(buttons, text='Include', command=lambda: self.set_included(True))
        self.exclude_button = ttk.Button(buttons, text='Exclude', command=lambda: self.set_included(False))
        self.rename_button = ttk.Button(buttons, text='Rename…', command=self.rename)
        self.undo_button = ttk.Button(buttons, text='Undo', command=self.undo)
        for button in (self.include_button, self.exclude_button, self.rename_button):
            button.pack(side='left', padx=(0, 6))
        self.undo_button.pack(side='right')
        heading = ttk.Frame(right)
        heading.pack(fill='x')
        ttk.Label(heading, text='Combined groups', font=UI_FONT_BOLD).pack(side='left')
        ttk.Label(heading, text='Chart order and colours', font=UI_FONT_SM, foreground=HINT).pack(
            side='left', padx=10)
        self.colour_button = ttk.Button(heading, text='Colour…', command=self.choose_colour)
        self.down_button = ttk.Button(heading, text='Move down', command=lambda: self.move_group(1))
        self.up_button = ttk.Button(heading, text='Move up', command=lambda: self.move_group(-1))
        for button in (self.colour_button, self.down_button, self.up_button):
            button.pack(side='right', padx=(6, 0))
        self.summary = ttk.Treeview(right, columns=('group', 'seeds', 'plates', 'experiments', 'note'),
                                    show='headings', height=6, selectmode='browse')
        for key, title, width in (('group', 'Group', 170), ('seeds', 'Seeds', 70), ('plates', 'Plates', 70),
                                  ('experiments', 'Experiments', 95), ('note', 'Note', 260)):
            self.summary.heading(key, text=title)
            self.summary.column(key, width=width, anchor='w' if key in ('group', 'note') else 'center')
        self.summary.pack(fill='x', pady=(4, 0))
        self.summary.bind('<<TreeviewSelect>>', lambda _e: self.update_buttons())
        self.order, self.colors = [], {}

        bar = ttk.Frame(charts_page)
        bar.pack(pady=(0, 4))
        self.view = tk.StringVar()
        self.view_combo = ttk.Combobox(bar, textvariable=self.view, state='readonly', width=26, font=UI_FONT)
        self.view_combo.pack(side='left', padx=4)
        self.metric = tk.StringVar()
        self.metric_combo = ttk.Combobox(bar, textvariable=self.metric, state='readonly', width=30, font=UI_FONT)
        self.chart_group = tk.StringVar()
        self.group_combo = ttk.Combobox(bar, textvariable=self.chart_group, state='readonly', width=20,
                                        font=UI_FONT)
        for combo in (self.view_combo, self.metric_combo, self.group_combo):
            combo.bind('<<ComboboxSelected>>', lambda _e: self.show_chart_controls())
        self.chart_note = tk.StringVar()
        ttk.Label(charts_page, textvariable=self.chart_note, foreground=HINT, font=UI_FONT_SM).pack()
        self.chart_canvas = tk.Canvas(charts_page, bg=BG, highlightthickness=0)
        self.chart_canvas.pack(fill='both', expand=True)
        self.chart_canvas.bind('<Configure>', lambda _e: self.draw_chart())
        self.built, self._charts, self._duration_ok = None, {}, None
        self.assay_changed()

    # ── sources ──────────────────────────────────────────────────────────

    def add(self):
        if self.app.inputs_locked():
            return
        chosen = filedialog.askdirectory(title='Select an experiment folder (or its results folder)',
                                         parent=self.app)
        if not chosen:
            return
        saves = [save for assay in ASSAYS for save in find_saves(chosen, assay)]
        if not saves:
            messagebox.showinfo('No saved results', 'No saved germination, root or shoot results were found '
                                'there. Save results in that experiment first.', parent=self.app)
            return
        folder = experiment_folder(saves[0])
        if folder in self.folders:
            self.status.set(f'{folder.name} is already in the list.')
            return
        self.folders.append(folder)
        assay = _save_assay(chosen)
        if assay is not None:
            # A specific saved results folder was picked: use it for its assay.
            self.chosen[(folder, assay)] = Path(chosen)
        self.load()

    def remove(self):
        selected = self.source_list.selection()
        if selected and not self.app.inputs_locked():
            folder = self.folders[int(selected[0])]
            self.folders.remove(folder)
            for key in [key for key in self.chosen if key[0] == folder]:
                del self.chosen[key]
            self.load()

    def show_saves(self):
        selected = self.source_list.selection()
        self.remove_button.configure(state='normal' if selected else 'disabled')
        if not selected:
            self.save_combo.configure(state='disabled', values=())
            self.save_choice.set('')
            return
        folder = self.folders[int(selected[0])]
        saves = find_saves(folder, self.assay.get())
        self.save_combo.configure(values=[saved_at(save, include_plates=True) for save in saves],
                                  state='readonly' if saves else 'disabled')
        current = self.chosen.get((folder, self.assay.get()))
        if current not in saves:
            current = saves[0] if saves else None
        self.save_choice.set(saved_at(current, include_plates=True) if current else 'None saved')

    def choose_save(self):
        selected = self.source_list.selection()
        if not selected:
            return
        folder = self.folders[int(selected[0])]
        saves = find_saves(folder, self.assay.get())
        index = self.save_combo.current()
        if 0 <= index < len(saves):
            self.chosen[(folder, self.assay.get())] = saves[index]
            self.load()

    def assay_changed(self):
        if self.assay.get() == 'germination':
            self.time_controls.pack_forget()
        else:
            self.time_controls.pack(fill='x')
        self.load()

    def load(self):
        """Read the chosen saved results of every experiment for the current assay."""
        assay = self.assay.get()
        previous = self.selection.rows
        self.sources, self.problems = [], {}
        for folder in self.folders:
            saves = find_saves(folder, assay)
            save = self.chosen.get((folder, assay))
            if save not in saves:
                save = saves[0] if saves else None
            if save is None:
                self.problems[folder] = f'no saved {ASSAYS[assay].lower()} results'
                continue
            try:
                source = load_source(save, assay)
            except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
                self.problems[folder] = f'could not be read ({error})'
                continue
            source.folder = folder
            self.sources.append(source)
        unique_names(self.sources)
        if assay != 'germination' and self.sources:
            # Saves keep only the time reference chosen in the root or shoot tab: follow it when the
            # current one is in none of them.
            current = self.normalization.get()
            other = next(key for key in NORMALIZATIONS if key != current)
            if (not any(current in source.measurements for source in self.sources)
                    and any(other in source.measurements for source in self.sources)):
                self.normalization.set(other)
        self.selection = Selection(self.sources)
        for key, row in self.selection.rows.items():
            if key in previous:
                row.update(include=previous[key]['include'], name=previous[key]['name'])
        selected = self.source_list.selection()
        self.source_list.delete(*self.source_list.get_children())
        names = {source.folder: source for source in self.sources}
        for index, folder in enumerate(self.folders):
            source = names.get(folder)
            self.source_list.insert('', 'end', iid=str(index), values=(
                source.name if source else folder.name, saved_at(source.save) if source else 'None'))
        if selected and self.source_list.exists(selected[0]):
            self.source_list.selection_set(selected[0])
        self.show_saves()
        self.refresh()

    # ── groups table ─────────────────────────────────────────────────────

    def refresh(self):
        selected = set(self.table.selection())
        top = self.table.yview()[0]
        self.table.delete(*self.table.get_children())
        for key in self.selection.keys():
            row = self.selection.rows[key]
            iid = json.dumps(key)
            self.table.insert('', 'end', iid=iid, tags=() if row['include'] else ('excluded',), values=(
                '☑' if row['include'] else '☐', key[0], key[1], key[2], row['name'], row['seeds']))
        self.table.selection_set([iid for iid in selected if self.table.exists(iid)])
        self.table.yview_moveto(top)
        entries = {entry['group']: entry for entry in self.selection.summary()}
        self.order = [name for name in self.order if name in entries] + sorted(
            name for name in entries if name not in self.order)
        self.colors = default_colors(self.order, self.colors)
        chosen = self.summary.selection()
        self.summary.delete(*self.summary.get_children())
        for index, name in enumerate(self.order):
            entry = entries[name]
            note = 'Single plate' if entry['plates'] == 1 else ''
            self.summary.tag_configure(f'colour{index}', foreground=self.colors[name])
            self.summary.insert('', 'end', iid=name, tags=(f'colour{index}',), values=(
                f'■  {name}', entry['seeds'], entry['plates'], entry['experiments'], note))
        if chosen and self.summary.exists(chosen[0]):
            self.summary.selection_set(chosen[0])
        allowed = self.plates_allowed()
        self.plate_unit.configure(state='normal' if allowed else 'disabled')
        if not allowed and self.unit.get() == 'plates':
            self.unit.set('seeds')
        self.unit_note.set('' if allowed else 'Plate averages need at least 3 plates in every group.')
        lines = [f'{folder.name}: {problem}.' for folder, problem in self.problems.items()]
        if self.sources:
            lines += combine_warnings(self.sources, self.selection, self.assay.get(), self._normalization())
        self.warning_text.set('\n'.join(f'⚠ {line}' for line in lines))
        if not self.folders:
            self.status.set('Add the experiments to combine. Each needs saved results of the chosen assay.')
        self.chart_note.set('The selection changed since these charts were built. Build charts again to update '
                            'them.' if self.built and self.built['signature'] != self._signature() else '')
        self.update_buttons()

    def _normalization(self):
        return None if self.assay.get() == 'germination' else self.normalization.get()

    def plates_allowed(self):
        entries = self.selection.summary()
        return bool(entries) and all(entry['plates'] >= 3 for entry in entries)

    def _signature(self):
        rows = tuple((key, row['include'], row['name']) for key, row in sorted(self.selection.rows.items()))
        return (self.assay.get(), self._normalization(), tuple(source.save for source in self.sources), rows,
                self.limit.get(), self.unit.get())

    def update_buttons(self):
        busy = self.app.inputs_locked()
        state = 'normal' if self.table.selection() and not busy else 'disabled'
        for button in (self.include_button, self.exclude_button, self.rename_button):
            button.configure(state=state)
        self.undo_button.configure(state='normal' if self.selection.can_undo() and not busy else 'disabled')
        chosen = self.summary.selection()
        index = self.order.index(chosen[0]) if chosen and chosen[0] in self.order else None
        self.up_button.configure(state='normal' if index else 'disabled')
        self.down_button.configure(state='normal' if index is not None and index < len(self.order) - 1
                                   else 'disabled')
        self.colour_button.configure(state='normal' if index is not None else 'disabled')
        ready = bool(self.selection.summary()) and not busy
        self.build_button.configure(command=self.build if ready else None)
        self.save_button.configure(command=self.save if ready and not self._saving else None)

    # ── group order and colours ──────────────────────────────────────────

    def move_group(self, step):
        chosen = self.summary.selection()
        if not chosen or chosen[0] not in self.order:
            return
        index = self.order.index(chosen[0])
        target = index + step
        if 0 <= target < len(self.order):
            self.order[index], self.order[target] = self.order[target], self.order[index]
            self._charts.clear()
            self.refresh()
            self.summary.see(chosen[0])
            self.draw_chart()

    def choose_colour(self):
        chosen = self.summary.selection()
        if not chosen or chosen[0] not in self.colors:
            return
        _, colour = colorchooser.askcolor(self.colors[chosen[0]], title=f'Colour of {chosen[0]}', parent=self.app)
        if colour:
            self.colors[chosen[0]] = colour
            self._charts.clear()
            self.refresh()
            self.draw_chart()

    # ── charts ───────────────────────────────────────────────────────────

    def build(self):
        if self.app.inputs_locked() or not self.selection.summary():
            return
        assay, normalization = self.assay.get(), self._normalization()
        spans = duration_spans(self.sources, self.selection, assay, normalization)
        cutoff = None
        if durations_differ(spans):
            if self.limit.get():
                cutoff = min(span[1] for span in spans.values())
            elif (assay, normalization, tuple(sorted(spans.items()))) != self._duration_ok:
                differs, consequence = duration_message(spans, assay)
                if not messagebox.askyesno(
                        'Time-lapses differ in length',
                        f'{differs}\n\n{consequence}\n\nThis can make the comparison misleading. Proceed with the '
                        'combined analysis?\n\nChoose No to go back: re-run the individual analyses first, or tick '
                        '“Limit to the shortest time-lapse”.', icon='warning', parent=self.app):
                    self.status.set('Charts not built. Re-run the individual analyses, or limit the analysis to '
                                    'the shortest time-lapse.')
                    return
                self._duration_ok = (assay, normalization, tuple(sorted(spans.items())))
        rows = limit_to(combined_rows(self.sources, self.selection, assay, normalization), assay, cutoff)
        if rows.empty:
            self.status.set('Nothing to chart: none of the included rows has data for this time axis.')
            return
        plates = self.unit.get() == 'plates' and self.plates_allowed()
        built = dict(assay=assay, normalization=normalization, rows=rows, cutoff=cutoff, plates=plates,
                     experiments=[source.name for source in self.sources if source.name in set(rows['experiment'])],
                     signature=self._signature(), tracks={})
        if assay == 'germination':
            built['statistics'] = germination_statistics(rows, self.order, plates)
            views = ('All groups', 'Each group by experiment', 'Germination time')
            built['metrics'] = {}
        else:
            built['metrics'] = growth_metrics(rows, ROOT_METRICS if assay == 'root' else SHOOT_METRICS)
            built['experiment_of'] = dict(zip(rows['plate_id'], rows['experiment']))
            views = ('All groups', 'Each group by experiment', '24 h bar chart')
        self.built, self._charts = built, {}
        self.view_combo.configure(values=views)
        if self.view.get() not in views:
            self.view.set(views[0])
        labels = list(built['metrics'].values())
        self.metric_combo.configure(values=labels)
        if labels and self.metric.get() not in labels:
            self.metric.set(labels[0])
        groups = [name for name in self.order if name in set(rows['group'])]
        self.group_combo.configure(values=groups)
        if groups and self.chart_group.get() not in groups:
            self.chart_group.set(groups[0])
        seeds = rows[['plate_id', 'seed_id']].drop_duplicates().shape[0]
        limit = f', cut at {cutoff:.0f} h' if cutoff is not None else ''
        self.status.set(f'Charts built: {seeds} seeds, {len(groups)} groups, {len(built["experiments"])} '
                        f'experiments{limit}. Statistics compare {"plate averages" if plates else "seeds"}.')
        self.chart_note.set('')
        self.pages.select(1)
        self.show_chart_controls()

    def show_chart_controls(self):
        view = self.view.get()
        growth = bool(self.built) and self.built['assay'] != 'germination'
        self.metric_combo.pack_forget()
        self.group_combo.pack_forget()
        if growth:
            self.metric_combo.pack(side='left', padx=4)
        if view == 'Each group by experiment':
            self.group_combo.pack(side='left', padx=4)
        self.draw_chart()

    def _metric_key(self):
        return next((key for key, label in self.built['metrics'].items() if label == self.metric.get()), None)

    def tracks(self, metric):
        cache = self.built['tracks']
        if metric not in cache:
            cache[metric] = growth_tracks(self.built['rows'], metric)
        return cache[metric]

    def endpoints(self, metric):
        key = ('endpoints', metric)
        if key not in self.built:
            self.built[key] = growth_endpoints(self.tracks(metric), metric, self.order, self.built['plates'])
        return self.built[key]

    def figure(self, view, metric, group):
        built, order = self.built, [name for name in self.order if name in set(self.built['rows']['group'])]
        colors = self.colors
        if built['assay'] == 'germination':
            if view == 'Each group by experiment':
                return germination_group_chart(built['rows'], group, built['experiments'])
            if view == 'Germination time':
                return germination_time_chart(built['statistics'], order, colors)
            return germination_chart(built['rows'], order, colors)
        label = built['metrics'][metric]
        xlabel = f'Hours since {NORMALIZATIONS[built["normalization"]].lower()}'
        if view == 'Each group by experiment':
            return growth_group_chart(self.tracks(metric), group, label, xlabel, built['experiment_of'],
                                      built['experiments'], metric=metric)
        if view == '24 h bar chart':
            return endpoint_chart(self.endpoints(metric), metric, built['metrics'], xlabel, order, built['plates'])
        return growth_chart(self.tracks(metric), label, built['normalization'], order, colors, metric=metric)

    # ── saving and recipes ───────────────────────────────────────────────

    def recipe(self):
        folder_of = {source.name: source.folder for source in self.sources}
        return {'format': RECIPE_FORMAT, 'assay': self.assay.get(), 'normalization': self._normalization(),
                'limit_to_shortest_time_lapse': self.limit.get(), 'compare': self.unit.get(),
                'experiments': [{'folder': str(source.folder), 'name': source.name, 'results': str(source.save)}
                                for source in self.sources],
                'rows': [{'folder': str(folder_of[experiment]), 'plate': plate, 'original_group': original,
                          'include': row['include'], 'name': row['name']}
                         for (experiment, plate, original), row in sorted(self.selection.rows.items())],
                'order': list(self.order), 'colors': dict(self.colors)}

    def save(self):
        if self._saving or self.app.inputs_locked() or not self.selection.summary():
            return
        if not self.built or self.built['signature'] != self._signature():
            self.build()
            if not self.built or self.built['signature'] != self._signature():
                return
        initial = self.output_dir or (self.folders[0].parent if self.folders else None)
        chosen = filedialog.askdirectory(title='Choose where to save the combined analysis', parent=self.app,
                                         initialdir=str(initial) if initial else None)
        if not chosen:
            return
        self.output_dir = Path(chosen)
        stamp = datetime.now()
        out = self.output_dir / f'Combined {ASSAYS[self.built["assay"]]} {stamp:%Y-%m-%d_%H-%M-%S}'
        built, order, colors = self.built, list(self.order), dict(self.colors)
        summary = summary_text(built, self.sources, self.selection, order,
                               combine_warnings(self.sources, self.selection, built['assay'], built['normalization']),
                               f'{stamp:%Y-%m-%d %H:%M}')
        recipe = self.recipe()
        self._saving = True
        self.update_buttons()
        self.saving.start('Saving results…')

        def finish(error):
            self._saving = False
            self.update_buttons()
            if error:
                self.saving.finish('Saving failed')
                messagebox.showerror('Saving failed', error, parent=self.app)
            else:
                self.saving.finish(f'Results saved in {out.name}')
                self.status.set(f'Saved in {out}')

        def worker():
            try:
                write_combined(out, built, order, colors, summary, recipe,
                               lambda done, total: self.app.after(0, self.saving.update, done, total))
            except Exception as error:
                self.app.after(0, finish, str(error))
            else:
                self.app.after(0, finish, None)

        threading.Thread(target=worker, daemon=True).start()

    def load_recipe(self):
        if self.app.inputs_locked() or self._saving:
            return
        path = filedialog.askopenfilename(title='Load a combined analysis recipe', parent=self.app,
                                          filetypes=[('Recipe', 'recipe.json'), ('JSON', '*.json')])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding='utf-8'))
            if not isinstance(data, dict) or data.get('format') != RECIPE_FORMAT or data.get('assay') not in ASSAYS:
                raise ValueError('This file is not a combined analysis recipe.')
            experiments, rows = list(data['experiments']), list(data['rows'])
        except (OSError, ValueError, KeyError, TypeError) as error:
            messagebox.showerror('Load recipe', str(error), parent=self.app)
            return
        assay, problems = data['assay'], []
        self.folders, self.chosen = [], {}
        for experiment in experiments:
            folder = Path(experiment.get('folder', ''))
            if not folder.is_dir():
                problems.append(f'{experiment.get("name", folder.name)}: folder not found ({folder})')
                continue
            self.folders.append(folder)
            save = Path(experiment.get('results', ''))
            if save in find_saves(folder, assay):
                self.chosen[(folder, assay)] = save
            else:
                problems.append(f'{experiment.get("name", folder.name)}: the saved results of the recipe are gone; '
                                'the newest are used')
        self.assay.set(assay)
        if data.get('normalization') in NORMALIZATIONS:
            self.normalization.set(data['normalization'])
        self.limit.set(data.get('limit_to_shortest_time_lapse') is True)
        self.unit.set('plates' if data.get('compare') == 'plates' else 'seeds')
        self.selection = Selection([])
        self.assay_changed()
        name_of = {source.folder: source.name for source in self.sources}
        applied = 0
        for row in rows:
            key = (name_of.get(Path(row.get('folder', ''))), str(row.get('plate')), str(row.get('original_group')))
            if key in self.selection.rows and isinstance(row.get('name'), str) and row['name'].strip():
                self.selection.rows[key].update(include=row.get('include') is not False, name=row['name'].strip())
                applied += 1
        if isinstance(data.get('order'), list):
            self.order = [name for name in data['order'] if isinstance(name, str)]
        if isinstance(data.get('colors'), dict):
            self.colors = {name: colour for name, colour in data['colors'].items()
                           if isinstance(colour, str) and colour.startswith('#')}
        self.built, self._charts = None, {}
        self.refresh()
        self.draw_chart()
        missing = len(rows) - applied
        if missing:
            problems.append(f'{missing} plate/group row{"s" if missing != 1 else ""} of the recipe no longer exist')
        self.status.set(f'Recipe loaded from {Path(path).parent.name}.' + (' Check the warnings.' if problems else ''))
        if problems:
            messagebox.showwarning('Recipe loaded with changes', '\n'.join(problems), parent=self.app)

    def draw_chart(self):
        canvas = self.chart_canvas
        if not self.built:
            self.app._draw_chart_canvas(canvas, None, 'Build charts to see them here.')
            return
        metric = self._metric_key() if self.built['assay'] != 'germination' else None
        view, group = self.view.get(), self.chart_group.get()
        key = (view, metric, group if view == 'Each group by experiment' else None)
        if key not in self._charts:
            if len(self._charts) > 24:
                self._charts.clear()
            self._charts[key] = self.app._raster_chart(self.figure(view, metric, group))
        self.app._draw_chart_canvas(canvas, self._charts[key], '')

    def _keys(self, iids=None):
        return [tuple(json.loads(iid)) for iid in (self.table.selection() if iids is None else iids)]

    def table_click(self, event):
        if self.table.identify_region(event.x, event.y) != 'cell' or self.table.identify_column(event.x) != '#1':
            return None
        iid = self.table.identify_row(event.y)
        if not iid or self.app.inputs_locked():
            return 'break'
        # Toggle the clicked row, or every selected row when it is part of the selection.
        iids = self.table.selection() if iid in self.table.selection() else (iid,)
        include = not self.selection.rows[tuple(json.loads(iid))]['include']
        self.set_included(include, iids)
        return 'break'

    def table_double_click(self, event):
        if self.table.identify_column(event.x) != '#5':
            return
        iid = self.table.identify_row(event.y)
        if iid:
            if iid not in self.table.selection():
                self.table.selection_set(iid)
            self.rename()

    def set_included(self, include, iids=None):
        if not self.app.inputs_locked() and self.selection.set_included(self._keys(iids), include):
            self.status.set('Rows included.' if include else 'Rows excluded.')
            self.refresh()

    def rename(self):
        keys = self._keys()
        if not keys or self.app.inputs_locked():
            return
        current = self.selection.rows[keys[0]]['name']
        name = ask_label(self.app, 'Rename group', f'Combined group name for {len(keys)} row'
                         f'{"s" if len(keys) > 1 else ""}', current,
                         [row['name'] for row in self.selection.rows.values()], snap=True)
        if not name:
            return
        others = [key for key in self.selection.merged_with(name) if key not in keys]
        if self.selection.rename(keys, name):
            entry = next(e for e in self.selection.summary() if e['group'] == name)
            merged = f'Merged into “{name}”' if others else f'Renamed to “{name}”'
            self.status.set(f'{merged}: {entry["seeds"]} seeds on {entry["plates"]} plate'
                            f'{"s" if entry["plates"] != 1 else ""}. Undo reverts this.')
            self.refresh()

    def undo(self):
        if self.app.inputs_locked():
            return 'break'
        description = self.selection.undo()
        if description:
            self.status.set(f'Undone: {description}.')
            self.refresh()
        return 'break'


class SpiroApp(SpiroBase):
    """Alternative UI that uses the original scale, drift, and germination tools."""

    def __init__(self):
        # The base window reads the fonts and button class while it builds, so swap them first.
        use_sleek_style(sys.modules[__name__], spiro_style, spiro_live)
        super().__init__()

    def _build_ui(self):
        share_fonts(sys.modules[__name__], spiro_style, spiro_live)
        apply_sleek_theme(self)
        self._set_icon()
        self.title('SPIRO Analyzer')
        self._dark_title_bar()
        # Again once the window is on screen, in case its frame did not exist yet.
        self.after(200, self._dark_title_bar)
        self._system_job = None
        self._autosave_job = None
        self._restored_session = None
        self._setup_save_job = None
        self._selecting_experiment = False
        self._showing_drift = False
        self._stack_crop_state = None
        self._crop_drag = None
        self._crop_live = None
        self._crop_view = None
        ttk.Style(self).configure('Small.Sidebar.TLabel', font=UI_FONT_SM)
        self._system_job_pane = None
        self._busy_banners, self._tab_titles = {}, {}
        self._full_cache, self._full_loading, self._full_waiting = {}, None, []
        self._germ_full_note = ''
        self._germ_trial = None
        self.growth_normalization_default = None
        self.growth_normalization_overrides = {}
        self.systems = {}
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill='both', expand=True, padx=4, pady=4)
        self._build_setup()
        self._build_germination()
        self.systems['root'] = SystemAssay(self, 'Root system growth', ROOT_METRICS, ROOT_LAYERS)
        self.systems['shoot'] = SystemAssay(self, 'Shoot system growth', SHOOT_METRICS, SHOOT_LAYERS)
        self.combined = CombinedTab(self)
        self._build_info()
        for system in (*self.systems.values(), self.combined):
            self._busy_banner(system.tab, system.pane)
        self._set_workflow_tabs_enabled(False)
        self._update_setup_controls()
        self.nb.bind('<<NotebookTabChanged>>', self._on_tab_change)
        self.protocol('WM_DELETE_WINDOW', self._on_window_close)

    def _build_info(self):
        page = self._info_tab = ttk.Frame(self.nb, padding=(12, 10))
        self.nb.add(page, text='  Info  ')

        navigation = ttk.Frame(page, style='Card.TFrame', padding=8)
        navigation.pack(side='left', fill='y', padx=(0, 18))
        menu = ttk.Treeview(navigation, show='tree', selectmode='browse', height=len(INFO_TOPICS))
        widest = max(self.tk.call('font', 'measure', UI_FONT, topic) for topic in INFO_TOPICS)
        menu.column('#0', width=max(225, widest + 36), stretch=False)
        for topic in INFO_TOPICS:
            menu.insert('', 'end', iid=topic, text=topic)
        menu.pack(fill='x')

        reading = ttk.Frame(page, padding=(10, 4))
        reading.pack(side='left', fill='both', expand=True)
        article = tk.Text(reading, wrap='word', width=1, height=1, bg=BG, fg=FG, borderwidth=0,
                          highlightthickness=0, padx=8, pady=10, font=('Segoe UI', 12),
                          selectbackground=SELECTED, selectforeground=HEADING, exportselection=False)
        scroll = ttk.Scrollbar(reading, orient='vertical', command=article.yview)
        article.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        article.pack(side='left', fill='both', expand=True)
        article.tag_configure('title', foreground=HEADING, font=('Segoe UI', 22, 'bold'), spacing3=18)
        article.tag_configure('heading', foreground=HEADING, font=('Segoe UI', 13, 'bold'), spacing3=4)
        article.tag_configure('paragraph', spacing2=4, spacing3=15)
        article.bind('<Configure>', lambda event: article.tag_configure(
            'paragraph', rmargin=max(0, event.width - 850)))
        # Web addresses in the text open in the browser.
        article.tag_configure('link', foreground=ACCENT, underline=True)
        article.tag_bind('link', '<Enter>', lambda _e: article.configure(cursor='hand2'))
        article.tag_bind('link', '<Leave>', lambda _e: article.configure(cursor=''))
        links = {}

        def open_link(event):
            index = article.index(f'@{event.x},{event.y}')
            url = next((links[tag] for tag in article.tag_names(index) if tag in links), None)
            if url:
                webbrowser.open(url)

        article.tag_bind('link', '<Button-1>', open_link)

        def show_topic(_event=None):
            selection = menu.selection()
            if not selection:
                return
            topic = selection[0]
            article.configure(state='normal')
            article.delete('1.0', 'end')
            if links:
                article.tag_delete(*links)
                links.clear()
            article.insert('end', f'{topic}\n', 'title')
            for heading, paragraph in INFO_TOPICS[topic]:
                article.insert('end', f'{heading}\n', 'heading')
                for index, part in enumerate(re.split(r'(https?://[^\s,;]+[^\s,;.)])', paragraph)):
                    if index % 2:
                        tag = f'link{len(links)}'
                        links[tag] = part
                        article.insert('end', part, ('paragraph', 'link', tag))
                    else:
                        article.insert('end', part, 'paragraph')
                article.insert('end', '\n', 'paragraph')
            article.configure(state='disabled')
            article.yview_moveto(0)

        menu.bind('<<TreeviewSelect>>', show_topic)
        default = next(iter(INFO_TOPICS))
        menu.selection_set(default)
        menu.focus(default)
        show_topic()

    def _dark_title_bar(self):
        """Black title bar with the title in SPIRO green (Windows 11; ignored elsewhere)."""
        if sys.platform != 'win32':
            return
        try:
            import ctypes
            self.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.winfo_id())
            red, green, blue = (int(GREEN[i:i+2], 16) for i in (1, 3, 5))
            # Dark mode (20), caption colour (35) and title text colour (36); colours are 0x00BBGGRR.
            for attribute, value in ((20, 1), (35, 0x000000), (36, blue << 16 | green << 8 | red)):
                data = ctypes.c_int(value)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(data), ctypes.sizeof(data))
        except (AttributeError, OSError):
            pass

    def _build_setup(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text='  Image preparation  ')
        self._load_var = tk.StringVar()
        footer, self._load_prog = self._progress_footer(page, self._load_var)
        self._load_footer = footer
        self._px_var = tk.StringVar(value='—')
        ttk.Label(footer, text='Scale', font=UI_FONT_SM).pack(side='left', padx=(0, 10))
        ttk.Label(footer, textvariable=self._px_var, foreground=HEADING).pack(side='left')
        ttk.Label(footer, text='px/cm', font=UI_FONT_SM).pack(side='left', padx=5)
        self._drift_progress_text = tk.StringVar()
        self._drift_footer, self._drift_progress = self._progress_footer(page, self._drift_progress_text)
        self._drift_info, self._drift_notice = tk.StringVar(), tk.StringVar()
        ttk.Label(self._drift_footer, textvariable=self._drift_info, font=UI_FONT_SM).pack(side='left')
        self._setup_save = SaveIndicator(self._drift_footer)
        self._drift_footer.pack_forget()

        self._setup_split = pane = ttk.PanedWindow(page, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=4)
        self._setup_tab = page
        self._busy_banner(page, pane)
        self._setup_sidebar = sidebar = StepSidebar(pane)
        opening = sidebar.step('Open data')
        RoundedButton(opening, text='Open experiment', primary=True, bg=PANEL,
                      command=self._open_folder).pack(fill='x', pady=(0, 7))
        RoundedButton(opening, text='Load session', bg=PANEL, command=self._load_session).pack(fill='x')

        information = sidebar.step('Experiment information')
        self._exp_var = tk.StringVar(value='No experiment loaded')
        ttk.Label(information, textvariable=self._exp_var, style='Sidebar.TLabel',
                  foreground=HEADING, wraplength=265).pack(fill='x', pady=(0, 8))
        columns = ('Plate', 'Total', 'Day', 'Night')
        self._plate_tree = ttk.Treeview(information, columns=columns, show='headings', height=5)
        for column, width in zip(columns, (70, 50, 50, 55)):
            self._plate_tree.heading(column, text=column)
            self._plate_tree.column(column, width=width, anchor='center')
        self._plate_tree.pack(fill='x')
        self._exp_start_var = tk.StringVar()
        ttk.Label(information, textvariable=self._exp_start_var, style='Sidebar.TLabel',
                  foreground=HINT).pack(anchor='w', pady=(8, 6))
        self._exp_start_btn = RoundedButton(information, text='Edit experiment start…', bg=PANEL,
                                            command=self._edit_experiment_start)
        self._exp_start_btn.pack(fill='x')

        scale_card = sidebar.step('Scale calibration', on_open=lambda: self._setup_preview(False))
        RoundedButton(scale_card, text='Autodetect scale bar', bg=PANEL,
                      command=self._auto_scale).pack(fill='x', pady=(0, 10))
        ttk.Label(scale_card, text='Override (px/cm)', style='Sidebar.TLabel').pack(anchor='w')
        manual = ttk.Frame(scale_card, style='Panel.TFrame')
        manual.pack(fill='x')
        self._manual_px = tk.StringVar()
        entry = ttk.Entry(manual, textvariable=self._manual_px, width=12)
        entry.pack(side='left', fill='x', expand=True, padx=(0, 8), ipady=5)
        entry.bind('<Return>', lambda _event: self._apply_manual_px())
        RoundedButton(manual, text='Apply', bg=PANEL, command=self._apply_manual_px).pack(side='left')
        self._scale_status = tk.StringVar()
        ttk.Label(scale_card, textvariable=self._scale_status, wraplength=265,
                  style='Sidebar.TLabel').pack(anchor='w', pady=(8, 0))
        self._build_scale_preview(pane)

        self._drift_step = section = sidebar.step('Drift correction', on_open=lambda: self._setup_preview(True))
        row = ttk.Frame(section, style='Panel.TFrame')
        row.pack(fill='x', pady=4)
        ttk.Label(row, text='Reference', style='Panel.TLabel').pack(side='left')
        self._drift_ref_combo = ttk.Combobox(row, state='readonly', width=16, font=UI_FONT)
        self._drift_ref_combo.pack(side='right')
        self._drift_ref_combo.bind('<<ComboboxSelected>>', self._drift_select_reference)
        self._drift_run_btn = RoundedButton(section, text='Run drift correction', primary=True, bg=PANEL,
                                            command=self._run_drift)
        self._drift_run_btn.pack(fill='x')
        self._use_drift = tk.BooleanVar(value=True)
        self._use_drift_btn = ttk.Checkbutton(section, text='Use corrected data for analysis',
                                               variable=self._use_drift, command=self._change_analysis_source,
                                               style='Panel.TCheckbutton')
        self._use_drift_btn.pack(anchor='w')
        self._save_edits_step = save = sidebar.step('Save the edits')
        self._export_corrected_stacks = tk.BooleanVar(value=False)
        self._save_drift_tiff_btn = ttk.Checkbutton(save, text='Save drift-corrected image stacks',
                                                    variable=self._export_corrected_stacks,
                                                    style='Panel.TCheckbutton')
        self._save_drift_tiff_btn.pack(anchor='w')
        row = ttk.Frame(save, style='Panel.TFrame')
        row.pack(fill='x', pady=(2, 0), padx=(22, 0))
        ttk.Label(row, text='Format', style='Panel.TLabel').pack(side='left')
        self._stack_format = tk.StringVar(value='TIFF')
        self._stack_format_combo = ttk.Combobox(row, textvariable=self._stack_format, values=tuple(STACK_FORMATS),
                                                state='readonly', width=7, font=UI_FONT)
        self._stack_format_combo.pack(side='right')
        self._stack_format_hint = tk.StringVar()
        ttk.Label(save, textvariable=self._stack_format_hint, style='Small.Sidebar.TLabel',
                  wraplength=243).pack(anchor='w', padx=(22, 0), pady=(2, 4))

        def describe(*_):
            chosen = self._stack_format.get()
            self._stack_format_hint.set(
                'Full resolution, calibrated in cm: for measuring in ImageJ/Fiji.' if chosen == 'TIFF' else
                f'At most {MOVIE_MAX_SIDE[STACK_FORMATS[chosen]]} px wide or high, {MOVIE_FPS} frames per second: '
                + ('for slides and talks.' if chosen == 'MP4' else
                   'for web pages and e-mail. For slides, MP4 is sharper and several times smaller.'))
        self._stack_format.trace_add('write', describe)
        describe()
        self._night_grayscale = tk.BooleanVar(value=False)
        self._night_grayscale_btn = ttk.Checkbutton(save, text='Convert night images to greyscale',
                                                    variable=self._night_grayscale, style='Panel.TCheckbutton',
                                                    command=lambda: self._setup_preview(True))
        self._night_grayscale_btn.pack(anchor='w')
        self._crop_enabled = tk.BooleanVar(value=False)
        self._crop_toggle = ttk.Checkbutton(save, text='Crop unnecessary area', variable=self._crop_enabled,
                                            command=self._toggle_crop, style='Panel.TCheckbutton')
        self._crop_toggle.pack(anchor='w')
        self._stack_crop_info = tk.StringVar()
        self._stack_crop_label = ttk.Label(save, textvariable=self._stack_crop_info, style='Small.Sidebar.TLabel',
                                           wraplength=265)
        self._save_edits_btn = RoundedButton(save, text='Save', primary=True, bg=PANEL, command=self._save_setup_edits)
        self._save_edits_btn.pack(fill='x', pady=(5, 0))

        self._drift_section = preview = ttk.Frame(self._setup_split, padding=(6, 2))
        ttk.Label(preview, textvariable=self._drift_notice, wraplength=670,
                  font=UI_FONT_SM).pack(side='bottom', anchor='w', padx=8)
        ttk.Label(preview, text='Scroll to zoom · Drag to pan both previews',
                  foreground=HINT, font=UI_FONT_SM).pack(pady=5)
        bar = ttk.Frame(preview)
        bar.pack(pady=(0, 5))
        self._drift_frame_number = tk.StringVar(value='—')
        self._drift_play_btn, self._drift_slider, self._drift_speed = self._build_playback(
            bar, self._drift_toggle_play, self._on_drift_slide, frame_number=self._drift_frame_number,
            frame_width=155, speed_width=52)
        self._drift_interior = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text='Plate interior only', variable=self._drift_interior,
                        command=self._drift_reset_zoom).pack(side='left', padx=4)
        self._drift_plate_var = tk.StringVar()
        self._drift_plate_combo = self._plate_picker(bar, self._drift_plate_var, self._drift_load_plate)
        self._drift_plate_combo.master.pack_configure(side='left')
        split = ttk.Frame(preview)
        split.pack(fill='both', expand=True)
        split.rowconfigure(0, weight=1)
        split.columnconfigure((0, 1), weight=1, uniform='drift_comparison')
        self._drift_zoom, self._drift_pan, self._drift_viewports = 1.0, (0.0, 0.0), {}
        self._drift_drag_start = None
        canvases, self._drift_labels = [], {}
        for column, title in enumerate(('Original', 'Drift-corrected')):
            box = ttk.Frame(split)
            box.grid(row=0, column=column, sticky='nsew', padx=3)
            box.columnconfigure(0, weight=1)
            box.rowconfigure(1, weight=1)
            canvas = tk.Canvas(box, bg=BG, highlightthickness=0, width=1, height=1)
            canvas.grid(row=1, column=0, sticky='nsew')
            caption = ttk.Label(box, text=title, foreground=HEADING, font=UI_FONT_BOLD)
            self._drift_labels[canvas] = caption
            box.rowconfigure(0, minsize=caption.winfo_reqheight()+6)
            canvas.bind('<Configure>', lambda _event: self._drift_render())
            for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
                canvas.bind(event, self._drift_scroll)
            canvas.bind('<ButtonPress-1>', self._drift_pan_start)
            canvas.bind('<B1-Motion>', self._drift_pan_drag)
            canvas.bind('<ButtonRelease-1>', lambda _event: setattr(self, '_drift_drag_start', None))
            canvases.append(canvas)
        self._drift_orig_c, self._drift_reg_c = canvases
        self._drift_reg_c.bind('<ButtonPress-1>', self._drift_corrected_press)
        self._drift_reg_c.bind('<B1-Motion>', self._drift_corrected_drag)
        self._drift_reg_c.bind('<ButtonRelease-1>', self._drift_corrected_release)
        self._drift_reg_c.bind('<Motion>', self._drift_corrected_motion)
        self._drift_caption_height = max(caption.winfo_reqheight() for caption in self._drift_labels.values()) + 6
        for canvas in canvases:
            canvas.master.rowconfigure(0, minsize=self._drift_caption_height)

    def _build_scale_preview(self, pane):
        self._scale_section = view = ttk.Frame(pane)
        pane.add(view, weight=1)
        ttk.Label(view, text='Scroll to zoom · Drag to pan · Align the line with the 1 cm scale bar',
                  foreground=HINT, font=UI_FONT_SM, anchor='center').pack(fill='x', pady=(12, 8))
        self._scale_canvas = canvas = tk.Canvas(view, bg=BG, cursor='crosshair', highlightthickness=0)
        canvas.pack(fill='both', expand=True)
        canvas.bind('<Configure>', lambda _event: self._scale_redraw())
        canvas.bind('<ButtonPress-1>', self._scale_press)
        canvas.bind('<B1-Motion>', self._scale_drag)
        for button in (2, 3):
            canvas.bind(f'<ButtonPress-{button}>', self._scale_pan_press)
            canvas.bind(f'<B{button}-Motion>', self._scale_pan_drag)
        for button in (1, 2, 3):
            canvas.bind(f'<ButtonRelease-{button}>', self._scale_release)
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            canvas.bind(event, self._scale_scroll)
        self._scale_img_tk = None
        self._scale_sf = 1.0
        self._drag_handle = None
        self._scale_zoom = 1.0
        self._scale_pan = [0.0, 0.0]
        self._scale_off = (0, 0)

    def _setup_preview(self, drift):
        self._showing_drift = drift
        chosen = self._drift_section if drift else self._scale_section
        other = self._scale_section if drift else self._drift_section
        if str(chosen) not in self._setup_split.panes():
            self._setup_split.forget(other)
            self._setup_split.add(chosen, weight=1)
        if drift:
            self._drift_render()
        else:
            self._end_crop_drag()
            self._drift_playing = False
            self._drift_play_btn.configure(text='▶')
            self._scale_redraw()
        self._show_setup_footer()

    def _show_setup_footer(self):
        loading = self._loading_experiment or self._selecting_experiment
        drift = not loading and (self._showing_drift or self._drift_job is not None
                                 or self._setup_save_job is not None)
        shown, hidden = ((self._drift_footer, self._load_footer) if drift else
                         (self._load_footer, self._drift_footer))
        if not shown.winfo_manager():
            hidden.pack_forget()
            shown.pack(side='bottom', fill='x', before=self._setup_split)

    def _drift_render(self):
        if not self._showing_drift:
            return
        self._drift_viewports.clear()
        self._crop_view = None
        panels = (self._drift_orig_c, self._drift_reg_c)
        viewport = min(panels, key=lambda canvas: canvas.winfo_width())
        caption_y = self._drift_caption_height-3
        index = min(self._drift_idx, len(self._drift_frames)-1)
        frame = self._drift_frames[index] if index >= 0 else None
        self._drift_frame_number.set(str(index+1) if frame else '—')
        original, corrected = None, None
        status = ''
        message = 'Run drift correction to compare frames'
        if frame is not None:
            result = self.drift_results.get(frame.plate_id)
            status = result.frame_status[index] if result else ''
            original = self.display_cache.get(frame.path)
            if original is None:
                try:
                    original = load_display(frame.path)
                except (OSError, cv2.error):
                    status = 'Unreadable image'
            if original is not None and status in ('Reference', 'Registered'):
                corrected = apply_warp(original, scale_warp(result.get_warp(index), DISPLAY_SCALE))
                if status == 'Registered':
                    status = result.frame_model[index] or status
            elif status == 'Unmatched':
                message = 'Drift correction unavailable · low confidence'
            elif status:
                message = status
            if self._night_grayscale.get() and frame.mode == 'night' and original is not None:
                original = night_grayscale_bgr(original)
                if corrected is not None:
                    corrected = night_grayscale_bgr(corrected)

        for canvas, image, empty in zip(panels, (original, corrected), ('Image could not be read', message)):
            canvas.delete('all')
            if image is not None:
                pil, scale, pad, crop, self._drift_pan, (rows, cols) = _preview_geometry(
                    image, viewport, self._drift_zoom, self._drift_pan, self._drift_interior.get())
                self._drift_viewports[canvas] = (scale, pad, crop, pil.size)
                canvas._drift_photo = rounded_piltk(pil, canvas)
                canvas.create_image(*pad, anchor='nw', image=canvas._drift_photo)
                if canvas is self._drift_reg_c:
                    self._crop_view = (image.shape[1], image.shape[0]), (cols.start, rows.start)
                    self._draw_stack_crop()
                caption_y = self._drift_caption_height + pad[1]-3
            elif frame is not None:
                canvas.create_text(canvas.winfo_width()//2, canvas.winfo_height()//2,
                                   text=empty, fill=FG, font=UI_FONT)
            caption = self._drift_labels[canvas]
            caption.place(relx=.5, y=caption_y, anchor='s')
            caption.lift()
        if frame is None:
            self._drift_info.set('No frames for this plate.' if self._drift_plate_var.get() else '')
        else:
            info = (f'Frame {index+1}/{len(self._drift_frames)}  {frame.datetime:%Y-%m-%d %H:%M} '
                    f'[{frame.mode}]  ·  {frame.elapsed_h:.1f} h')
            self._drift_info.set(f'{info}  ·  {status}' if status else info)

    def _drift_load_plate(self):
        self._end_crop_drag()
        super()._drift_load_plate()
        self._update_crop_controls()

    def _crop_reference(self, pid):
        if self.experiment is None:
            return None
        plate = self.experiment.plates.get(pid)
        result = self.drift_results.get(pid)
        if (plate is None or result is None or result.reference_idx is None
                or not 0 <= result.reference_idx < len(plate.frames)):
            return None
        return plate.frames[result.reference_idx]

    # One crop for the whole experiment, in normalized coordinates of each
    # plate's drift-corrected frames: {'roi': (x0, y0, x1, y1), 'enabled': bool}.
    _CROP_MIN = 0.02
    _CROP_HANDLE = 8

    def _crop_roi(self):
        """The experiment crop when cropping is on, otherwise None (save full images)."""
        crop = self._stack_crop_state
        return crop['roi'] if crop and crop['enabled'] else None

    def _update_crop_controls(self):
        pid = self._drift_plate_var.get()
        has_reference = self._crop_reference(pid) is not None
        ready = self._setup_ready() and not self.inputs_locked() and has_reference
        self._crop_enabled.set(self._crop_roi() is not None)
        self._crop_toggle.configure(state='normal' if ready else 'disabled')
        text = 'Available after drift correction.' if not has_reference and self._setup_ready() else ''
        self._stack_crop_info.set(text)
        # Shown only when there is something to say, so it takes no room above the Save button otherwise.
        if text and not self._stack_crop_label.winfo_manager():
            self._stack_crop_label.pack(anchor='w', padx=(22, 0), before=self._save_edits_btn)
        elif not text:
            self._stack_crop_label.pack_forget()

    def _toggle_crop(self):
        if self._crop_reference(self._drift_plate_var.get()) is None or self.inputs_locked():
            self._update_crop_controls()
            return
        if self._crop_enabled.get():
            if self._stack_crop_state is None:
                # Start from the plate interior used by "Plate interior only".
                self._stack_crop_state = {'roi': (0.17, 0.085, 0.80, 0.86), 'enabled': True}
            self._stack_crop_state['enabled'] = True
            self._setup_preview(True)
        elif self._stack_crop_state is not None:
            self._stack_crop_state['enabled'] = False
        self._end_crop_drag()
        self._autosave_session()

    def _end_crop_drag(self):
        self._crop_drag = None
        self._crop_live = None
        self._drift_reg_c.configure(cursor='')
        self._draw_stack_crop()
        self._update_crop_controls()

    def _crop_editable(self):
        return (not self.inputs_locked() and self._crop_roi() is not None
                and self._crop_reference(self._drift_plate_var.get()) is not None)

    def _crop_image_point(self, event, *, clamp=False):
        canvas = self._drift_reg_c
        if self._crop_view is None or canvas not in self._drift_viewports:
            return None
        (width, height), origin = self._crop_view
        scale, pad, offset, size = self._drift_viewports[canvas]
        if not clamp and not (pad[0] <= event.x < pad[0]+size[0] and pad[1] <= event.y < pad[1]+size[1]):
            return None
        coords = np.clip((event.x, event.y), pad, np.add(pad, size))
        point = (coords - pad + offset) / scale + origin
        return tuple(float(value) for value in np.clip(point / (width, height), 0, 1))

    def _crop_canvas_bounds(self, bounds):
        """Canvas coordinates (left, top, right, bottom) of normalized crop bounds."""
        dimensions, origin = self._crop_view
        scale, pad, offset, _ = self._drift_viewports[self._drift_reg_c]
        (left, top), (right, bottom) = ((np.array(bounds).reshape(2, 2) * dimensions - origin) * scale
                                        + np.subtract(pad, offset))
        return left, top, right, bottom

    def _shown_crop(self):
        if self._crop_live is not None:
            return self._crop_live
        return self._crop_roi() if self._crop_reference(self._drift_plate_var.get()) else None

    def _draw_stack_crop(self):
        canvas = self._drift_reg_c
        canvas.delete('stack_crop_roi')
        bounds = self._shown_crop()
        if bounds is None or self._crop_view is None or canvas not in self._drift_viewports:
            return
        _, pad, _, size = self._drift_viewports[canvas]
        left, top, right, bottom = self._crop_canvas_bounds(bounds)
        (cl, ct), (cr, cb) = np.clip(((left, top), (right, bottom)), pad, np.add(pad, size))
        if cr <= cl or cb <= ct:
            return
        canvas.create_rectangle(cl, ct, cr, cb, outline=ACCENT, width=2, tags='stack_crop_roi')
        if not self._crop_editable():
            return
        r = 4
        for x in (left, (left + right) / 2, right):
            for y in (top, (top + bottom) / 2, bottom):
                if (x, y) != ((left + right) / 2, (top + bottom) / 2) and cl <= x <= cr and ct <= y <= cb:
                    canvas.create_rectangle(x - r, y - r, x + r, y + r, fill=ACCENT, outline='',
                                            tags='stack_crop_roi')

    def _crop_hit(self, event):
        """Which part of the crop frame is under the pointer: edge letters (n, s, w, e), 'move', or None."""
        bounds = self._shown_crop()
        if bounds is None or not self._crop_editable() or self._crop_view is None \
                or self._drift_reg_c not in self._drift_viewports:
            return None
        left, top, right, bottom = self._crop_canvas_bounds(bounds)
        near = self._CROP_HANDLE
        inside_x, inside_y = left - near <= event.x <= right + near, top - near <= event.y <= bottom + near
        if not (inside_x and inside_y):
            return None
        part = ('n' if abs(event.y - top) <= near else 's' if abs(event.y - bottom) <= near else '')
        part += ('w' if abs(event.x - left) <= near else 'e' if abs(event.x - right) <= near else '')
        if part:
            return part
        return 'move' if left < event.x < right and top < event.y < bottom else None

    _CROP_CURSORS = {'move': 'fleur', 'n': 'sb_v_double_arrow', 's': 'sb_v_double_arrow',
                     'w': 'sb_h_double_arrow', 'e': 'sb_h_double_arrow'}

    def _drift_corrected_motion(self, event):
        if self._crop_drag is None:
            part = self._crop_hit(event)
            self._drift_reg_c.configure(cursor=self._CROP_CURSORS.get(part, 'sizing' if part else ''))

    def _drift_corrected_press(self, event):
        part = self._crop_hit(event)
        point = self._crop_image_point(event, clamp=True)
        if part is None or point is None:
            self._drift_pan_start(event)
            return
        self._crop_drag = part, point, self._shown_crop()

    def _drift_corrected_drag(self, event):
        if self._crop_drag is None:
            self._drift_pan_drag(event)
            return
        point = self._crop_image_point(event, clamp=True)
        if point is None or self.inputs_locked():
            return
        part, start, (x0, y0, x1, y1) = self._crop_drag
        dx, dy = point[0] - start[0], point[1] - start[1]
        low = self._CROP_MIN
        if part == 'move':
            dx, dy = np.clip(dx, -x0, 1 - x1), np.clip(dy, -y0, 1 - y1)
            x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
        else:
            if 'w' in part:
                x0 = float(np.clip(x0 + dx, 0, x1 - low))
            if 'e' in part:
                x1 = float(np.clip(x1 + dx, x0 + low, 1))
            if 'n' in part:
                y0 = float(np.clip(y0 + dy, 0, y1 - low))
            if 's' in part:
                y1 = float(np.clip(y1 + dy, y0 + low, 1))
        self._crop_live = tuple(float(value) for value in (x0, y0, x1, y1))
        self._draw_stack_crop()

    def _drift_corrected_release(self, _event):
        self._drift_drag_start = None
        if self._crop_drag is None:
            return
        if self._crop_live is not None and not self.inputs_locked():
            self._stack_crop_state = {'roi': self._crop_live, 'enabled': True}
            self._autosave_session()
        self._end_crop_drag()

    def _run_drift(self):
        if self._setup_ready() and not self.inputs_locked():
            self._end_crop_drag()
            self._setup_preview(True)
            super()._run_drift()

    def _save_setup_edits(self):
        if not self._setup_ready() or self.inputs_locked():
            return
        exp = self.experiment
        save_stacks = self._export_corrected_stacks.get()
        stack_format = self._stack_format.get()
        tiff = stack_format == 'TIFF'
        grayscale = self._night_grayscale.get()
        scale = self.px_per_cm
        plates = []
        crop_rois = {}
        if save_stacks:
            if tiff and (not np.isfinite(scale) or scale <= 0):
                messagebox.showwarning('Calibration required', 'Set the scale before saving calibrated TIFFs.',
                                       parent=self)
                return
            for pid, plate in sorted(exp.plates.items()):
                result = self.drift_results.get(pid)
                if result is not None and result.reference_idx is not None:
                    plates.append((pid, plate.frames, result))
            if not plates:
                messagebox.showwarning('Drift correction required', 'Run drift correction before saving image stacks.',
                                       parent=self)
                return
            if self._crop_roi() is not None:
                crop_rois = {pid: self._crop_roi() for pid, _, _ in plates}
        snapshot = self._collect_session_data()
        folder = self._analysis_dir() / STACKS_FOLDER
        saved = [pid for pid, _, _ in plates] if save_stacks else sorted(snapshot.get('drift_results', {}))
        fingerprints = {pid: self._fingerprint(snapshot.get('drift_results', {}).get(pid),
                                               snapshot.get('drift_references', {}).get(pid)) for pid in saved}
        settings = {'stacks_saved': save_stacks, 'stack_format': stack_format if save_stacks else None,
                    'night_greyscale': grayscale, 'crop': crop_rois,
                    'px_per_cm': scale if save_stacks and tiff else None,
                    'processed_plates': sorted(fingerprints), 'plate_fingerprints': fingerprints}
        replacement = self._superseded_save(folder, settings)
        try:
            coverage = growth_plate_coverage(fingerprints, len(exp.plates)) if fingerprints else ''
        except ValueError:      # plate folders not named plate1, plate2, …
            coverage = ''
        missing = {pid for pid, plate in exp.plates.items() if plate.frames} - {pid for pid, _, _ in plates}
        job = self._setup_save_job = object()
        self._end_crop_drag()
        self._setup_preview(True)
        self._drift_set_running(False)
        self._drift_notice.set('')
        self._setup_save.start('Saving results…')

        def update(_pid, completed, total):
            if self._setup_save_job is job:
                self._setup_save.update(completed, total)

        def finish(session_saved, errors, name=''):
            if self._setup_save_job is not job:
                return
            self._setup_save_job = None
            self._drift_set_running(False)
            if errors:
                self._setup_save.finish(f'Saving incomplete · {stack_format} export failed' if session_saved else
                                        'Saving failed')
                messagebox.showwarning('Save the edits', '\n'.join(errors), parent=self)
            else:
                self._setup_save.finish(f'Results saved in {folder.name}/{name}')
            if save_stacks and missing:
                self._drift_notice.set(f'No registered stack for {", ".join(sorted(missing))}.')
            if session_saved:
                self._autosave_session()

        def worker():
            errors = []
            try:
                with self._assay_output(folder, replacement, coverage) as (stage, out):
                    (stage / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
                    self._write_session(stage / 'drift-correction-session.json', snapshot)
                    if plates:
                        try:
                            _, errors = export_drift_stacks(
                                stage, plates, lambda *args: self.after(0, update, *args),
                                px_per_cm=scale if tiff else None, grayscale_night=grayscale,
                                crop_rois=crop_rois, stack_format=stack_format)
                        except Exception as error:
                            errors = [str(error)]
            except Exception as error:
                self.after(0, finish, False, [str(error)])
                return
            self.after(0, finish, True, errors, out.name)

        threading.Thread(target=worker, daemon=True).start()

    def _build_germination(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text='  Seed germination  ')
        self._track_progress_text = tk.StringVar()
        footer, self._track_progress = self._progress_footer(tab, self._track_progress_text)
        self._seed_finfo, self._seed_action_status = tk.StringVar(), tk.StringVar()
        ttk.Label(footer, textvariable=self._seed_finfo, font=UI_FONT_SM).pack(side='left')
        ttk.Label(footer, textvariable=self._seed_action_status, font=UI_FONT_SM).pack(side='left', padx=8)
        self._germ_save = SaveIndicator(footer)

        pane = ttk.PanedWindow(tab, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=4)
        self._germ_tab = tab
        self._busy_banner(tab, pane)
        sidebar = StepSidebar(pane)
        self._seed_plate_var = tk.StringVar()
        self._seed_plate_combo = self._plate_picker(
            sidebar.step('Select plate'), self._seed_plate_var, self._seed_plate_chosen)

        groups = sidebar.step('Select groups')
        self.germ_groups = GroupEditor(
            self, groups, lambda: self.plate_rois.get(self._seed_plate_var.get(), []),
            self._save_germ_groups, lambda: True, lambda: self._seed_viewer, redraw=self._show_germ_editing)
        subset = sidebar.step('Trim the time-lapse')
        (ranges, self._track_subset, self._track_first, self._track_last, fields,
         self._track_subset_btn) = self._build_frame_range(subset, self._track_range_edited)
        self._track_first_field, self._track_last_field = fields
        ranges.pack(fill='x')

        detection = sidebar.step('Detect and review seeds')
        self._seed_detect_btn = RoundedButton(detection, text='Detect seeds', primary=True, bg=PANEL,
                                               command=self._detect_all_seeds)
        self._seed_detect_btn.pack(fill='x')
        ttk.Label(detection, text='Review the detected seeds in the plate preview.',
                  style='Sidebar.TLabel', wraplength=265).pack(anchor='w', pady=(8, 0))

        self._germ_segmentation = SegmentationSettings(
            sidebar.step('Segmentation settings'), SEED_SETTINGS, SEED_SEGMENTATION_DEFAULTS,
            self._germ_segmentation_changed, self._preview_germ_segmentation,
            on_load=self._load_germ_settings)
        step = sidebar.step('Germination tracking')
        settings = ttk.Frame(step, style='Panel.TFrame')
        settings.pack(fill='x')
        settings.columnconfigure(0, weight=1)
        self._persist_var = tk.IntVar(value=DEFAULT_PERSIST_N)
        self._perim_var = tk.DoubleVar(value=DEFAULT_PERIM_THRESH)
        ttk.Label(settings, text='Consecutive frames to confirm', style='Sidebar.TLabel').grid(
            row=0, column=0, sticky='w', pady=2)
        persistence = ttk.Spinbox(settings, from_=2, to=15, width=6, font=UI_FONT,
                                   textvariable=self._persist_var)
        persistence.grid(row=0, column=1, sticky='e', pady=2)
        ttk.Label(settings, text='Minimum perimeter (× baseline)', style='Sidebar.TLabel').grid(
            row=1, column=0, sticky='w', pady=2)
        perimeter = ttk.Spinbox(settings, from_=1.05, to=2.0, increment=0.05, width=6, font=UI_FONT,
                                 textvariable=self._perim_var, format='%.2f')
        perimeter.grid(row=1, column=1, sticky='e', pady=2)
        self._germ_parameter_fields = (persistence, perimeter)
        self._track_btn = RoundedButton(settings, text='Track germination', primary=True, bg=PANEL,
                                        command=self._track_all)
        self._track_btn.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(9, 0))
        self._germ_press = None
        self._germ_dragged = False
        self._germ_debug = tk.BooleanVar(value=False)
        ttk.Checkbutton(step, text='Save masks for debugging', variable=self._germ_debug,
                        style='Panel.TCheckbutton', command=self._export_current_germ_masks).pack(
            anchor='w', pady=(5, 0))
        self._build_germination_preview(pane)

    def _build_germination_preview(self, pane):
        viewer = ttk.Frame(pane, padding=(8, 4))
        pane.add(viewer, weight=1)
        self._seed_preview_hint = tk.StringVar()
        ttk.Label(viewer, textvariable=self._seed_preview_hint, foreground=HINT,
                  font=UI_FONT_SM, anchor='center').pack(fill='x', pady=(0, 4))
        bar = ttk.Frame(viewer)
        bar.pack(anchor='center', pady=(0, 4))
        self._seed_image_controls = controls = ttk.Frame(bar)
        controls.pack(side='left')
        self._seed_frame_number = tk.StringVar(value='—')
        self._seed_play_btn, self._seed_slider, self._seed_speed = self._build_playback(
            controls, self._seed_toggle_play, self._on_seed_slide, frame_number=self._seed_frame_number)
        self._seed_interior = tk.BooleanVar(value=False)
        self._seed_interior_btn = ttk.Checkbutton(controls, text='Show plate interior only',
                                                variable=self._seed_interior, command=self._seed_toggle_interior)
        self._seed_interior_btn.pack(side='left', padx=8)
        self._seed_show_label = ttk.Label(bar, text='Show')
        self._seed_show_label.pack(side='left', padx=(8, 4))
        self._germ_view = tk.StringVar(value='Plate preview')
        ttk.Combobox(bar, values=('Plate preview', 'Plate chart', 'All groups', LIVE_CHART_VIEW, SEED_TABLE_VIEW),
                     textvariable=self._germ_view, state='readonly', width=14, font=UI_FONT).pack(side='left')

        self._germ_mask_bar = ttk.Frame(viewer)
        self._germ_mask_bar.pack(anchor='center', pady=(0, 4))
        self._seed_show_masks = tk.BooleanVar(value=True)
        ttk.Checkbutton(self._germ_mask_bar, text='Show masks', variable=self._seed_show_masks,
                        command=self._seed_render).pack(side='left', padx=4)
        self._germ_night_greyscale = tk.BooleanVar(value=False)
        ttk.Checkbutton(self._germ_mask_bar, text='Night in greyscale', variable=self._germ_night_greyscale,
                        command=self._seed_render).pack(side='left', padx=4)
        self._germ_full_resolution = tk.BooleanVar(value=False)
        ttk.Checkbutton(self._germ_mask_bar, text='Full resolution', variable=self._germ_full_resolution,
                        command=self._seed_render).pack(side='left', padx=4)

        body = ttk.Frame(viewer)
        body.pack(fill='both', expand=True)
        self._germ_preview_body = body
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self._germ_table = ttk.Frame(body)
        self._germ_table.grid(row=0, column=0, sticky='nsew')
        columns = ('Include', 'Group', 'Condition', 'Seed', 'Germinated', 'Frame', 'Elapsed h')
        self._germ_tree = ttk.Treeview(self._germ_table, columns=columns, show='headings')
        for column, width in zip(columns, (70, 220, 160, 70, 110, 80, 100)):
            self._germ_tree.heading(column, text=column)
            self._germ_tree.column(column, width=width, anchor='w' if column in ('Group', 'Condition') else 'center')
        self._germ_tree.tag_configure('excluded', foreground='#909090')
        self._germ_tree.bind('<Button-1>', self._germ_tree_click)
        self._germ_tree.bind('<space>', self._germ_tree_toggle)
        scrollbar = ttk.Scrollbar(self._germ_table, orient='vertical', command=self._germ_tree.yview)
        self._germ_tree.configure(yscrollcommand=scrollbar.set)
        self._germ_tree.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        self._germ_tree.bind('<Double-1>', self._germ_tree_sel)
        self._germ_tree.bind('<Return>', self._germ_tree_sel)
        self._germ_chart = tk.Canvas(body, bg=BG, highlightthickness=0)
        self._germ_chart.grid(row=0, column=0, sticky='nsew')
        self._germ_chart.bind('<Configure>', lambda _event: self._draw_germ_chart())
        self._live = LivePanel(body, self)
        self._live.grid(row=0, column=0, sticky='nsew')
        self._seed_viewer = tk.Canvas(body, bg=BG, highlightthickness=0)
        self._seed_viewer.grid(row=0, column=0, sticky='nsew')
        self._seed_viewer.bind('<Configure>', lambda _event: self._seed_render())
        self._seed_viewer.bind('<ButtonPress-1>', self._seed_click)
        self._seed_viewer.bind('<B1-Motion>', self._germ_group_drag)
        self._seed_viewer.bind('<ButtonRelease-1>', self._germ_group_release)
        self._seed_viewer.bind('<Button-3>', self._seed_rclick)
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self._seed_viewer.bind(event, self._seed_scroll)
        self._seed_zoom, self._seed_pan = 1.0, (0.0, 0.0)
        self._germ_view.trace_add('write', lambda *_: self._germ_view_changed())

    @staticmethod
    def _only_labels_differ(old, new):
        """True when the groups differ in their names or conditions alone, which changes no measurement."""
        def without(rois):
            return [{key: value for key, value in roi.items() if key not in ('name', 'condition')} for roi in rois]
        return without(old) == without(new)

    def _relabel_plate(self, pid, rois):
        """Give the germination groups of a plate, and their seeds, the names and conditions in rois."""
        labels = {roi['id']: (roi['name'], roi.get('condition', '')) for roi in rois}
        self.plate_rois[pid] = [dict(roi, name=labels[roi['id']][0], condition=labels[roi['id']][1])
                                if roi['id'] in labels else roi for roi in self.plate_rois.get(pid, [])]
        results = self.plate_germ.get(pid, {})
        for seed in self.plate_seeds.get(pid, []):
            if seed.get('roi_id') in labels:
                name = labels[seed['roi_id']][0]
                seed['genotype'], seed['label'] = name, f'{name} ({pid})'
                if seed['id'] in results:
                    results[seed['id']].genotype = seed['label']

    def _all_groups(self):
        return [roi for rois in [*self.plate_rois.values(), *(rois for system in self.systems.values()
                                                              for rois in system.groups.values())]
                for roi in rois]

    def _known_conditions(self):
        """Every condition given to a group on any plate in this session, once each, for picking again."""
        return unique_labels(roi.get('condition', '') for roi in self._all_groups())

    def _known_group_names(self):
        """Every group name on any plate in this session, once each, for picking again."""
        return unique_labels(roi['name'] for roi in self._all_groups())

    def _respell_everywhere(self, field, text):
        """Spell a group name or condition as text on every plate and in every assay (see respell)."""
        if not text:
            return 0
        changed = 0
        for pid, rois in list(self.plate_rois.items()):
            copy = self._copy_rois(rois)
            if respell(copy, field, text):
                self._relabel_plate(pid, copy)      # keeps the germination seeds' group names in step
                changed += 1
        for system in self.systems.values():
            changed += sum(respell(rois, field, text) for rois in system.groups.values())
        if changed:
            self._conditions_changed()
        return changed

    def _unsaved_assays(self):
        return {system.name: system.export for system in self.systems.values()
                if getattr(system, 'unsaved', False) and system.results}

    def _conditions_changed(self):
        """Conditions only label the groups: charts are drawn again, results stay."""
        self._clear_germ_charts()
        for system in self.systems.values():
            system._data_changed()
            if system.view.get() == 'Measurements':
                system._refresh_measurements()
            elif system.view.get() != 'Plate preview':
                system.render()
        if self._germ_view.get() == SEED_TABLE_VIEW:
            self._refresh_germ_table()
        self._autosave_session()

    def _save_germ_groups(self, rois):
        pid = self._seed_plate_var.get()
        if not pid:
            return
        if self._only_labels_differ(self._copy_rois(self.plate_rois.get(pid, [])), self._copy_rois(rois)):
            self._relabel_plate(pid, rois)
            self._conditions_changed()
            self._seed_render()
            return
        self.plate_rois[pid] = self._copy_rois(rois)
        seeds = []
        for seed in self.plate_seeds.get(pid, []):
            roi = self._roi_for(rois, (float(seed['cx']), float(seed['cy'])), seed.get('roi_id'))
            if roi:
                seeds.append(dict(seed, roi_id=roi['id'], genotype=roi['name'], color=roi['color'],
                                  label=f'{roi["name"]} ({pid})'))
        self.plate_seeds[pid] = number_in_groups(seeds)
        self._refresh_analysis([pid])
        self._autosave_session()
        self._seed_render()

    def _seed_click(self, event):
        if self._germ_preview_editable():
            point = self._seed_image_point(event.x, event.y)
            if point is not None:
                # Defer seed deletion until release to give drags to the group editor.
                self._germ_press = (event.x, event.y)
                self._germ_dragged = False
                self.germ_groups.begin(point, self._seed_display_scale)

    def _seed_rclick(self, event):
        if self._germ_press is None and self._germ_preview_editable():
            super()._seed_rclick(event)

    def _germ_preview_editable(self):
        return (not self.inputs_locked() and self._germ_view.get() == 'Plate preview'
                and getattr(self, '_seed_frame_available', False))

    def _germ_to_canvas(self, x, y):
        scale = self._seed_display_scale
        ox, oy = self._seed_crop_offset
        return x*scale-ox, y*scale-oy

    def _move_germ_group(self, event, action):
        if self.germ_groups.drag is None or not self._seed_frame_available:
            return
        _, (left, top), _, (w, h) = self._seed_zoom_geometry
        scale = self._seed_display_scale
        ox, oy = self._seed_crop_offset
        point = ((np.clip(event.x, left, left+w)+ox)/scale, (np.clip(event.y, top, top+h)+oy)/scale)
        image_size = self._seed_image_bounds[2:]
        if action == 'finish':
            self.germ_groups.finish(point, scale, image_size, self._germ_to_canvas)
        else:
            self.germ_groups.move(point, image_size, self._germ_to_canvas)

    def _germ_group_drag(self, event):
        if self._germ_press is not None and self._germ_preview_editable():
            self._germ_dragged |= self._germ_drag_distance(event) >= 3
            if self._germ_dragged:
                self._move_germ_group(event, 'draw')

    def _germ_group_release(self, event):
        if self._germ_press is None:
            return
        dragged = self._germ_dragged or self._germ_drag_distance(event) >= 3
        self._germ_press = None
        if self._germ_preview_editable() and dragged:
            self._move_germ_group(event, 'finish')
        else:
            self.germ_groups.drag = None
            self._seed_viewer.delete('group_drag')
            if self._germ_preview_editable():
                super()._seed_click(event)

    def _germ_drag_distance(self, event):
        x, y = self._germ_press
        return max(abs(event.x-x), abs(event.y-y))

    def _show_germ_editing(self):
        self._seed_viewer.delete('group_handle')
        self._seed_viewer.delete('group_highlight')
        if self._germ_view.get() != 'Plate preview':
            return
        if self._germ_preview_editable():
            _, pad, _, size = self._seed_zoom_geometry
            self.germ_groups.highlight(self._germ_to_canvas, pad, size)
            self.germ_groups.handles(self._germ_to_canvas, pad, size)
            self._seed_preview_hint.set('Drag to draw or resize a group · Click a seed to remove · Right-click to add · Scroll to zoom')
        elif self.inputs_locked():
            self._seed_preview_hint.set('Group and seed editing is paused during processing')
        else:
            self._seed_preview_hint.set('')

    def _seed_render(self):
        if self._loading_experiment:
            self._seed_frame_available = False
            return
        self._germ_full_note = ''
        super()._seed_render()
        if hasattr(self, 'germ_groups'):
            self._show_germ_editing()
        if self._germ_full_note:
            hint = self._seed_preview_hint.get()
            self._seed_preview_hint.set(f'{hint} · {self._germ_full_note}' if hint else self._germ_full_note)

    def _set_icon(self):
        """Green SPIRO line art on a transparent background, with heavier lines at small sizes."""
        icon = Path(__file__).with_name('spiro_icon_green.ico')
        if sys.platform == 'win32' and icon.exists():
            # Windows draws the title bar and taskbar icons from a native .ico most reliably.
            try:
                self.iconbitmap(str(icon))
                self.iconbitmap(default=str(icon))
                self._native_icon(icon)
                # Again once the window frame exists, as for the dark title bar.
                self.after(200, self._native_icon, icon)
                return
            except tk.TclError:
                pass
        try:
            master = Image.open(Path(__file__).with_name('spiro_icon_green.png')).convert('RGBA')
        except OSError:
            return
        icons = []
        for size in (128, 96, 64, 48, 40, 32, 24, 20, 16):
            image = master
            if size <= 32:
                alpha = image.getchannel('A').filter(ImageFilter.MaxFilter(9 if size <= 20 else 5))
                image = image.copy()
                image.putalpha(alpha)
            icons.append(piltk(image.resize((size, size), Image.LANCZOS)))
        self._icons = icons
        self.iconphoto(True, *icons)

    def _native_icon(self, icon):
        """Hand the .ico straight to Windows for the title bar (small) and taskbar (big) icons.

        Tk's own icon calls can be overridden by the window icon the base app sets first.
        """
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.LoadImageW.restype = ctypes.c_void_p
            user32.SendMessageW.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)
            self.update_idletasks()
            hwnd = user32.GetParent(self.winfo_id())
            handles = self.__dict__.setdefault('_icon_handles', [])
            # WM_SETICON = 0x80; ICON_SMALL = 0 uses SM_CXSMICON (49), ICON_BIG = 1 uses SM_CXICON (11).
            for kind, metric in ((0, 49), (1, 11)):
                size = user32.GetSystemMetrics(metric)
                # IMAGE_ICON = 1, LR_LOADFROMFILE = 0x10: Windows picks the closest size in the file.
                handle = user32.LoadImageW(None, str(icon), 1, size, size, 0x10)
                if handle:
                    handles.append(handle)
                    user32.SendMessageW(hwnd, 0x80, kind, handle)
        except (AttributeError, OSError):
            pass

    def _build_playback(self, row, toggle, slide, *, frame_number=None, frame_width=210, speed_width=65):
        """Play button, then the frame and speed controls in two separate rounded groups.

        Every frame slider gets a box for typing a frame number or stepping one frame at a time.
        """
        play = RoundedButton(row, text='▶', width=3, command=toggle)
        play.pack(side='left')
        frames = ttk.Frame(row, style='Pill.TFrame')
        frames.pack(side='left', padx=(8, 0))
        ttk.Label(frames, text='Frame', style='Pill.TLabel').pack(side='left')
        slider = SleekSlider(frames, from_=0, to=1, length=frame_width, command=slide, bg=PILL)
        slider.pack(side='left', padx=6)
        self._frame_box(frames, play, toggle, slide, slider, frame_number).pack(side='left')
        speed_group = ttk.Frame(row, style='Pill.TFrame')
        speed_group.pack(side='left', padx=(10, 4))
        ttk.Label(speed_group, text='Speed', style='Pill.TLabel').pack(side='left')
        speed = tk.IntVar(value=5)
        SleekSlider(speed_group, from_=1, to=10, variable=speed, length=speed_width, bg=PILL).pack(
            side='left', padx=(6, 0))
        return play, slider, speed

    @staticmethod
    def _frame_box(row, play, toggle, slide, slider, number=None):
        """A frame-number box kept in step with the slider: type a frame or step with the arrows."""
        number = number or tk.StringVar(value='—')
        box = ttk.Spinbox(row, from_=1, to=1, increment=1, width=5, textvariable=number, font=UI_FONT)

        def jump(_event=None):
            current = int(round(slider.get()))
            try:
                index = int(float(number.get())) - 1
            except ValueError:
                index = current
            index = max(int(slider.from_), min(int(slider.to), index))
            number.set(str(index + 1))
            if index != current:
                if play.text == '⏸':
                    toggle()
                slider.set(index)
                slide(str(index))

        box.configure(command=jump)
        for event in ('<Return>', '<KP_Enter>', '<FocusOut>'):
            box.bind(event, jump)
        box.bind('<FocusIn>', lambda _event: toggle() if play.text == '⏸' else None)

        # Follow the slider: its range when frames load, and its position during playback.
        configure, place, moved = slider.configure, slider.set, slider.command

        def show(value):
            # Leave the number alone while it is being typed.
            if str(box.tk.call('focus')) != str(box):
                number.set(str(int(round(float(value))) + 1))

        def follow_range(cnf=None, **options):
            configure(cnf, **options)
            box.configure(from_=int(slider.from_) + 1, to=max(int(slider.from_) + 1, int(slider.to) + 1))

        def follow_position(value):
            place(value)
            show(value)

        def follow_drag(value):
            show(value)
            moved(value)

        slider.configure = slider.config = follow_range
        slider.set = follow_position
        slider.command = follow_drag
        return box

    @staticmethod
    def _raster_chart(figure):
        chart = _HoverChart(SpiroBase._raster_chart(figure))
        chart.hover = _chart_hover(figure, chart[0].size)
        return chart

    @staticmethod
    def _draw_chart_canvas(canvas, chart, empty_text):
        SpiroBase._draw_chart_canvas(canvas, chart, empty_text)
        canvas._chart_hover = None
        hover = getattr(chart, 'hover', None)
        if hover is None:
            return
        # The chart image is the only item the base method draws.
        image = canvas.find_all()[-1]
        left, top = canvas.coords(image)
        photo = canvas._chart_photo
        canvas._chart_hover = image, left, top, photo.width(), photo.height(), hover
        if not getattr(canvas, '_chart_hover_bound', False):
            canvas.bind('<Motion>', lambda event: _show_chart_hover(canvas, event), add='+')
            canvas.bind('<Leave>', lambda _event: canvas.delete('chart_hover'), add='+')
            canvas._chart_hover_bound = True

    def _germ_view_changed(self):
        if self._germ_view.get() == 'Plate preview':
            self._germ_mask_bar.pack(before=self._germ_preview_body, anchor='center', pady=(0, 4))
        else:
            self._germ_mask_bar.pack_forget()
        if self._germ_view.get() == LIVE_CHART_VIEW:
            # The frame player drives the live chart, so its controls stay.
            self._seed_interior_btn.configure(state='disabled')
            if not self._seed_image_controls.winfo_manager():
                self._seed_image_controls.pack(before=self._seed_show_label, side='left')
            tk.Misc.tkraise(self._live)
            self._seed_preview_hint.set('Play or move the frame slider · Click the chart to open that frame')
            # Seeds, groups or germination may have changed in another view.
            self._live.invalidate()
            self._seed_render()
            return
        self._live.leave()
        super()._germ_view_changed()
        if self._germ_view.get() not in ('Plate preview', SEED_TABLE_VIEW):
            self._seed_preview_hint.set('Point at a step in the curve to see which seeds germinated there')

    def _draw_germ_chart(self):
        if self._germ_view.get() == LIVE_CHART_VIEW:
            # Called when the germination results or the plate change.
            self._live.invalidate()
            self._live.render()
            return
        super()._draw_germ_chart()

    def _germ_chart_cursor(self):
        # Every frame change in a chart view comes here, so it moves the live chart too.
        if self._germ_view.get() == LIVE_CHART_VIEW:
            self._live.render()
            return
        super()._germ_chart_cursor()

    def _seed_preview_image(self, frame, drift):
        image = super()._seed_preview_image(frame, drift)
        if image is not None and frame.mode == 'night' and self._germ_night_greyscale.get():
            return night_grayscale_bgr(image)
        return image

    def _seed_switch_plate(self):
        self._germ_press = None
        self.germ_groups.drag = None
        self.germ_groups.refresh()
        super()._seed_switch_plate()

    def _seed_plate_chosen(self):
        """The user picked a plate: show its plate preview. A plate without groups is offered the groups of the
        first plate that has some."""
        if self._germ_view.get() != 'Plate preview':
            self._germ_view.set('Plate preview')
        self._seed_switch_plate()
        pid = self._seed_plate_var.get()
        if not pid or self.plate_rois.get(pid) or self.plate_seeds.get(pid) or self.inputs_locked():
            return
        source = next((other for other, rois in self.plate_rois.items() if rois and other != pid), None)
        rois = source and self._ask_copied_groups(pid, source, self.plate_rois[source])
        if rois and self._seed_plate_var.get() == pid:
            self._save_germ_groups(rois)
            self.germ_groups.refresh()

    def _ask_copied_groups(self, pid, source, rois):
        """Offer another plate's groups at the same positions, to rename here; the groups to use, or None."""
        rois = self._copy_rois(rois)
        dialog = tk.Toplevel(self)
        dialog.withdraw()
        dialog.title('Groups for this plate')
        dialog.configure(bg=PANEL)
        dialog.transient(self)
        dialog.resizable(False, False)
        body = ttk.Frame(dialog, style='Panel.TFrame', padding=(22, 18))
        body.pack(fill='both', expand=True)
        ttk.Label(body, text=f'{pid} has no groups yet. Use the groups of {source}, at the same positions? '
                             'Rename them here, then drag them in the preview to fit this plate.',
                  style='Panel.TLabel', wraplength=420, justify='left').pack(anchor='w')
        rows = ttk.Frame(body, style='Panel.TFrame')
        rows.pack(fill='x', pady=(14, 0))
        rows.columnconfigure(1, weight=1)
        names = []
        for row, roi in enumerate(rois):
            tk.Frame(rows, bg=roi['color'], width=12, height=12).grid(row=row, column=0, padx=(0, 8))
            names.append(tk.StringVar(value=roi['name']))
            ttk.Entry(rows, textvariable=names[-1], width=34, font=UI_FONT).grid(row=row, column=1, sticky='ew',
                                                                               pady=2)
        chosen = []

        def use(_event=None):
            for roi, name in zip(rois, names):
                roi['name'] = name.get().strip() or roi['name']
            chosen.append(rois)
            dialog.destroy()

        buttons = ttk.Frame(body, style='Panel.TFrame')
        buttons.pack(fill='x', pady=(18, 0))
        RoundedButton(buttons, text='Use these groups', primary=True, bg=PANEL, command=use).pack(side='right')
        RoundedButton(buttons, text='Draw new groups', bg=PANEL, command=dialog.destroy).pack(side='right',
                                                                                              padx=(0, 8))
        self._show_dialog(dialog, use)
        dialog.wait_window()
        return chosen[0] if chosen else None

    def _show_dialog(self, dialog, confirm):
        """Show a withdrawn dialog centred over the window and modal: Return confirms, Escape closes it."""
        dialog.bind('<Return>', confirm)
        dialog.bind('<Escape>', lambda _event: dialog.destroy())
        dialog.update_idletasks()
        x = self.winfo_rootx() + (self.winfo_width() - dialog.winfo_reqwidth()) // 2
        y = self.winfo_rooty() + (self.winfo_height() - dialog.winfo_reqheight()) // 3
        dialog.geometry(f'+{max(x, 0)}+{max(y, 0)}')
        dialog.deiconify()
        dialog.grab_set()
        dialog.focus_set()

    def _track_all(self):
        # Read on the main thread; the base worker passes these to the seed masks.
        self._job_seed_segmentation = dict(self._germ_segmentation.current)
        super()._track_all()

    def _seed_segmentation_used(self, pid):
        # Results from before a setting existed were tracked with its legacy value.
        return {**SEED_SEGMENTATION_LEGACY, **self._track_settings.get(pid, {}).get('segmentation', {})}

    def _tracking_is_current(self, pid):
        return (super()._tracking_is_current(pid)
                and self._seed_segmentation_used(pid) == self._germ_segmentation.current)

    def _show_germ_segmentation_note(self):
        outdated = any(self._seed_segmentation_used(pid) != self._germ_segmentation.current
                       for pid in self.plate_germ)
        self._germ_segmentation.note.set('Rerun tracking to apply these settings.' if outdated else '')

    def _germ_current_frame(self):
        frames = self._seed_frames()
        return frames[min(self._seed_idx, len(frames) - 1)] if frames else None

    def _preview_germ_segmentation(self):
        """Outline the seed masks that the current settings give on the displayed frame, without tracking."""
        pid = self._seed_plate_var.get()
        frame = self._germ_current_frame()
        seeds = self.plate_seeds.get(pid, [])
        if frame is None or self.inputs_locked():
            return
        if not seeds:
            self._germ_segmentation.note.set('Detect seeds on this plate first.')
            return
        if self._germ_view.get() != 'Plate preview':
            self._germ_view.set('Plate preview')
        geometry = getattr(self, '_seed_zoom_geometry', None)
        if geometry is not None and getattr(self, '_seed_frame_available', False):
            # Only the seeds in the zoomed view, for speed.
            _, (left, top), _, (width, height) = geometry
            seeds = [s for s in seeds if left <= self._germ_to_canvas(s['cx'], s['cy'])[0] < left + width
                     and top <= self._germ_to_canvas(s['cx'], s['cy'])[1] < top + height]
        seeds = [dict(s) for s in seeds]
        drift = self._analysis_drift(pid)
        settings = dict(self._germ_segmentation.current)
        scale = self.px_per_cm
        token = object()
        self._germ_trial = dict(token=token, pid=pid, frame=frame.frame_idx, outlines=None)
        self._germ_segmentation.note.set('Applying to the current frame…')

        def done(outlines, error):
            if self._germ_trial is None or self._germ_trial['token'] is not token:
                return
            if error is not None:
                self._germ_trial = None
                self._germ_segmentation.note.set(error)
                return
            self._germ_trial['outlines'] = outlines
            found = sum(bool(outline) for outline in outlines.values())
            self._seed_show_masks.set(True)
            self._germ_segmentation.note.set(
                f'Masks on this frame now use these settings ({found} of {len(outlines)} seeds found). '
                'Run tracking to apply them to every frame.')
            self._seed_render()

        def worker():
            try:
                full = self._full_cache.get((frame.path, id(drift)))
                if full is None:
                    full = self._analysis_image(frame, drift, full=True)
                display = self._analysis_image(frame, drift)
                if full is None or display is None:
                    raise ValueError('This frame is unavailable for analysis.')
                outlines = {}
                for seed in seeds:
                    radius = max(22, int(float(seed.get('diameter_px', 22.0)) * 1.35))
                    measured = measure_seed_full(full, seed['cx'], seed['cy'], display.shape, r_disp=radius,
                                                 px_per_cm_full=scale, mode=frame.mode, **settings)
                    outlines[seed['id']] = measured.contour_disp if measured is not None else []
            except (ValueError, OSError, cv2.error) as error:
                self.after(0, done, None, str(error))
            else:
                self.after(0, done, outlines, None)

        threading.Thread(target=worker, daemon=True).start()

    def _seed_mask_contours(self, pid, idx, seeds):
        # On the frame where settings were applied, show those masks in place
        # of the tracked ones, so "Show masks" controls both.
        contours = super()._seed_mask_contours(pid, idx, seeds)
        trial = self._germ_trial
        frame = self._germ_current_frame()
        if (trial and trial['outlines'] is not None and frame is not None and trial['pid'] == pid
                and trial['frame'] == frame.frame_idx):
            contours.update(trial['outlines'])
        return contours

    def _ask_saved_settings(self, assay):
        """Ask for a saved analysis and read its settings; returns (settings, folder name) or None."""
        if self.inputs_locked():
            return None
        initial = self._analysis_dir() if self.experiment and self._analysis_dir().is_dir() else None
        path = filedialog.askopenfilename(
            title=f'Load {ASSAYS[assay].lower()} settings: pick settings.json or session.json of saved results',
            parent=self, initialdir=str(initial) if initial else None,
            filetypes=[('Settings', 'settings.json session.json'), ('JSON', '*.json')])
        if not path:
            return None
        try:
            return saved_settings(path, assay), Path(path).parent.name
        except ValueError as error:
            messagebox.showerror('Load settings', str(error), parent=self)
            return None

    def _assay_settings(self, assay):
        """The settings behind results being saved, so other analyses can reuse them."""
        pane = next((pane for pane in self.systems.values() if pane.name == assay), None)
        if pane is None:
            perimeter, persistence = self._track_parameters() or (DEFAULT_PERIM_THRESH, DEFAULT_PERSIST_N)
            return {'format': SETTINGS_FORMAT, 'assay': 'germination',
                    'segmentation': dict(self._germ_segmentation.current),
                    'germination': {'persist_n': persistence, 'perim_thresh': perimeter}}
        return {'format': SETTINGS_FORMAT, 'assay': 'shoot' if pane.is_shoot else 'root',
                'segmentation': dict(pane.segmentation.current)}

    def _load_germ_settings(self):
        settings = self._ask_saved_settings('germination')
        if settings is None:
            return
        values, source = settings
        before = (dict(self._germ_segmentation.current), self._track_parameters())
        self._germ_segmentation.set(values['segmentation'])
        tracking = values.get('germination') or {}
        if 'persist_n' in tracking:
            self._persist_var.set(tracking['persist_n'])
        if 'perim_thresh' in tracking:
            self._perim_var.set(tracking['perim_thresh'])
        if self._track_parameters() is None:
            self._persist_var.set(DEFAULT_PERSIST_N)
            self._perim_var.set(DEFAULT_PERIM_THRESH)
        if (dict(self._germ_segmentation.current), self._track_parameters()) != before:
            self._germ_segmentation_changed()
        self._seed_action_status.set(f'Settings loaded from {source}.')

    def _germ_segmentation_changed(self):
        self._germ_trial = None
        self._seed_render()
        self._show_germ_segmentation_note()
        self._refresh_track_progress()
        self._refresh_germ_table()
        self._draw_germ_chart()
        self._assay_controls_changed()
        for system in self.systems.values():
            system.refresh_progress()
        self._autosave_soon()

    def _autosave_soon(self, delay=1500):
        """Save the session once the user has stopped changing settings for a moment."""
        if self._autosave_job is not None:
            self.after_cancel(self._autosave_job)
        self._autosave_job = self.after(delay, self._autosave_pending)

    def _autosave_pending(self):
        self._autosave_job = None
        self._autosave_session()

    def _on_track_done(self, pid):
        super()._on_track_done(pid)
        self._show_germ_segmentation_note()

    def _detect_all_seeds(self):
        if not self.plate_rois.get(self._seed_plate_var.get()):
            messagebox.showinfo('Select groups', 'Draw at least one group on the selected plate first.',
                                parent=self)
            return
        super()._detect_all_seeds()

    def _assay_inputs_locked(self):
        return (self._system_job is not None or self._track_job is not None
                or self._setup_save_job is not None)

    def inputs_locked(self):
        return self._assay_inputs_locked() or self._drift_job is not None

    def _drift_set_running(self, running):
        self._update_setup_controls(running)
        self._show_setup_footer()
        self._assay_controls_changed()

    def _setup_ready(self):
        return (self.experiment is not None and not self._loading_experiment
                and any(plate.frames for plate in self.experiment.plates.values()))

    def _update_setup_controls(self, running=False):
        ready = self._setup_ready()
        locked = running or self.inputs_locked()
        self._setup_sidebar.set_enabled(self._drift_step, ready)
        self._setup_sidebar.set_enabled(self._save_edits_step, ready)
        self._drift_run_btn.configure(text='Correcting drift…' if running else 'Run drift correction',
                                      command=self._run_drift if ready and not locked else None)
        self._drift_ref_combo.configure(state='readonly' if ready and not locked else 'disabled')
        self._use_drift_btn.configure(state='normal' if ready and not locked else 'disabled')
        self._save_drift_tiff_btn.configure(state='normal' if ready and self._setup_save_job is None else 'disabled')
        self._stack_format_combo.configure(state='readonly' if ready and self._setup_save_job is None else 'disabled')
        self._night_grayscale_btn.configure(state='normal' if ready and self._setup_save_job is None else 'disabled')
        self._save_edits_btn.configure(command=self._save_setup_edits if ready and not locked else None)
        self._update_crop_controls()

    def _assay_controls_changed(self):
        locked = self.inputs_locked()
        self._seed_plate_combo.configure(state='disabled' if locked else 'readonly')
        for field in (*self._germ_parameter_fields, self._track_subset_btn):
            field.configure(state='disabled' if locked else 'normal')
        for button, command in ((self._track_btn, self._track_all), (self._seed_detect_btn, self._detect_all_seeds)):
            button.configure(command=None if locked else command)
        if locked:
            self._germ_press = None
            for field in (self._track_first_field, self._track_last_field):
                field.configure(state='disabled')
        else:
            self._show_track_range()
        self.germ_groups.update_state()
        self._germ_segmentation.set_enabled(not locked)
        self._show_germ_editing()
        for system in self.systems.values():
            system.update_state()
        self.combined.update_buttons()
        self._show_busy()

    def _set_workflow_tabs_enabled(self, enabled):
        super()._set_workflow_tabs_enabled(enabled)
        if hasattr(self, 'combined'):
            # Combining saved results needs no experiment to be open.
            self.nb.tab(self.combined.tab, state='normal')
        if hasattr(self, '_info_tab'):
            self.nb.tab(self._info_tab, state='normal')

    def _full_view_image(self, frame, drift, rerender):
        """Return (ready, image) for a full-resolution analysis frame.

        A frame that is not cached yet is loaded in the background, one at a
        time, and rerender is called when it arrives.
        """
        key = (frame.path, id(drift))
        if key in self._full_cache:
            return True, self._full_cache[key]
        if rerender not in self._full_waiting:
            self._full_waiting.append(rerender)
        if self._full_loading is None:
            self._full_loading = key
            experiment = self.experiment

            def done(image):
                self._full_loading = None
                if self.experiment is not experiment:
                    return
                self._full_cache[key] = image
                while len(self._full_cache) > 2:
                    self._full_cache.pop(next(iter(self._full_cache)))
                waiting, self._full_waiting = self._full_waiting, []
                for callback in waiting:
                    callback()

            def worker():
                try:
                    image = self._analysis_image(frame, drift, full=True)
                except (OSError, cv2.error):
                    image = None
                self.after(0, done, image)

            threading.Thread(target=worker, daemon=True).start()
        return False, None

    def _full_resolution_pic(self, pic, frame, drift, display_shape, interior, scale, crop, greyscale,
                             rerender, note):
        """Replace a preview rendering with the same view drawn from the full-resolution frame."""
        ready, full = self._full_view_image(frame, drift, rerender)
        if full is None:
            note('Loading full resolution…' if not ready else 'Full resolution unavailable for this frame')
            return pic
        view = _full_resolution_view(full, display_shape, interior, scale, crop, pic.size)
        return cv2pil(night_grayscale_bgr(view) if greyscale else view)

    def _seed_preview_detail(self, pil, frame, drift, display_shape, interior, scale, crop):
        if not self._germ_full_resolution.get():
            return pil
        greyscale = frame.mode == 'night' and self._germ_night_greyscale.get()
        return self._full_resolution_pic(pil, frame, drift, display_shape, interior, scale, crop, greyscale,
                                         self._seed_render, lambda text: setattr(self, '_germ_full_note', text))

    def _busy_banner(self, tab, pane):
        """A notice above a tab's content, shown while another tab's process locks the controls."""
        text = tk.StringVar()
        banner = ttk.Label(tab, textvariable=text, foreground=ACCENT, font=UI_FONT_SM, anchor='center')
        self._busy_banners[str(tab)] = banner, text, pane

    def _busy_task(self):
        """Return (tab, description) of the process that currently locks the inputs, or None."""
        if self._loading_experiment:
            return self._setup_tab, 'Loading the experiment'
        if self._drift_job is not None:
            return self._setup_tab, 'Drift correction'
        if self._setup_save_job is not None:
            return self._setup_tab, 'Saving the edits'
        if self._track_job is not None:
            return self._germ_tab, 'Germination tracking'
        if self._system_job is not None and self._system_job_pane is not None:
            pane = self._system_job_pane
            return pane.tab, 'Shoot tracking' if pane.is_shoot else 'Root tracking'
        return None

    def _show_busy(self):
        task = self._busy_task()
        busy = str(task[0]) if task else None
        for tab in self.nb.tabs():
            title = self._tab_titles.setdefault(tab, self.nb.tab(tab, 'text'))
            # The hourglass is a font glyph, so Windows draws it smoothly at any display scaling.
            self.nb.tab(tab, text=f'{title.rstrip()} ⏳  ' if tab == busy else title)
        for tab, (banner, text, pane) in self._busy_banners.items():
            if task and tab != busy:
                name = self._tab_titles[busy].strip()
                text.set(f'{task[1]} is running in {name}: controls will be available again when it finishes.')
                if not banner.winfo_manager():
                    banner.pack(side='top', fill='x', pady=(4, 0), before=pane)
            else:
                banner.pack_forget()

    def _invalidate_growth(self, plates=None):
        for system in self.systems.values():
            system.invalidate(plates)
            system.update_state()

    def _analysis_extras(self, pid):
        # The root and shoot groups and their own seedling anchors share the germination coordinates.
        return ([roi for system in self.systems.values() for roi in system.groups.get(pid, [])],
                [seed for system in self.systems.values() for seed in system.anchors.get(pid, [])])

    def _open_folder(self):
        if self._loading_experiment or self._selecting_experiment or self.inputs_locked():
            return
        previous_text, previous_value = self._load_var.get(), self._load_prog['value']
        self._selecting_experiment = True
        self._show_setup_footer()
        self._start_loading_bar('Select the experiment folder…')
        self.update_idletasks()
        try:
            folder = filedialog.askdirectory(title='Select SPIRO experiment folder', parent=self)
        finally:
            self._selecting_experiment = False
        restore = None
        latest = latest_session(folder) if folder else None
        if latest is not None and latest.is_file():
            when = datetime.fromtimestamp(latest.stat().st_mtime)
            restore = messagebox.askyesnocancel(
                'Restore previous work?',
                f'This experiment has work saved on {when:%Y-%m-%d at %H:%M}: scale, drift correction, crop, seeds, '
                'settings and tracking results.\n\nYes: continue where you left off.\nNo: start fresh. Earlier '
                f'sessions stay in {latest.parent.relative_to(folder)} and can be opened with Load session.',
                parent=self)
            if restore is None:
                folder = ''
        if not folder:
            self._stop_loading_bar()
            self._load_var.set(previous_text)
            self._load_prog['value'] = previous_value
            self._show_setup_footer()
            return
        if restore:
            self._stop_loading_bar()
            self._load_session_file(latest)
            return
        self._begin_experiment_load()
        threading.Thread(target=self._load_worker, args=(folder,), daemon=True).start()

    def _edit_experiment_start(self):
        """Ask for the true start of the experiment and move every image name and file time to match."""
        title = 'Edit experiment start'
        exp = self.experiment
        if exp is None:
            messagebox.showinfo(title, 'Open an experiment first.', parent=self)
            return
        if self._loading_experiment or self.inputs_locked():
            messagebox.showinfo(title, 'Wait until the experiment has loaded and running analyses have finished.',
                                parent=self)
            return
        frames = [frame for plate in exp.plates.values() for frame in plate.frames]
        if not frames:
            return
        first = min(frames, key=lambda frame: frame.datetime)

        dialog = tk.Toplevel(self)
        dialog.withdraw()
        dialog.title(title)
        dialog.configure(bg=PANEL)
        dialog.transient(self)
        dialog.resizable(False, False)
        body = ttk.Frame(dialog, style='Panel.TFrame', padding=(22, 18))
        body.pack(fill='both', expand=True)
        ttk.Label(body, text='Set the true date and time of the first image. Every image is renamed and its file '
                             'time moved by the same amount, so the time between images stays as recorded.',
                  style='Panel.TLabel', wraplength=430, justify='left').pack(anchor='w')
        ttk.Label(body, text=f'First image   {Path(first.path).name}', style='Panel.TLabel',
                  foreground=HINT).pack(anchor='w', pady=(12, 0))

        grid = ttk.Frame(body, style='Panel.TFrame')
        grid.pack(anchor='w', pady=(14, 4))
        when = first.datetime
        parts = (('Year', when.year, 1990, 2100, '%4.0f', 5), ('Month', when.month, 1, 12, '%02.0f', 3),
                 ('Day', when.day, 1, 31, '%02.0f', 3), ('Hour', when.hour, 0, 23, '%02.0f', 3),
                 ('Min', when.minute, 0, 59, '%02.0f', 3), ('Sec', when.second, 0, 59, '%02.0f', 3))
        values = []
        column = 0
        for i, (name, value, low, high, fmt, width) in enumerate(parts):
            if i:
                ttk.Label(grid, text=' ' if i == 3 else ('–' if i < 3 else ':'), style='Panel.TLabel',
                          foreground=HINT).grid(row=1, column=column, padx=(2 if i != 3 else 10, 2))
                column += 1
            var = tk.StringVar(value=fmt % value)
            ttk.Label(grid, text=name, style='Panel.TLabel', foreground=HINT, font=UI_FONT_SM).grid(
                row=0, column=column, sticky='w')
            ttk.Spinbox(grid, from_=low, to=high, increment=1, wrap=True, format=fmt, width=width,
                        textvariable=var, font=UI_FONT).grid(row=1, column=column)
            values.append(var)
            column += 1

        shift_var, example_var = tk.StringVar(), tk.StringVar()
        ttk.Label(body, textvariable=shift_var, style='Panel.TLabel', foreground=HEADING).pack(anchor='w', pady=(12, 0))
        ttk.Label(body, textvariable=example_var, style='Panel.TLabel', foreground=HINT,
                  wraplength=430, justify='left').pack(anchor='w')
        buttons = ttk.Frame(body, style='Panel.TFrame')
        buttons.pack(fill='x', pady=(18, 0))
        apply_btn = RoundedButton(buttons, text='Rename files', primary=True, bg=PANEL)
        apply_btn.pack(side='right')
        RoundedButton(buttons, text='Cancel', bg=PANEL, command=dialog.destroy).pack(side='right', padx=(0, 8))

        def chosen():
            try:
                return datetime(*(int(float(var.get())) for var in values))
            except (TypeError, ValueError, OverflowError):
                return None

        def refresh(*_args):
            new = chosen()
            if new is None:
                shift_var.set('Not a valid date and time')
                example_var.set('')
                apply_btn.configure(command=None)
                return
            offset = new - first.datetime
            shift_var.set(f'Shift  {describe_offset(offset)}')
            name = Path(first.path).name
            stamp = f'{first.datetime:%Y%m%d-%H%M%S}'
            example_var.set(f'{name}  →  {name.replace(stamp, f"{new:%Y%m%d-%H%M%S}", 1)}' if offset else '')
            apply_btn.configure(command=confirm if offset else None)

        def confirm(_event=None):
            new = chosen()
            if new is None or new == first.datetime:
                return
            try:
                plan = plan_shift(exp.folder, new)
            except Exception as error:
                messagebox.showerror(title, f'The images cannot be renamed:\n{error}', parent=dialog)
                return
            folders = len({old.parent for old, _ in plan.renames})
            if not messagebox.askyesno(
                    title,
                    f'Rename {len(plan.renames)} images in {folders} plate folders and move their file times '
                    f'by {describe_offset(plan.offset)}?\n\nThe experiment will start {new:%Y-%m-%d %H:%M:%S}. '
                    f'Saved sessions in the experiment folder are updated to the new names, and a list of every '
                    f'old and new name is saved there as SPIRO_time_shift_….csv. To undo, set the start back to '
                    f'{first.datetime:%Y-%m-%d %H:%M:%S}.\n\nClose other programs that have these images open first.',
                    icon='warning', parent=dialog):
                return
            dialog.destroy()
            self._shift_experiment(plan)

        for var in values:
            var.trace_add('write', refresh)
        refresh()
        self._show_dialog(dialog, confirm)

    def _shift_experiment(self, plan):
        """Apply a planned time shift, then reload the experiment with the saved work."""
        title = 'Edit experiment start'
        self._autosave_session()
        self.configure(cursor='watch')
        self.update_idletasks()
        try:
            log = apply_shift(plan)
        except Exception as error:
            self.configure(cursor='')
            messagebox.showerror(title, f'Renaming failed and every image keeps its old name:\n{error}', parent=self)
            return
        try:
            update_saved_names(plan)
            note = ''
        except Exception as error:
            note = (f'\n\nSaved sessions could not all be updated ({error}). '
                    f'Results saved with the old names will need to be run again.')
        finally:
            self.configure(cursor='')
        messagebox.showinfo(title, f'Renamed {len(plan.renames)} images. The experiment now starts '
                                   f'{plan.new_start:%Y-%m-%d %H:%M:%S}.\n\nList of renamed files: {log.name}{note}',
                            parent=self)
        latest = latest_session(plan.folder)
        if latest.is_file():
            self._load_session_file(latest)
        else:
            self._begin_experiment_load()
            threading.Thread(target=self._load_worker, args=(str(plan.folder),), daemon=True).start()

    def _start_loading_bar(self, text):
        self._load_prog.stop()
        self._load_prog.configure(mode='indeterminate', value=0)
        self._load_var.set(text)
        self._load_prog.start()

    def _stop_loading_bar(self):
        if str(self._load_prog['mode']) == 'indeterminate':
            self._load_prog.stop()
            self._load_prog.configure(mode='determinate')

    def _begin_experiment_load(self):
        super()._begin_experiment_load()
        self._start_loading_bar('Loading the experiment…')
        self._setup_preview(False)
        self._update_setup_controls()
        self._show_busy()
        self.update_idletasks()

    def _update_load_prog(self, pct):
        self._stop_loading_bar()
        super()._update_load_prog(pct)

    def _on_cache_complete(self):
        self._stop_loading_bar()
        super()._on_cache_complete()
        self._update_setup_controls()
        self._show_busy()
        if self._restored_session is not None:
            self._show_restored_session(self._restored_session)
            self._restored_session = None

    def _load_failed(self, error):
        self._stop_loading_bar()
        self._restored_session = None
        super()._load_failed(error)
        self._update_setup_controls()
        self._show_busy()

    def _load_session(self):
        if not self.inputs_locked():
            super()._load_session()

    def _load_session_file(self, path):
        self._restored_session = Path(path)
        super()._load_session_file(path)

    def _show_restored_session(self, path):
        """Say what a loaded session brought back, and show the drift-corrected view with the crop."""
        exp = self.experiment
        if exp is None:
            return
        parts = [f'scale {self.px_per_cm:.1f} px/cm' if self.px_per_cm else 'no scale']
        drifted = [pid for pid, result in self.drift_results.items() if result.reference_idx is not None]
        parts.append(f'drift correction for {len(drifted)} of {len(exp.plates)} plates' if drifted
                     else 'no drift correction')
        if self._stack_crop_state and self._stack_crop_state.get('enabled'):
            parts.append('crop')
        seeds = sum(len(seeds) for seeds in self.plate_seeds.values())
        if seeds:
            parts.append(f'{seeds} seeds')
        if self.plate_germ:
            parts.append(f'germination results for {len(self.plate_germ)} plates')
        for system in self.systems.values():
            if system.results:
                parts.append(f'{system.name.lower()} for {len(system.results)} plates')
        self._load_var.set(f'Session restored ({path.name}): {", ".join(parts)}.')
        if drifted:
            self._drift_progress_text.set(f'Session restored: {", ".join(parts)}')
            self._setup_sidebar._set_open(self._drift_step, True)
            self._setup_preview(True)
        self._show_setup_footer()

    def _on_exp_loaded(self):
        exp = self.experiment
        plates = sorted(exp.plates)
        self._first_day_img = None
        self._scale_request = None
        self._scale_canvas.delete('all')
        self._scale_status.set('')
        self._px_var.set(f'{self.px_per_cm:.1f}' if self.px_per_cm else '—')
        self._manual_px.set(f'{self.px_per_cm:.1f}' if self.px_per_cm else '')
        for state in (self.drift_results, self._drift_references, self._use_drift_by_plate,
                      self._track_ranges, self._track_settings, self.plate_meas, self.plate_germ,
                      self._assay_save_queue):
            state.clear()
        self._track_range_plate = None
        self._persist_var.set(DEFAULT_PERSIST_N)
        self._perim_var.set(DEFAULT_PERIM_THRESH)
        self._drift_progress['value'] = 0
        self._drift_progress_text.set('')
        self._setup_save.finish()
        self._full_cache.clear()
        self._full_waiting.clear()
        self._germ_segmentation.set(SEED_SEGMENTATION_DEFAULTS)
        self._germ_segmentation.note.set('')
        self._germ_trial = None
        self._export_corrected_stacks.set(False)
        self._stack_format.set('TIFF')
        self._night_grayscale.set(False)
        self._stack_crop_state = None
        self._drift_plate_combo.set_plates(plates)
        self._drift_plate_var.set(plates[0] if plates else '')
        self._drift_load_plate()
        self._setup_preview(False)
        for item in self._plate_tree.get_children():
            self._plate_tree.delete(item)
        counts = count_frames(exp)
        for pid in plates:
            self._plate_tree.insert('', 'end', iid=pid, values=(pid, *counts[pid]))
        self._exp_var.set(exp.name)
        start = min((frame.datetime for plate in exp.plates.values() for frame in plate.frames), default=None)
        self._exp_start_var.set(f'Started {start:%Y-%m-%d %H:%M:%S}' if start else '')
        self._seed_playing = False
        self._seed_play_btn.configure(text='▶')
        self._germ_view.set('Plate preview')
        self._germ_save.finish()
        self._seed_action_status.set('')
        self._seed_plate_combo.set_plates(plates)
        self._seed_plate_var.set(plates[0] if plates else '')
        self._seed_switch_plate()
        self._clear_germ_charts()
        self._refresh_track_progress()
        self.growth_normalization_default = None
        self.growth_normalization_overrides.clear()
        for assay in self.systems.values():
            assay.reset()
        self._drift_set_running(False)
        frames = [frame for pid in plates for frame in exp.plates[pid].frames]
        first = next((frame for frame in frames if frame.mode == 'day'), frames[0] if frames else None)
        if first is None:
            return

        def display(img):
            if self.experiment is not exp:
                return
            if img is None:
                self._scale_status.set('The scale preview image could not be read.')
                return
            self._first_day_img = img
            self._scale_mode = first.mode
            self._scale_zoom, self._scale_pan = 1.0, [0.0, 0.0]
            self._scale_redraw()
            if not self.px_per_cm:
                self._auto_scale()

        def worker():
            try:
                image = load_full(first.path)
            except (OSError, cv2.error):
                image = None
            self.after(0, display, image)

        threading.Thread(target=worker, daemon=True).start()

    def _on_tab_change(self, _event):
        if not self.experiment:
            return
        selected = self.nb.select()
        if selected == self.nb.tabs()[1]:
            self.germ_groups.refresh()
            self._seed_render()
            self._refresh_germ_table()
            self._draw_germ_chart()
        for system in self.systems.values():
            if selected == str(system.tab):
                if system.pid:
                    system._show_normalization()
                    system.update_state()
                    system.group_editor.refresh()
                    system.render()
                else:
                    system.switch()
            else:
                system.pause_playback()
        self._assay_controls_changed()

    def _session_dir(self):
        if self.experiment:
            folder = self._analysis_dir() / SESSION_FOLDER
            folder.mkdir(parents=True, exist_ok=True)
            return folder

    def _collect_session_data(self):
        snapshot = super()._collect_session_data()
        if snapshot is not None:
            snapshot['growth_change']['v2_assays'] = {key: assay.setup() for key, assay in self.systems.items()}
            snapshot['growth_change']['normalization'] = {'default': self.growth_normalization_default,
                                                          'overrides': self.growth_normalization_overrides.copy()}
            snapshot['setup_edits'] = {'grayscale_night': self._night_grayscale.get(),
                                       'save_corrected_stacks': self._export_corrected_stacks.get(),
                                       'stack_format': self._stack_format.get(),
                                       'crop': dict(self._stack_crop_state) if self._stack_crop_state else None}
            snapshot['seed_segmentation'] = dict(self._germ_segmentation.current)
        return snapshot

    def _restore_drift_session(self, session):
        # Restored before the germination results, which are current only with these settings.
        self._germ_segmentation.set(session.get('seed_segmentation'))
        edits = session.get('setup_edits', {})
        if isinstance(edits, dict):
            self._night_grayscale.set(edits.get('grayscale_night') is True)
            self._export_corrected_stacks.set(edits.get('save_corrected_stacks') is True)
            self._stack_format.set(edits.get('stack_format') if edits.get('stack_format') in STACK_FORMATS
                                   else 'TIFF')
            crop = edits.get('crop')
            if not isinstance(crop, dict):
                # Older sessions stored one crop per plate; use the first as the experiment crop.
                older = edits.get('crop_rois')
                crop = next((saved for saved in older.values() if isinstance(saved, dict)), None) \
                    if isinstance(older, dict) else None
            if isinstance(crop, dict):
                try:
                    x0, y0, x1, y1 = map(float, crop['roi'])
                except (KeyError, TypeError, ValueError):
                    pass
                else:
                    if 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1:
                        self._stack_crop_state = {'roi': (x0, y0, x1, y1), 'enabled': crop.get('enabled') is not False}
        super()._restore_drift_session(session)
        self._update_crop_controls()

    def _restore_growth_session(self, saved, plates):
        if isinstance(saved, dict):
            default, overrides = load_growth_normalization(saved, plates)
            self.growth_normalization_default = default
            self.growth_normalization_overrides = overrides
            settings = saved.get('v2_assays', {})
            for key, system in self.systems.items():
                system.restore(settings.get(key), plates)
                system.switch()
                # After the rest of the session (germination, drift) is restored: the cache key depends on it.
                self.after_idle(system.load_cached)

    def _restore_germination_results(self, saved):
        super()._restore_germination_results(saved)
        self._show_germ_segmentation_note()
        self.after_idle(self._seed_switch_plate)

    @staticmethod
    def _superseded_save(folder, settings):
        """The newest save in folder when the new save holds all of it unchanged, as (folder, identity); else None.

        Analysing plate after plate then grows one save instead of piling up overlapping ones, while a save
        whose settings or plate results differ from the new one stays as history.
        """
        saves = stamped_saves(folder)
        if not saves:
            return None
        previous = saves[0]
        if previous.is_symlink() or previous.resolve() != Path(folder).resolve() / previous.name:
            return None
        try:
            original = previous.stat()
            saved = json.loads(saved_file(previous, 'settings.json').read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            return None
        if not isinstance(saved, dict) or not isinstance(saved.get('plate_fingerprints'), dict):
            return None
        per_plate = ('processed_plates', 'plate_fingerprints')
        same_settings = ({k: v for k, v in saved.items() if k not in per_plate}
                         == json.loads(json.dumps({k: v for k, v in settings.items() if k not in per_plate})))
        new = settings['plate_fingerprints']
        if same_settings and all(new.get(pid) == value for pid, value in saved['plate_fingerprints'].items()):
            return previous.resolve(), (original.st_dev, original.st_ino, original.st_mtime_ns)
        return None

    @staticmethod
    def _fingerprint(*data):
        """A short digest of a plate's saved results, to tell whether a later save changed them."""
        text = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha1(text.encode('utf-8')).hexdigest()

    def _save_assay_snapshot(self, assay, write, fingerprints, progress=False, settings=None):
        """Run write(stage) in the background into a new timestamped folder of the assay's tab folder;
        with progress, write(stage, report) reports (done, total).

        fingerprints maps each saved plate to _fingerprint() of its results.
        """
        info = next((pane.saving for pane in self.systems.values() if pane.name == assay), self._germ_save)
        exp = self.experiment
        if settings is None:
            settings = self._assay_settings(assay)
        settings['processed_plates'] = sorted(fingerprints)
        settings['plate_fingerprints'] = dict(fingerprints)
        if assay in self._assay_save_jobs:
            self._assay_save_queue[assay] = exp, write, fingerprints, progress, settings
            return
        slug = next(key for key, name in ASSAYS.items() if name == assay)
        folder = self._analysis_dir() / ASSAY_FOLDERS[slug]
        replacement = self._superseded_save(folder, settings)
        try:
            coverage = growth_plate_coverage(fingerprints, len(exp.plates)) if fingerprints else ''
        except ValueError:      # plate folders not named plate1, plate2, …
            coverage = ''
        self._assay_save_jobs[assay] = exp
        info.start('Saving results…')
        inner = write

        def write(stage, *report):
            # The settings go with the session and masks into Session parameters.
            parameters = stage / PARAMETERS
            parameters.mkdir(exist_ok=True)
            (parameters / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
            inner(stage, *report)

        def report(done, total):
            # Called from the saving thread between steps. While tracking runs, saving waits here, so tracking
            # gets the whole computer and the save carries on where it stopped once tracking is done.
            if self._tracking_running():
                self.after(0, info.paused)
                while self._tracking_running() and not self._closing:
                    time.sleep(0.5)
            self.after(0, info.update, done, total)

        def finish(error, name=''):
            self._assay_save_jobs.pop(assay, None)
            if self.experiment is exp:
                info.finish('Saving failed' if error else f'Results saved in {folder.name}/{name}')
                if error:
                    messagebox.showerror('Export failed', error, parent=self)
            else:
                info.finish()
            queued = self._assay_save_queue.pop(assay, None)
            if queued and queued[0] is self.experiment:
                self._save_assay_snapshot(assay, *queued[1:])

        def worker():
            try:
                with self._assay_output(folder, replacement, coverage) as (stage, out):
                    if progress:
                        write(stage, report)
                    else:
                        write(stage)
            except Exception as error:
                self.after(0, finish, str(error))
            else:
                self.after(0, finish, None, out.name)

        threading.Thread(target=worker, daemon=True).start()

    def _tracking_running(self):
        return self._system_job is not None or self._track_job is not None

    def _export_all(self):
        if not self.experiment or self._track_job is not None:
            return
        debug = self._germ_debug.get()
        plates = [pid for pid in self.plate_germ if self.plate_seeds.get(pid) and self._tracking_is_current(pid)]
        if not plates:
            return
        session = self._collect_session_data()
        measurements = {pid: self.plate_meas[pid].copy() for pid in plates}
        germ = {pid: self.plate_germ[pid].copy() for pid in plates}
        frames = {pid: self.experiment.plates[pid].frames for pid in plates}
        drift = {pid: self._analysis_drift(pid) for pid in plates}
        scale = self.px_per_cm

        def write(out, report):
            rows, inputs = mask_inputs() if debug else ([], {})
            # Reading and writing the mask images takes far longer than the rest, so each frame counts as a step.
            total = self._export_steps(session, germ) + growth_debug_steps(rows, inputs)
            done = 0

            def tick():
                nonlocal done
                done += 1
                report(min(done, total), total)

            self._export_worker(out, session, measurements, germ, tick)
            if debug:
                _write_debug_bundle(out/PARAMETERS/'germination_masks.zip', rows, inputs, self._analysis_image,
                                    scale, tick)

        def mask_inputs():
            masks, rows = {pid: {} for pid in plates}, []
            empty = np.empty((0, 2), dtype=np.float32)
            for pid in plates:
                for seed in session['plate_seeds'][pid]:
                    sid = seed['id']
                    result = germ[pid][sid]
                    for m in measurements[pid].get(sid, []):
                        rows.append(GrowthMeasurement(pid, seed['genotype'], sid, seed['group_num'],
                                                      m.frame_idx, result.frame_reported, m.elapsed_h, 0, m.mode,
                                                      root_status=m.measurement_source))
                        outline = getattr(m, 'contour_disp', None)
                        if outline:
                            frame_masks = masks[pid].setdefault(m.frame_idx, {})
                            frame_masks[sid] = GrowthOverlay([np.asarray(outline)], empty, [])
            return rows, {pid: (frames[pid], drift[pid], masks[pid]) for pid in plates}

        assay = ASSAYS['germination']
        fingerprints = {pid: self._fingerprint(session['germination_results'].get(pid),
                                               session['plate_seeds'].get(pid), session['plate_rois'].get(pid))
                        for pid in plates}
        settings = {**self._assay_settings(assay), 'px_per_cm': scale, 'masks_saved': debug}
        self._save_assay_snapshot(assay, write, fingerprints, progress=True, settings=settings)

    def _export_current_germ_masks(self):
        if self._germ_debug.get() and not self.inputs_locked():
            self._export_all()

    def _finish_close(self):
        if self.inputs_locked():
            self.after(200, self._finish_close)
            return
        if self._autosave_job is not None:
            # The final save below includes the pending one.
            self.after_cancel(self._autosave_job)
            self._autosave_job = None
        super()._finish_close()


if __name__ == '__main__':
    if sys.platform == 'win32':
        # Its own app ID makes the taskbar show the SPIRO icon rather than python.exe's.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('SPIRO.Analyzer')
        except (AttributeError, OSError):
            pass
    SpiroApp().mainloop()
