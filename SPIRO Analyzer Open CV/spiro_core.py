"""The SPIRO Analyzer window base: experiment loading, frames, frame ranges, groups (ROIs) and charts
shared by every tab. SpiroBase combines it with the original tools of each tab; SpiroApp, in
spiro_analyzer_openCV.py, builds the current interface on top."""

import cv2
import numpy as np
import tkinter as tk
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from spiro_base import (BG, FG, GREEN, GradientBar, PlateSelector, ROI_PALETTE, SPIRO_G, UI_FONT, UI_FONT_SM,
                        apply_spiro_theme, ask_label, crisp_text, plate_labels, respell, rounded_piltk)
from spiro_data import DisplayCache, load_experiment
from spiro_germination_tab import GerminationBase
from spiro_preparation_tab import PreparationBase
from spiro_storage import StorageBase
from tkinter import messagebox, ttk


# ══════════════════════════════════════════════════════════════════════
class SpiroBase(PreparationBase, GerminationBase, StorageBase, tk.Tk):
    """Window and shared state. The subclass builds the interface in _build_ui and sets the title and icon."""

    def __init__(self):
        crisp_text()
        super().__init__()
        self.geometry('1440x900')
        self.configure(bg=BG)
        self.resizable(True, True)
        apply_spiro_theme(self)

        # ── Global state ─────────────────────────────────────────────
        self.experiment    = None        # Experiment object
        self.display_cache = DisplayCache()
        self.px_per_cm     = 0.0
        self._scale_p1     = None
        self._scale_p2     = None
        self._first_day_img = None       # full-res for scale detection

        # Per-plate drift results  {plate_id: DriftResult}
        self.drift_results = {}

        # Per-plate ROI lists  {plate_id: [{id,name,rect,color,condition}]}
        self.plate_rois    = {}
        # Each group's condition (treatment) is kept apart from its name: charts get one panel per condition.
        self.separate_conditions = tk.BooleanVar(value=False)

        # Per-plate seed data
        # {plate_id: [{id,cx,cy,genotype,group_num,color,...}]}
        self.plate_seeds   = {}
        # {plate_id: {seed_id: [SeedMeasurement]}}
        self.plate_meas    = {}
        # {plate_id: {seed_id: GerminationResult}}
        self.plate_germ    = {}

        # Tab state
        self._drift_frames  = []
        self._drift_idx     = 0
        self._drift_playing = False
        self._drift_job     = None
        self._drift_references = {}
        self._use_drift_by_plate = {}
        self._track_job = None
        self._track_ranges = {}
        self._track_settings = {}
        self._track_range_plate = None
        self._seed_idx      = 0
        self._seed_playing  = False
        self._germ_chart_cache = {}
        self._assay_save_jobs = {}
        self._assay_save_queue = {}
        self._closing = False
        self._germ_files = {}           # plate -> the file beside the session holding its germination results
        self._germ_file_writes = set()  # those files still being written
        self._loading_experiment = False
        self._scale_request = None

        self._build_ui()


    def _set_workflow_tabs_enabled(self, enabled):
        state = 'normal' if enabled else 'disabled'
        for tab_idx in range(1, len(self.nb.tabs())):
            try:
                self.nb.tab(tab_idx, state=state)
            except tk.TclError:
                pass

    def _progress_footer(self, tab, text):
        footer = ttk.Frame(tab, padding=(12, 4))
        footer.pack(side='bottom', fill='x')
        bar = GradientBar(footer, length=192)
        bar.pack(side='right')
        ttk.Label(footer, textvariable=text, font=UI_FONT_SM, foreground=GREEN).pack(
            side='right', padx=(12, 8))
        return footer, bar


    def _plate_picker(self, parent, plate_var, on_select):
        row = ttk.Frame(parent, style='Panel.TFrame')
        row.pack(fill='x')
        ttk.Label(row, text='Plate #', style='Panel.TLabel').pack(side='left')
        selector = PlateSelector(row, plate_var, on_select)
        selector.pack(side='left', padx=8)
        return selector


    def _begin_experiment_load(self):
        self._loading_experiment = True
        self._set_workflow_tabs_enabled(False)
        self._load_prog['value'] = 0
        self._load_var.set('Loading the experiment…')

    def _load_failed(self, error):
        self._loading_experiment = False
        self._load_var.set('Experiment loading failed')
        self._set_workflow_tabs_enabled(self.experiment is not None)
        messagebox.showerror('Load error', error)

    def _load_worker(self, folder):
        try:
            exp = load_experiment(folder)
        except Exception as e:
            self.after(0, self._load_failed, str(e))
            return
        self.experiment = exp
        self.px_per_cm = 0.0
        self._scale_p1 = self._scale_p2 = None
        self.plate_rois.clear()
        self.plate_seeds.clear()
        self.after(0, self._on_exp_loaded)
        self._preload_experiment(exp)

    def _preload_experiment(self, exp):
        all_frames = [frame for pid in sorted(exp.plates) for frame in exp.plates[pid].frames]

        def prog(i, n):
            self.after(0, self._update_load_prog, int(i / n * 100))

        self.display_cache.clear()
        self.display_cache.preload(all_frames, prog,
            done_cb=lambda: self.after(0, self._on_cache_complete))

    def _on_cache_complete(self):
        self._loading_experiment = False
        self._set_workflow_tabs_enabled(True)
        self._load_prog['value'] = 100
        self._load_var.set('Experiment loading complete')


    def _update_load_prog(self, pct):
        self._load_prog['value'] = pct


    def _build_frame_range(self, parent, on_edit):
        controls = ttk.Frame(parent, style='Panel.TFrame')
        enabled = tk.BooleanVar(value=True)
        toggle = ttk.Checkbutton(controls, text='Use frame range', variable=enabled, command=on_edit,
                                 style='Panel.TCheckbutton')
        toggle.pack(anchor='w')
        numbers = ttk.Frame(controls, style='Panel.TFrame')
        numbers.pack(fill='x', pady=(2, 0))
        first, last = tk.StringVar(value='1'), tk.StringVar(value='1')
        fields = []
        for label, variable in (('From', first), ('To', last)):
            ttk.Label(numbers, text=label, style='Sidebar.TLabel').pack(side='left')
            field = ttk.Spinbox(numbers, from_=1, to=1, width=5, font=UI_FONT,
                                textvariable=variable, state='disabled')
            field.pack(side='left', padx=(4, 10))
            variable.trace_add('write', on_edit)
            fields.append(field)
        return controls, enabled, first, last, fields, toggle


    def _copy_rois(self, rois):
        """Return independent ROI dictionaries so plates never share mutable ROI state."""
        copied = []
        for r in rois or []:
            copied.append({
                'id': int(r['id']),
                'name': str(r.get('name', '')),
                'rect': tuple(r.get('rect', (0, 0, 0, 0))),
                'color': r.get('color', SPIRO_G),
                'condition': str(r.get('condition', '')),
            })
            if 'corners' in r:
                copied[-1]['corners'] = [list(point) for point in r['corners']]
        return copied


    def _plate_frames(self, pid):
        """The frames of plate pid, or [] without an experiment or such a plate."""
        plate = self.experiment.plates.get(pid) if self.experiment and pid else None
        return plate.frames if plate else []


    @staticmethod
    def _frame_range_values(selections, pid, frame_count):
        """The frame range of a plate. A plate gets its own range when the user sets one or the plate is
        analysed. Until then it shows the range of the first plate that got one, clipped to its own frames."""
        whole = ('1', str(max(1, frame_count)), True)
        if pid in selections or not frame_count:
            return selections.get(pid, whole)
        for first, last, enabled in list(selections.values())[:1]:
            try:
                first, last = int(first), min(int(last), frame_count)
            except (TypeError, ValueError):
                break
            if 1 <= first <= last:
                return str(first), str(last), enabled
        return whole

    @staticmethod
    def _saved_frame_ranges(saved, plates):
        ranges = {}
        if isinstance(saved, dict):
            for pid, selection in saved.items():
                if pid in plates and isinstance(selection, (list, tuple)) and len(selection) == 3:
                    first, last, enabled = selection
                    ranges[pid] = (str(first), str(last), enabled is True)
        return ranges

    def _restore_frame_ranges(self, selections, saved, plates, analysed=()):
        """Put the saved ranges first, so the plate whose range was set first stays the one new plates copy.
        Plates analysed without a saved range used the whole time-lapse, and keep it."""
        restored = self._saved_frame_ranges(saved, plates)
        for pid in analysed:
            if pid in plates and pid not in restored:
                restored[pid] = ('1', str(max(1, len(plates[pid].frames))), True)
        restored.update((pid, value) for pid, value in selections.items() if pid not in restored)
        selections.clear()
        selections.update(restored)


    def _frames_in_range(self, pid, selections, keep=False):
        """The plate's frames in its range. keep, when the plate is analysed, gives the plate its range for good,
        so later edits on another plate never change it."""
        frames = self.experiment.plates[pid].frames
        first, last, enabled = self._frame_range_values(selections, pid, len(frames))
        if keep and frames:
            selections.setdefault(pid, (first, last, enabled))
        if not enabled or not frames:
            return frames
        try:
            first, last = int(first), int(last)
            if 1 <= first <= last <= len(frames):
                return frames[first - 1:last]
        except ValueError:
            pass
        raise ValueError(f'{pid}: enter an inclusive frame range from 1 to {len(frames)}.')


    def _show_assay_plate(self, bar, label, pid):
        available = [name for name, plate in sorted(self.experiment.plates.items()) if plate.frames]
        number = available.index(pid) + 1
        name = f'plate {number}' if pid == f'plate{number}' else pid
        bar['value'] = 0
        label.set(f'Processing {name} out of {len(available)}')


    @staticmethod
    def _raster_chart(figure):
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba()).copy())
        iw, ih = image.size
        panels = []     # where each panel's plot area lies in the image, and its time range
        for ax in figure.axes:
            if ax.get_visible():
                x, y, w, h = ax.bbox.bounds
                panels.append(((x / iw, (ih - y - h) / ih, (x + w) / iw, (ih - y) / ih), ax.get_xlim()))
        return image, panels

    @staticmethod
    def _draw_chart_canvas(canvas, chart, empty_text):
        canvas.delete('all')
        canvas._chart_fit = None
        cw, ch = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        if chart is None:
            canvas.create_text(cw / 2, ch / 2, text=empty_text, fill=FG, font=UI_FONT)
            return
        image, panels = chart
        factor = min(cw / image.width, ch / image.height)
        w, h = max(1, round(image.width * factor)), max(1, round(image.height * factor))
        x, y = (cw - w) // 2, (ch - h) // 2
        canvas._chart_photo = rounded_piltk(image.resize((w, h), Image.LANCZOS), canvas)
        canvas.create_image(x, y, anchor='nw', image=canvas._chart_photo)
        canvas._chart_fit = [(x + x0 * w, y + y0 * h, x + x1 * w, y + y1 * h, limits)
                             for (x0, y0, x1, y1), limits in panels]


    @staticmethod
    def _growth_roi_handles(rect):
        x, y, w, h = rect
        return (
            ('nw', x, y), ('n', x + w / 2, y), ('ne', x + w, y),
            ('e', x + w, y + h / 2), ('se', x + w, y + h), ('s', x + w / 2, y + h),
            ('sw', x, y + h), ('w', x, y + h / 2),
        )


    @staticmethod
    def _roi_hit(rois, point, margin):
        """Return the ROI under a point and the edge/corner handle being grabbed (None = move)."""
        px, py = point
        for roi in reversed(rois):
            x, y, w, h = roi['rect']
            if x - margin <= px <= x + w + margin and y - margin <= py <= y + h + margin:
                horizontal = min(('w', 'e'), key=lambda side: abs(px - (x if side == 'w' else x+w)))
                vertical = min(('n', 's'), key=lambda side: abs(py - (y if side == 'n' else y+h)))
                handle = (vertical if min(abs(py - y), abs(py - y - h)) <= margin else '')
                if min(abs(px - x), abs(px - x - w)) <= margin:
                    handle += horizontal
                return roi, handle or None
        return None, None

    @staticmethod
    def _dragged_rect(roi, handle, start, point, image_size):
        px, py = point
        aw, ah = image_size
        if roi is None:
            return (min(start[0], px), min(start[1], py), abs(px - start[0]), abs(py - start[1]))
        x, y, w, h = roi['rect']
        if handle is None:
            return (np.clip(x + px - start[0], 0, max(0, aw-w)),
                    np.clip(y + py - start[1], 0, max(0, ah-h)), w, h)
        right, bottom = x + w, y + h
        dx, dy = px - start[0], py - start[1]
        left = np.clip(x + dx, 0, right - 3) if 'w' in handle else x
        top = np.clip(y + dy, 0, bottom - 3) if 'n' in handle else y
        right = np.clip(right + dx, left + 3, aw) if 'e' in handle else right
        bottom = np.clip(bottom + dy, top + 3, ah) if 's' in handle else bottom
        return (left, top, right - left, bottom - top)

    def _known_group_names(self):
        """Group names already in use, offered when naming a new group; the subclass knows the plates."""
        return []

    def _respell_everywhere(self, field, text):
        """Spell a group name or condition as text on every plate (see respell); the subclass knows the plates."""
        return 0

    def _dropped_rois(self, rois, roi, start, point, rect, scale, title):
        """Apply a finished ROI drag to a copy of rois; None when nothing changed."""
        if max(abs(point[0]-start[0]), abs(point[1]-start[1])) * scale < 3 or min(rect[2:]) < 3:
            return None
        rois = self._copy_rois(rois)
        rect = tuple(round(v) for v in rect)
        if roi is None:
            rid = max((r['id'] for r in rois), default=0) + 1
            name = ask_label(self, title, 'Group name', f'Group {rid}', self._known_group_names())
            if not name:
                return None
            respell(rois, 'name', name)
            self._respell_everywhere('name', name)
            rois.append(dict(id=rid, name=name, rect=rect, color=ROI_PALETTE[(rid-1) % len(ROI_PALETTE)]))
        else:
            updated = next(r for r in rois if r['id'] == roi['id'])
            updated['rect'] = rect
            if 'corners' in updated:
                old_x, old_y, old_w, old_h = roi['rect']
                x, y, w, h = rect
                if old_w > 0 and old_h > 0:
                    updated['corners'] = [[x + (cx - old_x) * w / old_w, y + (cy - old_y) * h / old_h]
                                          for cx, cy in updated['corners']]
                else:
                    updated.pop('corners')
        return rois


    @staticmethod
    def _roi_contains(roi, point):
        x, y, w, h = roi['rect']
        if not (x <= point[0] <= x + w and y <= point[1] <= y + h):
            return False
        corners = roi.get('corners')
        return corners is None or cv2.pointPolygonTest(np.float32(corners), point, False) >= 0

    @classmethod
    def _roi_for(cls, rois, point, preferred=None):
        """The group a point belongs to: of the groups containing it, the one it lies deepest inside.
        Where two group outlines overlap, a seedling at the edge of one is the first or last of the other's row."""
        def depth(roi):
            corners = roi.get('corners')
            if corners is not None:
                return cv2.pointPolygonTest(np.float32(corners), point, True)
            x, y, w, h = roi['rect']
            return min(point[0] - x, x + w - point[0], point[1] - y, y + h - point[1])
        hits = [r for r in rois if cls._roi_contains(r, point)]
        return max(hits, key=lambda r: (depth(r), r['id'] == preferred), default=None)

    def _same_name_groups(self, rois):
        """Groups of one plate that charts and saved files would pool: the same name (and condition, when
        conditions are shown), however capitalised. Each entry lists the groups sharing a name."""
        conditions = self.separate_conditions.get()
        named = {}
        for roi in rois:
            key = (roi['name'].strip().casefold(),
                   str(roi.get('condition') or '').strip().casefold() if conditions else '')
            named.setdefault(key, []).append(roi)
        return [same for same in named.values() if len(same) > 1]

    def _group_problems(self, rois, seeds):
        """What would make a plate's results misleading, in words for the user: groups sharing a name, whose
        seedlings are pooled into one, and groups with no seedlings, which no chart or file shows."""
        problems = [f'{len(same)} groups are named “{same[0]["name"]}”, so their seedlings are pooled into one '
                    'group. Double-click the name of the group that differs to rename it.'
                    for same in self._same_name_groups(rois)]
        counted = {seed.get('roi_id') for seed in seeds}
        problems += [f'“{roi["name"]}” has no seedlings: no seed lies inside its rectangle (where rectangles '
                     'overlap, a seed belongs to the one it lies deeper inside). Drag its edges over its seeds, '
                     'or remove the group.' for roi in rois if roi['id'] not in counted]
        return problems

    def _groups_look_right(self, pid, rois, seeds):
        """Before tracking: True when the groups look right, or the user chooses to track anyway."""
        problems = self._group_problems(rois, seeds)
        if not problems:
            return True
        plate = dict(plate_labels(self.experiment.plates)).get(pid, pid)
        return messagebox.askyesno(
            'Check the groups', f'{plate}:\n\n' + '\n\n'.join(f'• {problem}' for problem in problems)
            + '\n\nTrack anyway?', icon='warning', default='no', parent=self)
