"""
spiro_gui.py  —  SPIRO Arabidopsis Analyzer v6
===============================================
Experiment setup, drift correction, test groups, germination and growth assays.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import tkinter.font as tkfont
import cv2
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
import threading
import json
import csv
import shutil
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_agg import FigureCanvasAgg

from spiro_data    import (load_experiment, count_frames,
                            load_display, load_full, green_channel,
                            DISPLAY_SCALE, DisplayCache, FrameInfo)
from spiro_scale   import detect_scale_bar, px_per_cm_from_points
from spiro_drift   import DriftResult, compute_drift_async, apply_warp, scale_warp, export_drift_stacks
from spiro_seeds   import (detect_seeds_in_roi, detect_seedlings_in_roi, track_seeds_fullres, GerminationResult,
                            SeedMeasurement,
                            detect_all_germinations, DEFAULT_PERIM_THRESH, DEFAULT_PERSIST_N)
from spiro_growth  import track_growth
from spiro_growth_debug import write_growth_debug
from spiro_charts  import (germination_figure, growth_figure, growth_curve_statistics, endpoint_figure,
                            endpoint_statistics, GROWTH_METRICS, CHANGE_LABELS, growth_changes,
                            change_figure, change_curve_statistics, change_endpoint_statistics, white_chart_exports)
from spiro_widgets import (apply_global_style, cv2pil, piltk, fit_image,
                            BG, BG_PANEL, FG, ACCENT, GREEN, RED, YELLOW)

# SPIRO design tokens (local GUI theme)
BG       = '#0b0b0b'     # very dark grey primary background
BG2      = '#111111'     # panels / toolbar
BG3      = '#232622'     # widgets / buttons
BG4      = '#2e322c'     # hover
BORDER   = '#242424'     # dark grey borders/separators
PANEL    = '#191c18'     # sidebar step / settings cards (lifted from BG for contrast)
PANEL_BORDER = '#30362d'
SPIRO_G  = '#6fbe44'     # highlighted SPIRO green
SPIRO_GD = '#5aa936'
FG       = '#8f938d'     # softer darker grey text
FG2      = '#8f938d'
ACCENT   = SPIRO_G
GREEN    = SPIRO_G
YELLOW   = SPIRO_G      # scale bar / active values now green
RED      = '#d9534f'
BLUE     = SPIRO_G


def _pick_font(root=None):
    """Use Agency FB when installed; otherwise fall back safely."""
    try:
        families = {family.casefold(): family for family in tkfont.families(root)}
        return families.get('agency fb', 'Arial')
    except Exception:
        return 'Arial'

FONT_NAME = 'Agency FB'

# Centralized GUI font sizes — edit only these to scale the whole interface.
UI_FONT_SIZE     = 17
SMALL_FONT_SIZE  = 15
HEADER_FONT_SIZE = 19

UI_FONT         = (FONT_NAME, UI_FONT_SIZE)
UI_FONT_BOLD    = (FONT_NAME, HEADER_FONT_SIZE)   # intentionally not bold
UI_FONT_SM      = (FONT_NAME, SMALL_FONT_SIZE)
UI_FONT_SM_BOLD = (FONT_NAME, SMALL_FONT_SIZE)    # intentionally not bold


class RoundedButton(tk.Canvas):
    """Small dependency-free rounded button for the SPIRO dark theme."""
    def __init__(self, parent, text='', command=None, width=None, height=40,
                 primary=False, radius=9, **kwargs):
        self.command = command
        self.text = text
        self.primary = primary
        self.radius = radius
        self._hover = False
        font = kwargs.pop('font', UI_FONT)
        # Estimate width from text when not explicitly provided.
        if width is None:
            width = max(96, len(str(text)) * 9 + 28)
        elif width < 20:  # ttk-style character width compatibility
            width = max(34, int(width) * 12)
        kwargs.setdefault('bg', BG)
        super().__init__(parent, width=width, height=height,
                         highlightthickness=0, bd=0, cursor='hand2', **kwargs)
        self._font = font
        self.bind('<Enter>', self._on_enter)
        self.bind('<Leave>', self._on_leave)
        self.bind('<ButtonPress-1>', self._on_press)
        self.bind('<ButtonRelease-1>', self._on_release)
        self.bind('<Configure>', lambda e: self._draw())
        self._draw()

    def _round_rect(self, x1, y1, x2, y2, r, **kw):
        points = [x1+r,y1, x2-r,y1, x2,y1, x2,y1+r, x2,y2-r, x2,y2,
                  x2-r,y2, x1+r,y2, x1,y2, x1,y2-r, x1,y1+r, x1,y1]
        return self.create_polygon(points, smooth=True, **kw)

    def _draw(self):
        self.delete('all')
        w = max(1, self.winfo_width()); h = max(1, self.winfo_height())
        if self.command is None:
            fill, fg, outline = BG3, '#666b66', BORDER
        elif self.primary:
            fill = SPIRO_GD if self._hover else SPIRO_G
            fg = '#000000'
            outline = SPIRO_G
        else:
            fill = BG4 if self._hover else BG3
            fg = FG
            outline = BORDER if not self._hover else SPIRO_GD
        self._round_rect(1, 1, w-2, h-2, self.radius, fill=fill, outline=outline, width=1)
        self.create_text(w//2, h//2, text=self.text, fill=fg, font=self._font)

    def _on_enter(self, event=None):
        self._hover = True; self._draw()

    def _on_leave(self, event=None):
        self._hover = False; self._draw()

    def _on_press(self, event=None):
        self.move('all', 0, 1)

    def _on_release(self, event=None):
        self._draw()
        if self.command:
            self.command()

    def configure(self, cnf=None, **kw):
        if cnf:
            kw.update(cnf)
        if 'text' in kw:
            self.text = kw.pop('text')
        if 'command' in kw:
            self.command = kw.pop('command')
        if 'primary' in kw:
            self.primary = kw.pop('primary')
        if kw:
            super().configure(**kw)
        self._draw()

    config = configure


class PlateSelector(ttk.Combobox):
    """Display plate numbers while keeping experiment IDs in the analysis state."""

    def __init__(self, parent, plate_var, on_select):
        super().__init__(parent, state='readonly', width=5, font=UI_FONT)
        self.plate_var = plate_var
        self.ids = []
        self._selection_trace = plate_var.trace_add('write', self._sync)
        self.bind('<<ComboboxSelected>>', lambda _event: self._select(on_select))

    def set_plates(self, plates):
        self.ids = list(plates)
        numbers = [int(pid[5:]) for pid in self.ids if pid.startswith('plate') and pid[5:].isdecimal()]
        if len(set(numbers)) == len(self.ids):
            entries = sorted(zip(numbers, self.ids))
            self.ids = [pid for _, pid in entries]
            self['values'] = [str(number) for number, _ in entries]
        else:
            self['values'] = [str(i) for i in range(1, len(self.ids) + 1)]
        self._sync()

    def _sync(self, *_):
        pid = self.plate_var.get()
        if pid in self.ids:
            self.current(self.ids.index(pid))
        else:
            self.set('')

    def _select(self, on_select):
        index = self.current()
        if index >= 0:
            self.plate_var.set(self.ids[index])
            on_select()

    def destroy(self):
        self.plate_var.trace_remove('write', self._selection_trace)
        super().destroy()


class SpiroSlider(tk.Canvas):
    """SPIRO-style horizontal slider: grey bar + green round handle."""
    def __init__(self, parent, from_=0, to=1, variable=None, command=None,
                 length=220, height=30, knob_radius=11, **kwargs):
        self.from_ = float(from_)
        self.to = float(to)
        self.variable = variable
        self.command = command
        self.length = int(length)
        self.height = int(height)
        self.knob_radius = int(knob_radius)
        self._dragging = False
        self._val = float(self.from_)
        try:
            if self.variable is not None:
                self._val = float(self.variable.get())
        except Exception:
            pass
        super().__init__(parent, width=self.length, height=self.height, bg=BG,
                         highlightthickness=0, bd=0, cursor='hand2', **kwargs)
        self.bind('<Button-1>', self._on_click)
        self.bind('<B1-Motion>', self._on_drag)
        self.bind('<ButtonRelease-1>', self._on_release)
        self.bind('<Configure>', lambda e: self._draw())
        self._draw()

    def _value(self):
        try:
            if self.variable is not None:
                self._val = float(self.variable.get())
        except Exception:
            pass
        return self._val

    def _set_value(self, value, callback=True):
        value = max(self.from_, min(self.to, float(value)))
        self._val = value
        if self.variable is not None:
            try:
                if isinstance(self.variable, tk.IntVar):
                    self.variable.set(int(round(value)))
                else:
                    self.variable.set(value)
            except Exception:
                pass
        self._draw()
        if callback and self.command:
            self.command(str(value))

    def _x_to_value(self, x):
        w = max(1, self.winfo_width())
        r = self.knob_radius
        usable = max(1, w - 2*r)
        frac = (x - r) / usable
        frac = max(0.0, min(1.0, frac))
        return self.from_ + frac * (self.to - self.from_)

    def _value_to_x(self, value):
        w = max(1, self.winfo_width())
        r = self.knob_radius
        usable = max(1, w - 2*r)
        if self.to == self.from_:
            frac = 0.0
        else:
            frac = (float(value) - self.from_) / (self.to - self.from_)
        frac = max(0.0, min(1.0, frac))
        return r + frac * usable

    def _draw(self):
        self.delete('all')
        w = max(1, self.winfo_width())
        h = max(1, self.winfo_height())
        r = self.knob_radius
        cy = h // 2
        track_h = 8
        # Track
        self.create_rectangle(
            r, cy-track_h//2, w-r, cy+track_h//2,
            fill=BG3, outline=BORDER, width=1
        )
        # Handle
        x = self._value_to_x(self._value())
        self.create_oval(
            x-r, cy-r, x+r, cy+r,
            fill=SPIRO_G, outline='#000000', width=1
        )

    def _on_click(self, event):
        self._dragging = True
        self._set_value(self._x_to_value(event.x))

    def _on_drag(self, event):
        self._set_value(self._x_to_value(event.x))

    def _on_release(self, event):
        self._dragging = False

    def set(self, value):
        self._set_value(value, callback=False)

    def get(self):
        return self._value()

    def configure(self, cnf=None, **kw):
        if cnf:
            kw.update(cnf)
        if 'from_' in kw:
            self.from_ = float(kw.pop('from_'))
        if 'to' in kw:
            self.to = float(kw.pop('to'))
        if 'command' in kw:
            self.command = kw.pop('command')
        if 'variable' in kw:
            self.variable = kw.pop('variable')
        if 'length' in kw:
            self.length = int(kw.pop('length'))
            kw['width'] = self.length
        if kw:
            super().configure(**kw)
        self._draw()

    config = configure


def apply_spiro_theme(root):
    """Theme only from spiro_gui.py, so no other files need editing."""
    s = ttk.Style(root)
    try:
        s.theme_use('clam')
    except tk.TclError:
        pass
    global FONT_NAME, UI_FONT, UI_FONT_BOLD, UI_FONT_SM, UI_FONT_SM_BOLD
    FONT_NAME = _pick_font(root)
    UI_FONT = (FONT_NAME, UI_FONT_SIZE)
    UI_FONT_BOLD = (FONT_NAME, HEADER_FONT_SIZE)   # intentionally not bold
    UI_FONT_SM = (FONT_NAME, SMALL_FONT_SIZE)
    UI_FONT_SM_BOLD = (FONT_NAME, SMALL_FONT_SIZE) # intentionally not bold
    root.configure(bg=BG)
    root.option_add('*TCombobox*Listbox.background', BG)
    root.option_add('*TCombobox*Listbox.foreground', FG)
    root.option_add('*TCombobox*Listbox.font', UI_FONT)
    root.option_add('*TCombobox*Listbox.selectBackground', BG3)
    root.option_add('*TCombobox*Listbox.selectForeground', FG)
    s.configure('TFrame', background=BG)
    s.configure('Panel.TFrame', background=PANEL)
    s.configure('Card.TFrame', background=PANEL, borderwidth=1, relief='solid',
                bordercolor=PANEL_BORDER, lightcolor=PANEL_BORDER, darkcolor=PANEL_BORDER)
    s.configure('Toolbar.TFrame', background=BG2)
    s.configure('TLabel', background=BG, foreground=FG, font=UI_FONT)
    s.configure('Panel.TLabel', background=PANEL, foreground=FG, font=UI_FONT)
    s.configure('Sidebar.TLabel', background=PANEL, foreground=FG, font=UI_FONT_SM)
    s.configure('SidebarHeading.TLabel', background=PANEL, foreground='#dce3db',
                font=UI_FONT_BOLD)
    s.configure('Active.TLabel', background=BG, foreground=SPIRO_G, font=UI_FONT_BOLD)
    s.configure('TButton', background=BG3, foreground=FG, borderwidth=1, focusthickness=0, focuscolor=BG3, padding=(14, 8), font=UI_FONT, relief='flat', bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    outline = [('!disabled', 'active', SPIRO_G), ('!disabled', 'focus', SPIRO_G), ('', BORDER)]
    s.map('TButton', background=[('', BG3)], bordercolor=outline,
          lightcolor=outline, darkcolor=outline)
    s.configure('TLabelframe', background=BG, foreground=SPIRO_G, borderwidth=1, relief='solid', bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    s.configure('TLabelframe.Label', background=BG, foreground=SPIRO_G, font=UI_FONT)
    s.configure('Grey.TLabelframe', background=BG, foreground=FG, borderwidth=1, relief='solid', bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    s.configure('Grey.TLabelframe.Label', background=BG, foreground=FG, font=UI_FONT)
    s.configure('Grey.Horizontal.TProgressbar', troughcolor=BG3, background=FG, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    option_outline = outline[:-1] + [('', BG)]
    for kind in ('Checkbutton', 'Radiobutton'):
        style = f'T{kind}'
        s.layout(style, [(f'{kind}.border', {
            'sticky': 'nswe', 'border': 1, 'children': s.layout(style)
        })])
        s.configure(style, background=BG, foreground=FG, font=UI_FONT,
                    padding=(6, 3), borderwidth=1, relief='solid',
                    focusthickness=0, focuscolor=BG,
                    indicatorbackground=BG3, indicatorforeground=SPIRO_G,
                    upperbordercolor=BORDER, lowerbordercolor=BORDER)
        s.map(style, background=[('', BG)], bordercolor=option_outline,
              lightcolor=option_outline, darkcolor=option_outline,
              indicatorbackground=[('', BG3)], upperbordercolor=outline, lowerbordercolor=outline)
        panel_outline = outline[:-1] + [('', PANEL)]
        s.configure(f'Panel.{style}', background=PANEL, focuscolor=PANEL)
        s.map(f'Panel.{style}', background=[('', PANEL)], bordercolor=panel_outline,
              lightcolor=panel_outline, darkcolor=panel_outline,
              indicatorbackground=[('', BG3)], upperbordercolor=outline, lowerbordercolor=outline)
    s.configure('TCombobox', fieldbackground=BG, background=BG, foreground=FG, arrowcolor=SPIRO_G, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, font=UI_FONT)
    s.map('TCombobox', background=[('', BG)], fieldbackground=[('', BG)],
          foreground=[('', FG)], selectbackground=[('', BG)], selectforeground=[('', FG)],
          bordercolor=outline, lightcolor=outline, darkcolor=outline)
    s.configure('TEntry', fieldbackground=BG3, background=BG3, foreground=FG, insertcolor=SPIRO_G, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, font=UI_FONT)
    s.configure('TSpinbox', fieldbackground=BG3, background=BG3, foreground=FG, arrowcolor=SPIRO_G, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, font=UI_FONT)
    for control in ('TEntry', 'TSpinbox'):
        s.map(control, background=[('', BG3)], fieldbackground=[('', BG3)],
              bordercolor=outline, lightcolor=outline, darkcolor=outline)
    s.configure('TProgressbar', troughcolor=BG3, background=SPIRO_G, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    s.configure('TScale', background=BG, troughcolor=BG3)

    # Dark, low-contrast structural lines across the whole GUI
    s.configure('TSeparator', background=BORDER, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    s.configure('TPanedwindow', background=BORDER, borderwidth=0, relief='flat', sashrelief='flat')
    s.configure('Sash', background=BORDER)

    # Notebook/tab borders. In the clam theme these must be set explicitly,
    # otherwise bright system highlight lines can remain around tabs.
    s.configure('TNotebook', background=BG, borderwidth=0, tabmargins=[0, 0, 0, 0], bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    root._notebook_font = tkfont.Font(root, family=FONT_NAME, size=HEADER_FONT_SIZE)
    s.configure('TNotebook.Tab', background=BG2, foreground=FG, padding=[14, 7], font=root._notebook_font,
                borderwidth=1, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    s.map('TNotebook.Tab', background=[('selected', BG)], foreground=[('selected', SPIRO_G)],
          bordercolor=[('selected', BORDER)], lightcolor=[('selected', BORDER)], darkcolor=[('selected', BORDER)])

    s.configure('Treeview', background=BG2, foreground=FG, fieldbackground=BG2, rowheight=34,
                borderwidth=1, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, font=UI_FONT_SM)
    s.configure('Treeview.Heading', background=BG3, foreground=SPIRO_G, borderwidth=1,
                bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, font=UI_FONT_SM)

    # Some Tk/ttk widgets use the option database rather than ttk styles.
    root.option_add('*borderWidth', 0)
    root.option_add('*highlightThickness', 0)
    root.option_add('*insertBackground', SPIRO_G)

# Helper wrappers using new names
def _cv2pil(bgr): return cv2pil(bgr)
def _piltk(pil):  return piltk(pil)
def _fit(pil,w,h): return fit_image(pil,w,h)


def _plate_interior(shape):
    """Fixed plate inset in preview pixels, independent of frame and warp."""
    h, w = shape[:2]
    return slice(round(h * 0.085), round(h * 0.86)), slice(round(w * 0.17), round(w * 0.80))

def _preview_geometry(image, canvas, zoom, pan, interior):
    h, w = image.shape[:2]
    rows, cols = _plate_interior(image.shape) if interior else (slice(0, h), slice(0, w))
    cropped = image[rows, cols]
    if not cropped.size:
        rows, cols, cropped = slice(0, h), slice(0, w), image
    h, w = cropped.shape[:2]
    cw, ch = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
    scale = min(cw / w, ch / h) * zoom
    px, py = max(0, min(pan[0], w - cw / scale)), max(0, min(pan[1], h - ch / scale))
    width, height = min(cw, max(1, round(w * scale))), min(ch, max(1, round(h * scale)))
    pad = ((cw - width) // 2, (ch - height) // 2)
    crop = (px * scale, py * scale)
    matrix = np.float32([[scale, 0, -crop[0]], [0, scale, -crop[1]]])
    visible = cv2.warpAffine(cropped, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return cv2pil(visible), scale, pad, crop, (px, py), (rows, cols)


def _preview_zoom(event, canvas, zoom, scale, pad, crop, size):
    delta = getattr(event, 'delta', 0) or (120 if getattr(event, 'num', 0) == 4 else -120)
    updated = max(1.0, min(20.0, zoom * (1.25 if delta > 0 else .8)))
    if updated == zoom:
        return None
    x, y = event.x, event.y
    if not (pad[0] <= x < pad[0] + size[0] and pad[1] <= y < pad[1] + size[1]):
        x, y = canvas.winfo_width() / 2, canvas.winfo_height() / 2
    new_scale = scale * updated / zoom
    pan = ((x - pad[0] + crop[0]) / scale - x / new_scale,
           (y - pad[1] + crop[1]) / scale - y / new_scale)
    return updated, pan


ROI_PALETTE = ['#e74c3c','#3498db','#2ecc71','#f39c12',
               '#9b59b6','#1abc9c','#e67e22','#34495e',
               '#e91e63','#00bcd4']
GROWTH_SEED_COLOR = '#efa343'
GROWTH_ROOT_COLOR = '#60c7ee'
GROWTH_SHOOT_COLOR = '#ff5b69'
GROWTH_CHART_VIEWS = {
    'Root length': 'root_length_cm',
    'Lateral root length': 'lateral_root_length_cm',
    'Adventitious root length': 'adventitious_root_length_cm',
    'Total root length': 'total_root_length_cm',
    'Shoot area': 'shoot_area_um2',
}
CHANGE_CHART_VIEWS = {f'{name} change': metric for name, metric in GROWTH_CHART_VIEWS.items()}
SEED_TABLE_VIEW = 'Seed table'
SEEDLING_TABLE_VIEW = 'Seedling table'


def _hex_bgr(h):
    h = h.lstrip('#')
    return (int(h[4:6],16), int(h[2:4],16), int(h[0:2],16))


# ══════════════════════════════════════════════════════════════════════
class SpiroApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title('SPIRO Arabidopsis Analyzer v6')
        # PNG export of boring logo v2 no text.svg for Tk's window icons.
        with Image.open(Path(__file__).with_name('spiro_icon.png')) as icon:
            sizes = (128, 96, 64, 48, 40, 32, 24, 20, 16)
            self.iconphoto(True, *(piltk(icon.resize((size, size), Image.LANCZOS)) for size in sizes))
        self.geometry('1440x900')
        self.configure(bg=BG)
        self.resizable(True, True)
        apply_global_style(self)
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

        # Per-plate ROI lists  {plate_id: [{id,name,rect,color}]}
        self.plate_rois    = {}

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
        self._roi_plate     = None
        self._roi_frame_idx = 0
        self._roi_draw_start= None
        self._roi_drag_end  = None
        self._roi_scale     = (1.0, 1.0)
        self._roi_origin    = (0, 0)
        self._roi_list      = []   # current plate ROIs being edited
        self._next_roi_id   = 1
        self._track_job = None
        self._track_ranges = {}
        self._track_settings = {}
        self._track_range_plate = None
        self._seed_idx      = 0
        self._seed_playing  = False
        self._germ_chart_cache = {}
        self._growth_rows = {}
        self._growth_masks = {}
        self._growth_roi_overrides = {}
        self._growth_ranges = {}
        self._growth_range_plate = None
        self._growth_job = None
        self._growth_idx = 0
        self._growth_playing = False
        self._growth_chart_cache = {}
        # Growth change assay (Tab 6): independent of germination tracking.
        self._change_rows = {}
        self._change_masks = {}
        self._change_signature = {}
        self._change_seeds = {}
        self._change_roi_overrides = {}
        self._change_ranges = {}
        self._change_range_plate = None
        self._change_treatment = {}
        self._change_job = None
        self._change_idx = 0
        self._change_playing = False
        self._change_chart_cache = {}
        self._assay_save_jobs = {}
        self._assay_save_queue = {}
        self._closing = False

        # Session autosave state
        self._session_loaded_path = None
        self._session_latest_path = None
        self._loading_experiment = False
        self._scale_request = None

        self._build_ui()


    # ══════════════════════════════════════════════════════════════════
    # UI
    # ══════════════════════════════════════════════════════════════════
    def _build_ui(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill='both', expand=True, padx=4, pady=4)

        self._build_tab1()
        self._build_tab2()
        self._build_tab3()
        self._build_tab4()
        self._build_tab6()
        self._build_change_tab()
        self._set_workflow_tabs_enabled(False)

        self.nb.bind('<<NotebookTabChanged>>', self._on_tab_change)
        self.protocol('WM_DELETE_WINDOW', self._on_window_close)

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
        bar = ttk.Progressbar(footer, mode='determinate', length=192,
                              style='Grey.Horizontal.TProgressbar')
        bar.pack(side='right')
        ttk.Label(footer, textvariable=text, font=UI_FONT_SM, foreground=GREEN).pack(
            side='right', padx=(12, 8))
        return footer, bar

    def _step_panel(self, parent, title, pady=(0, 10), spread=False):
        """Highlighted sidebar card with a heading, as used for the workflow steps.

        With spread=True the cards are gridded like Tab 1: flexible gaps between
        consecutive cards share the free height, so the steps stand apart.
        """
        panel = ttk.Frame(parent, style='Card.TFrame', padding=(14, 10))
        if spread:
            row = 2 * getattr(parent, '_step_count', 0)
            parent._step_count = row // 2 + 1
            parent.columnconfigure(0, weight=1)
            if row:
                parent.rowconfigure(row - 1, minsize=18, weight=1)
            panel.grid(row=row, column=0, sticky='ew')
        else:
            panel.pack(fill='x', pady=pady)
        ttk.Label(panel, text=title, style='SidebarHeading.TLabel').pack(anchor='w', pady=(0, 8))
        return panel

    def _plate_picker(self, parent, plate_var, on_select):
        row = ttk.Frame(parent, style='Panel.TFrame')
        row.pack(fill='x')
        ttk.Label(row, text='Plate #', style='Panel.TLabel').pack(side='left')
        selector = PlateSelector(row, plate_var, on_select)
        selector.pack(side='left', padx=8)
        return selector

    # ══════════════════════════════════════════════════════════════════
    # TAB 1 — LOAD & SCALE
    # ══════════════════════════════════════════════════════════════════
    def _build_tab1(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text='  1. Load & Scale  ')

        self._load_var = tk.StringVar()
        footer, self._load_prog = self._progress_footer(tab, self._load_var)
        self._px_var = tk.StringVar(value='—')
        ttk.Label(footer, text='Scale', font=UI_FONT_SM).pack(side='left', padx=(0, 10))
        ttk.Label(footer, textvariable=self._px_var, foreground=YELLOW).pack(side='left')
        ttk.Label(footer, text='px/cm', font=UI_FONT_SM).pack(side='left', padx=5)

        pane = ttk.PanedWindow(tab, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=(4, 0))

        # Main image viewer — added to the pane after the sidebar, so it appears on the RIGHT.
        lf = ttk.Frame(pane)  # no padding - image fills fully
        ttk.Label(lf, text='Scroll to zoom, drag background to pan, adjust the drawn line to match 1 cm scale bar on the photo',
                  foreground=ACCENT, font=UI_FONT_SM, anchor='center', justify='center'
                  ).pack(side='top', fill='x', padx=12, pady=(14, 8))
        self._scale_canvas = tk.Canvas(lf, bg=BG, cursor='crosshair',
                                        highlightthickness=0)
        self._scale_canvas.pack(fill='both', expand=True)
        self._scale_canvas.bind('<Configure>',       lambda e: self._scale_redraw())
        self._scale_canvas.bind('<ButtonPress-1>',   self._scale_press)
        self._scale_canvas.bind('<B1-Motion>',        self._scale_drag)
        self._scale_canvas.bind('<ButtonRelease-1>',  self._scale_release)
        # Right/middle mouse drag also pans, useful when the scale bar is selected.
        self._scale_canvas.bind('<ButtonPress-2>',   self._scale_pan_press)
        self._scale_canvas.bind('<B2-Motion>',        self._scale_pan_drag)
        self._scale_canvas.bind('<ButtonRelease-2>',  self._scale_release)
        self._scale_canvas.bind('<ButtonPress-3>',   self._scale_pan_press)
        self._scale_canvas.bind('<B3-Motion>',        self._scale_pan_drag)
        self._scale_canvas.bind('<ButtonRelease-3>',  self._scale_release)
        self._scale_canvas.bind('<MouseWheel>',       self._scale_scroll)
        self._scale_canvas.bind('<Button-4>',         self._scale_scroll)
        self._scale_canvas.bind('<Button-5>',         self._scale_scroll)
        self._scale_img_tk  = None
        self._scale_sf      = 1.0
        self._drag_handle   = None   # 'p1' or 'p2'
        self._scale_zoom    = 1.0
        self._scale_pan     = [0.0, 0.0]
        self._scale_off     = (0, 0)

        sidebar = ttk.Frame(pane, padding=(14, 12))
        pane.add(sidebar, weight=0)
        pane.add(lf, weight=1)
        sidebar.columnconfigure(0, weight=1)
        for row in (1, 3):
            sidebar.rowconfigure(row, minsize=10, weight=1)

        def section(title, row):
            panel = ttk.Frame(sidebar, style='Card.TFrame', padding=(14, 10))
            panel.grid(row=row, column=0, sticky='ew')
            ttk.Label(panel, text=title, style='SidebarHeading.TLabel').pack(
                anchor='w', pady=(0, 8))
            return panel

        opening = section('Open data', 0)
        RoundedButton(opening, text='Open experiment', primary=True, bg=PANEL,
                      command=self._open_folder).pack(fill='x', pady=(0, 7))
        RoundedButton(opening, text='Load session', bg=PANEL,
                      command=self._load_session).pack(fill='x')

        overview = section('Experiment information', 2)
        self._exp_var = tk.StringVar(value='No experiment loaded')
        ttk.Label(overview, textvariable=self._exp_var, style='Sidebar.TLabel',
                  foreground=ACCENT, wraplength=265).pack(fill='x', pady=(0, 8))
        cols = ('Plate','Total','Day','Night')
        self._plate_tree = ttk.Treeview(overview, columns=cols, show='headings', height=5)
        for c,w in [('Plate',70),('Total',50),('Day',50),('Night',55)]:
            self._plate_tree.heading(c,text=c)
            self._plate_tree.column(c,width=w,anchor='center')
        self._plate_tree.pack(fill='x')

        calibration = section('Scale calibration', 4)
        RoundedButton(calibration, text='Autodetect scale bar', bg=PANEL,
                      command=self._auto_scale).pack(fill='x', pady=(0, 10))
        ttk.Label(calibration, text='Override (px/cm)', style='Sidebar.TLabel').pack(anchor='w')
        manual = ttk.Frame(calibration, style='Panel.TFrame')
        manual.pack(fill='x')
        self._manual_px = tk.StringVar()
        entry = ttk.Entry(manual, textvariable=self._manual_px, width=12)
        entry.pack(side='left', fill='x', expand=True, padx=(0, 8), ipady=5)
        entry.bind('<Return>', lambda _event: self._apply_manual_px())
        RoundedButton(manual, text='Apply', bg=PANEL, command=self._apply_manual_px).pack(side='left')
        self._scale_status = tk.StringVar()
        ttk.Label(calibration, textvariable=self._scale_status, wraplength=265,
                  style='Sidebar.TLabel').pack(anchor='w', pady=(8, 0))


    # ── Scale canvas helpers ──────────────────────────────────────────
    def _scale_redraw(self):
        c = self._scale_canvas
        if self._first_day_img is None: return
        cw = max(1, c.winfo_width()); ch = max(1, c.winfo_height())
        if cw < 10 or ch < 10:
            self.after(50, self._scale_redraw); return
        H, W  = self._first_day_img.shape[:2]
        zoom  = getattr(self, '_scale_zoom', 1.0)
        pan   = getattr(self, '_scale_pan',  [0.0, 0.0])

        # Base: fit whole image in canvas (letterboxed)
        base_sf = min(cw/W, ch/H)
        sf      = base_sf * zoom

        # Rendered image size
        nw = max(1, round(W * sf))
        nh = max(1, round(H * sf))

        # Pan offset in full-res pixels, clamped
        pan_x_px = max(0, min(pan[0], max(0, W - cw/sf)))
        pan_y_px = max(0, min(pan[1], max(0, H - ch/sf)))
        self._scale_pan[:] = [pan_x_px, pan_y_px]

        # Pixel offset in rendered image
        ox = int(pan_x_px * sf); oy = int(pan_y_px * sf)
        ox = max(0, min(ox, max(0, nw-cw)))
        oy = max(0, min(oy, max(0, nh-ch)))

        # Crop rendered image to canvas size
        disp = cv2.resize(self._first_day_img, (nw, nh),
                           interpolation=cv2.INTER_AREA)
        crop_h = min(ch, nh-oy); crop_w = min(cw, nw-ox)
        crop   = disp[oy:oy+crop_h, ox:ox+crop_w]

        # Center axes that fit, and include the padding in the same transform
        # used by the handles, mouse hit tests and zoom.
        pad_x, pad_y = (cw - crop_w) // 2, (ch - crop_h) // 2
        offset_x, offset_y = ox - pad_x, oy - pad_y
        self._scale_sf = sf
        self._scale_off = (offset_x, offset_y)

        # Draw handles on PIL image
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        # Pad to canvas size if image smaller
        if pil.width < cw or pil.height < ch:
            bg = Image.new('RGB', (cw, ch), BG)
            bg.paste(pil, (pad_x, pad_y))
            pil = bg
        draw = ImageDraw.Draw(pil)

        if self._scale_p1 and self._scale_p2:
            # Full-res → canvas
            def fc(fx, fy):
                return int(fx * sf) - offset_x, int(fy * sf) - offset_y
            x1c,y1c = fc(*self._scale_p1)
            x2c,y2c = fc(*self._scale_p2)
            # Only draw if handles are on-screen (within crop)
            draw.line([(x1c,y1c),(x2c,y2c)], fill=YELLOW, width=3)
            for xc,yc in [(x1c,y1c),(x2c,y2c)]:
                draw.ellipse([xc-9,yc-9,xc+9,yc+9],
                             fill=YELLOW, outline=BORDER, width=2)
                draw.line([(xc,max(0,yc-18)),(xc,min(ch-1,yc+18))],
                          fill=YELLOW, width=2)
            px = px_per_cm_from_points(self._scale_p1, self._scale_p2)
            if self.px_per_cm > 0 and abs(px - self.px_per_cm) < 0.1:
                draw.text(((x1c+x2c)//2-30, max(0,min(y1c,y2c)-24)),
                          f'1 cm = {px:.1f} px', fill=YELLOW)
        self._scale_img_tk = _piltk(pil)
        c.delete('all')
        c.create_image(0, 0, anchor='nw', image=self._scale_img_tk)

    def _canvas_to_full(self, cx, cy):
        """Convert canvas pixels → full-res pixels."""
        ox, oy = getattr(self, '_scale_off', (0, 0))
        sf     = getattr(self, '_scale_sf', 1.0)
        if sf < 1e-6: sf = 1e-6
        return (cx + ox) / sf, (cy + oy) / sf

    def _scale_press(self, event):
        """Detect scale-bar handle/body, otherwise start panning."""
        if self._first_day_img is None: return
        ix, iy = self._canvas_to_full(event.x, event.y)
        self._drag_handle = None
        self._last_pan_xy = (event.x, event.y)
        if self._scale_p1 and self._scale_p2:
            sf = getattr(self, '_scale_sf', 1.0)
            ox, oy = getattr(self, '_scale_off', (0, 0))
            x1c = self._scale_p1[0] * sf - ox
            x2c = self._scale_p2[0] * sf - ox
            yc  = self._scale_p1[1] * sf - oy
            lo, hi = sorted((x1c, x2c))
            HANDLE_PX = 22
            # Handles require both x and y proximity, so a vertical click elsewhere does not steal the drag.
            if abs(event.x - x1c) < HANDLE_PX and abs(event.y - yc) < HANDLE_PX:
                self._drag_handle = 'p1'
            elif abs(event.x - x2c) < HANDLE_PX and abs(event.y - yc) < HANDLE_PX:
                self._drag_handle = 'p2'
            elif lo - HANDLE_PX <= event.x <= hi + HANDLE_PX and abs(event.y - yc) < HANDLE_PX:
                self._drag_handle = 'body'
                self._drag_body_y0 = iy
            else:
                self._drag_handle = 'pan'
        else:
            self._drag_handle = 'pan'

    def _scale_pan_press(self, event):
        if self._first_day_img is None: return
        self._drag_handle = 'pan'
        self._last_pan_xy = (event.x, event.y)

    def _scale_pan_drag(self, event):
        if self._first_day_img is None: return
        last_x, last_y = getattr(self, '_last_pan_xy', (event.x, event.y))
        sf = max(getattr(self, '_scale_sf', 1.0), 1e-6)
        self._scale_pan[0] -= (event.x - last_x) / sf
        self._scale_pan[1] -= (event.y - last_y) / sf
        self._last_pan_xy = (event.x, event.y)
        self._scale_redraw()

    def _scale_drag(self, event):
        if self._drag_handle is None: return
        if self._drag_handle == 'pan':
            self._scale_pan_drag(event)
            return
        ix, iy = self._canvas_to_full(event.x, event.y)
        H, W = self._first_day_img.shape[:2]
        locked_y = self._scale_p1[1] if self._scale_p1 else iy
        locked_y = max(0, min(H - 1, locked_y))
        ix = max(0, min(W - 1, ix))
        if self._drag_handle == 'p1':
            self._scale_p1 = (ix, locked_y)
            self._scale_p2 = (self._scale_p2[0], locked_y)
        elif self._drag_handle == 'p2':
            self._scale_p2 = (ix, locked_y)
            self._scale_p1 = (self._scale_p1[0], locked_y)
        elif self._drag_handle == 'body':
            dy = iy - getattr(self, '_drag_body_y0', iy)
            new_y = max(0, min(H - 1, int(locked_y + dy)))
            self._scale_p1 = (self._scale_p1[0], new_y)
            self._scale_p2 = (self._scale_p2[0], new_y)
            self._drag_body_y0 = iy
        self._update_scale_from_handles()
        self._scale_status.set('Scale adjusted')
        self._scale_redraw()

    def _scale_release(self, event):
        self._drag_handle = None

    def _scale_scroll(self, event):
        if self._first_day_img is None: return
        d = event.delta if hasattr(event,'delta') else(-120 if event.num==5 else 120)
        fac = 1.25 if d>0 else 1/1.25
        old = getattr(self,'_scale_zoom',1.0)
        new_z = max(1.0, min(20.0, old*fac))
        if new_z==old: return
        fx,fy = self._canvas_to_full(event.x, event.y)
        self._scale_zoom = new_z
        H,W = self._first_day_img.shape[:2]
        cw  = max(1,self._scale_canvas.winfo_width())
        ch  = max(1,self._scale_canvas.winfo_height())
        base = min(cw/W, ch/H)
        sf   = base * new_z
        self._scale_pan[0] = fx - event.x/sf
        self._scale_pan[1] = fy - event.y/sf
        self._scale_redraw()

    def _update_scale_from_handles(self):
        if self._scale_p1 and self._scale_p2:
            self._scale_request = None
            px = px_per_cm_from_points(self._scale_p1, self._scale_p2)
            if self.px_per_cm != px:
                self._invalidate_growth()
                self._invalidate_change()
            self.px_per_cm = px
            self._px_var.set(f'{px:.1f}')
            self._manual_px.set(f'{px:.1f}')
            if self.experiment:
                self.experiment.px_per_cm = px
                self.experiment.scale_p1  = self._scale_p1
                self.experiment.scale_p2  = self._scale_p2
                self._autosave_session()


    def _open_folder(self):
        if self._loading_experiment or self._assay_inputs_locked():
            return
        folder = filedialog.askdirectory(title='Select SPIRO experiment folder')
        if not folder: return
        self._begin_experiment_load()
        threading.Thread(target=self._load_worker,
                         args=(folder,), daemon=True).start()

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

    def _on_exp_loaded(self):
        exp    = self.experiment
        counts = count_frames(exp)
        plates = sorted(exp.plates.keys())
        self._first_day_img = None
        self._scale_request = None
        self._scale_canvas.delete('all')
        self._scale_status.set('')
        self._manual_px.set(f'{self.px_per_cm:.1f}' if self.px_per_cm else '')
        self._px_var.set(f'{self.px_per_cm:.1f}' if self.px_per_cm else '—')
        self.drift_results.clear()
        self._drift_references.clear()
        self._use_drift_by_plate.clear()
        self._drift_job = None
        self._track_job = None
        self._track_ranges.clear()
        self._track_settings.clear()
        self._track_range_plate = None
        self._persist_var.set(DEFAULT_PERSIST_N)
        self._perim_var.set(DEFAULT_PERIM_THRESH)
        self._growth_job = None
        self._growth_rows.clear()
        self._growth_masks.clear()
        self._growth_roi_overrides.clear()
        self._growth_ranges.clear()
        self._growth_range_plate = None
        self._growth_roi_drag = None
        self._growth_chart_cache.clear()
        self._growth_plate_var.set('')
        self._growth_idx = 0
        self._growth_playing = False
        self._growth_play_btn.configure(text='▶')
        self._growth_finfo.set('')
        self._growth_view.set('Plate preview')
        self._refresh_growth_progress()
        self._assay_save_queue.clear()
        self._growth_save_info.set('')
        self._germ_save_info.set('')
        self._change_job = None
        for state in (self._change_rows, self._change_masks, self._change_signature, self._change_seeds,
                      self._change_roi_overrides, self._change_ranges,
                      self._change_treatment, self._change_chart_cache):
            state.clear()
        self._change_range_plate = None
        self._change_roi_drag = None
        self._change_adjust_var.set(False)
        self._change_plate_var.set('')
        self._change_idx = 0
        self._change_playing = False
        self._change_play_btn.configure(text='▶')
        self._change_view.set('Plate preview')
        self._change_save_info.set('')
        self._refresh_change_progress()
        self._drift_progress['value'] = 0
        self._drift_progress_text.set('')
        self._drift_notice.set('')
        self._save_drift_tiff.set(False)
        self.plate_meas.clear()
        self.plate_germ.clear()
        self._roi_plate = None
        self._roi_list = []
        self._roi_img_cur = None
        self._roi_plate_var.set('')
        self._roi_finfo.set('')
        self._roi_refresh_tree()
        self._seed_plate_var.set('')
        self._seed_idx = 0
        self._seed_slider.set(0)
        self._seed_zoom = 1.0
        self._seed_pan = (0.0, 0.0)
        self._seed_finfo.set('')
        self._seed_action_status.set('')
        self._seed_playing = False
        self._seed_play_btn.configure(text='▶')
        self._germ_view.set('Plate preview')
        self._track_progress['value'] = 0
        self._track_progress_text.set('')
        self._clear_germ_charts()
        self._drift_set_running(False)
        self._drift_plate_combo.set_plates(plates)
        self._drift_plate_var.set(plates[0])
        self._drift_load_plate()
        for item in self._plate_tree.get_children(): self._plate_tree.delete(item)
        for pid in plates:
            t,d,n = counts[pid]
            self._plate_tree.insert('','end',iid=pid,values=(pid,t,d,n))
        self._exp_var.set(exp.name)
        # A daylight view avoids strong green reflections on the holder.
        frames = [f for pid in plates for f in exp.plates[pid].frames]
        first = next((f for f in frames if f.mode == 'day'), frames[0] if frames else None)
        if first is None:
            return

        def display_scale_image(img):
            if self.experiment is not exp:
                return
            if img is None:
                self._scale_status.set('The scale preview image could not be read.')
                return
            self._first_day_img = img
            self._scale_mode = first.mode
            self._scale_zoom = 1.0
            self._scale_pan = [0.0, 0.0]
            self._scale_redraw()
            if not self.px_per_cm:
                self._auto_scale()

        def worker():
            try:
                img = load_full(first.path)
            except FileNotFoundError:
                img = None
            self.after(0, display_scale_image, img)

        threading.Thread(target=worker, daemon=True).start()

    def _auto_scale(self):
        if self._first_day_img is None:
            messagebox.showinfo('No image','Load an experiment first.'); return
        request = self._scale_request = object()
        img = self._first_day_img
        mode = self._scale_mode
        self._scale_status.set('Finding the 1 cm bracket…')

        def finish(result):
            if self._scale_request is request:
                self._on_scale_detected(result)

        def worker():
            self.after(0, finish, detect_scale_bar(img, mode))
        threading.Thread(target=worker, daemon=True).start()

    def _on_scale_detected(self, result):
        self._scale_request = None
        if result['confidence'] >= 0.4:
            self._scale_p1, self._scale_p2 = result['p1'], result['p2']
            self._update_scale_from_handles()
            self._scale_status.set('Scale bar detected')
        else:
            if not self.px_per_cm:
                self._scale_p1, self._scale_p2 = result['p1'], result['p2']
            self._scale_status.set('Check the 1 cm bracket and adjust the handles or enter a scale.')
        self._scale_redraw()

    def _apply_manual_px(self):
        if self._assay_inputs_locked():
            return
        try:
            px = float(self._manual_px.get())
            if not np.isfinite(px) or px <= 0: raise ValueError
        except ValueError:
            messagebox.showerror('Invalid','Enter a positive number.'); return
        if self.px_per_cm != px:
            self._invalidate_growth()
            self._invalidate_change()
        self.px_per_cm = px
        self._scale_request = None
        self._px_var.set(f'{px:.1f}')
        self._scale_status.set('Manual scale applied')
        self._scale_redraw()
        if self.experiment:
            self.experiment.px_per_cm = px
            self._autosave_session()

    def _confirm_scale(self):
        if not self.experiment or self.px_per_cm <= 0:
            messagebox.showwarning('Not set','Detect or enter scale first.'); return
        messagebox.showinfo('Confirmed',
            f'Scale locked: {self.px_per_cm:.1f} px/cm\n'
            f'(1 px = {1/self.px_per_cm*10:.3f} mm)\nProceed to Tab 2.')
        self._scale_status.set(f'Scale confirmed: {self.px_per_cm:.1f} px/cm')

    def _update_load_prog(self, pct):
        self._load_prog['value'] = pct

    # ══════════════════════════════════════════════════════════════════
    # TAB 2 — DRIFT CORRECTION
    # ══════════════════════════════════════════════════════════════════
    def _build_playback(self, row, toggle, slide, *, frame_number=None, frame_entry=None,
                        frame_width=210, speed_width=65):
        play = RoundedButton(row, text='▶', width=3, command=toggle)
        play.pack(side='left')
        ttk.Label(row, text='Frame').pack(side='left', padx=(9, 0))
        frame = SpiroSlider(row, from_=0, to=1, length=frame_width, command=slide)
        frame.pack(side='left', padx=4)
        if frame_entry is not None:
            frame_entry.pack(side='left')
        elif frame_number is not None:
            ttk.Label(row, textvariable=frame_number, width=5, anchor='w').pack(side='left')
        ttk.Label(row, text='Speed').pack(side='left', padx=(8, 0))
        speed = tk.IntVar(value=5)
        SpiroSlider(row, from_=1, to=10, variable=speed, length=speed_width).pack(side='left', padx=4)
        return play, frame, speed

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

    def _build_tab2(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text='  2. Drift Correction  ')

        settings = ttk.Frame(tab, style='Card.TFrame', padding=(14, 10))
        settings.pack(fill='x', padx=12, pady=(10, 6))
        ttk.Label(settings, text='Drift correction settings', style='SidebarHeading.TLabel').pack(
            anchor='w', pady=(0, 8))
        tb = ttk.Frame(settings, style='Panel.TFrame')
        tb.pack(fill='x')
        ttk.Label(tb, text='Reference', style='Panel.TLabel').pack(side='left', padx=(0, 5))
        self._drift_ref_combo = ttk.Combobox(tb, state='readonly', width=19, font=UI_FONT)
        self._drift_ref_combo.pack(side='left', padx=(0, 14))
        self._drift_ref_combo.bind('<<ComboboxSelected>>', self._drift_select_reference)
        self._drift_run_btn = RoundedButton(
            tb, text='Run drift correction', primary=True, bg=PANEL, command=self._run_drift)
        self._drift_run_btn.pack(side='left')

        options = ttk.Frame(settings, style='Panel.TFrame')
        options.pack(fill='x', pady=(8, 0))
        self._use_drift = tk.BooleanVar(value=True)
        self._use_drift_btn = ttk.Checkbutton(
            options, text='Use drift-corrected data for analysis', variable=self._use_drift,
            command=self._change_analysis_source, style='Panel.TCheckbutton')
        self._use_drift_btn.pack(side='left')
        self._save_drift_tiff = tk.BooleanVar(value=False)
        self._save_drift_tiff_btn = ttk.Checkbutton(
            options, text='Save corrected TIFF stacks', variable=self._save_drift_tiff,
            style='Panel.TCheckbutton')
        self._save_drift_tiff_btn.pack(side='left', padx=(14, 0))

        self._drift_progress_text = tk.StringVar()
        footer, self._drift_progress = self._progress_footer(tab, self._drift_progress_text)
        self._drift_info = tk.StringVar(value='Load an experiment first.')
        self._drift_notice = tk.StringVar()
        ttk.Label(footer, textvariable=self._drift_info, font=UI_FONT_SM).pack(side='left')
        ttk.Label(footer, textvariable=self._drift_notice, font=UI_FONT_SM).pack(side='left', padx=8)

        preview = ttk.Frame(tab, padding=(8, 2))
        preview.pack(fill='both', expand=True)
        ttk.Label(preview, text='Scroll up to zoom in, down to zoom out. Drag to pan both previews.',
                  foreground=ACCENT, font=UI_FONT_SM).pack(anchor='center', pady=(0, 4))
        cv_row = ttk.Frame(preview)
        cv_row.pack(anchor='center', pady=(0, 4))
        self._drift_frame_number = tk.StringVar(value='—')
        self._drift_play_btn, self._drift_slider, self._drift_speed = self._build_playback(
            cv_row, self._drift_toggle_play, self._on_drift_slide, frame_number=self._drift_frame_number)
        self._drift_interior = tk.BooleanVar(value=False)
        ttk.Checkbutton(cv_row, text='Show plate interior only', variable=self._drift_interior,
                        command=self._drift_reset_zoom).pack(side='left', padx=8)
        ttk.Label(cv_row, text='Select plate #').pack(side='left', padx=(8, 4))
        self._drift_plate_var = tk.StringVar()
        self._drift_plate_combo = PlateSelector(cv_row, self._drift_plate_var, self._drift_load_plate)
        self._drift_plate_combo.pack(side='left')

        cf = ttk.Frame(preview)
        cf.pack(fill='both', expand=True)
        self._drift_zoom = 1.0
        self._drift_pan = (0.0, 0.0)
        self._drift_viewports = {}
        self._drift_drag_start = None
        for column, title in enumerate(('Original', 'Drift-corrected')):
            ttk.Label(cf, text=title, foreground=GREEN, font=UI_FONT_BOLD).grid(
                row=0, column=column, pady=(0, 4))
        self._drift_orig_c = tk.Canvas(cf,bg=BG,highlightthickness=0)
        self._drift_reg_c  = tk.Canvas(cf,bg=BG,highlightthickness=0)
        self._drift_orig_c.grid(row=1, column=0, sticky='nsew', padx=2)
        self._drift_reg_c.grid(row=1, column=1, sticky='nsew', padx=2)
        cf.rowconfigure(1, weight=1)
        cf.columnconfigure((0, 1), weight=1, uniform='drift_preview')
        for canvas in (self._drift_orig_c, self._drift_reg_c):
            canvas.bind('<Configure>', lambda _event: self._drift_render())
            for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
                canvas.bind(event, self._drift_scroll)
            canvas.bind('<ButtonPress-1>', self._drift_pan_start)
            canvas.bind('<B1-Motion>', self._drift_pan_drag)
            canvas.bind('<ButtonRelease-1>', lambda _event: setattr(self, '_drift_drag_start', None))

    def _drift_load_plate(self):
        pid = self._drift_plate_var.get()
        plate = self.experiment.plates.get(pid) if self.experiment else None
        self._drift_frames = plate.frames if plate else []
        self._use_drift.set(self._use_drift_by_plate.get(pid, True))
        self._drift_notice.set('')
        ref_choices = ['First usable frame']
        ref_choices.extend(f'Frame {i} · {f.mode}' for i, f in enumerate(self._drift_frames, 1))
        self._drift_ref_combo.configure(values=ref_choices)
        self._drift_ref_combo.current(self._drift_references.get(pid, -1) + 1)
        self._drift_idx = 0
        self._drift_slider.configure(to=max(0, len(self._drift_frames) - 1))
        self._drift_slider.set(0)
        self._drift_reset_zoom()

    def _drift_select_reference(self, _event):
        pid = self._drift_plate_var.get()
        idx = self._drift_ref_combo.current() - 1
        if idx >= 0:
            self._drift_references[pid] = idx
            self._drift_slider.set(idx)
            self._on_drift_slide(idx)
        else:
            self._drift_references.pop(pid, None)
        self._drift_notice.set('Run drift correction to apply the selected reference.')

    def _drift_set_running(self, running):
        analyzing = self._assay_inputs_locked()
        self._drift_run_btn.configure(
            text='Correcting drift…' if running else 'Run drift correction',
            command=None if running or analyzing else self._run_drift)
        self._drift_ref_combo.configure(state='disabled' if running else 'readonly')
        self._use_drift_btn.configure(state='disabled' if analyzing else 'normal')
        self._save_drift_tiff_btn.configure(state='disabled' if running else 'normal')

    def _analysis_drift(self, pid):
        result = self.drift_results.get(pid) if self._use_drift_by_plate.get(pid, True) else None
        return result if result is not None and result.reference_idx is not None else None

    def _analysis_image(self, frame, result, *, full=False):
        """Load the image in the same coordinate system used by the analysis."""
        idx = frame.frame_idx
        status = result.frame_status[idx] if result is not None else None
        if status not in (None, 'Reference', 'Registered'):
            return None
        if full:
            image = load_full(frame.path)
        else:
            image = self.display_cache.get(frame.path)
            if image is None:
                image = load_display(frame.path)
        if status == 'Registered':
            warp = result.get_warp(idx)
            image = apply_warp(image, warp if full else scale_warp(warp, DISPLAY_SCALE))
        return image

    def _change_analysis_source(self):
        pid = self._drift_plate_var.get()
        if not self.experiment or pid not in self.experiment.plates:
            return
        previous = self._analysis_drift(pid)
        enabled = self._use_drift.get()
        self._use_drift_by_plate[pid] = enabled
        current = self._analysis_drift(pid)
        message = ''
        if previous is not current:
            if not self._update_analysis_coordinates(pid, previous, current):
                message = 'Review ROI and seed positions.'
            self._refresh_analysis([pid])
            if self.plate_seeds.get(pid):
                message = f'{message} Rerun germination tracking for {pid}.'.strip()
        self._drift_notice.set(message)
        self._autosave_session()

    def _update_analysis_coordinates(self, pid, previous, current):
        """Keep seed centers and ROI boundaries tied to the same plate landmarks."""
        if previous is current:
            return True
        frames = self.experiment.plates[pid].frames
        if self._roi_plate == pid:
            self._roi_autosave(status=False)
        if not (self.plate_rois.get(pid) or self.plate_seeds.get(pid) or self._growth_roi_overrides.get(pid)
                or self._change_roi_overrides.get(pid) or self._change_seeds.get(pid)):
            return True
        first_day = next((f.frame_idx for f in frames if f.mode == 'day'), 0)
        prior_idx = previous.reference_idx if previous is not None else first_day
        next_idx = current.reference_idx if current is not None else first_day
        if prior_idx == next_idx:
            return True
        preferred = [prior_idx, next_idx] if previous is not None and current is not None else [first_day]
        for idx in dict.fromkeys([*preferred, prior_idx, next_idx, *range(len(frames))]):
            if all(result is None or result.frame_status[idx] in ('Reference', 'Registered')
                   for result in (previous, current)):
                break
        else:
            return False

        def image_warp(result):
            if result is None:
                return np.eye(3)
            warp = scale_warp(result.get_warp(idx), DISPLAY_SCALE)
            return warp if warp.shape == (3, 3) else np.vstack((warp, [0, 0, 1]))

        mapping = np.linalg.solve(image_warp(current), image_warp(previous))
        for roi in (*self.plate_rois.get(pid, []), *self._growth_roi_overrides.get(pid, []),
                    *self._change_roi_overrides.get(pid, [])):
            x, y, w, h = roi['rect']
            corners = roi.get('corners', ((x, y), (x+w, y), (x+w, y+h), (x, y+h)))
            points = cv2.perspectiveTransform(np.float64([corners]), mapping)[0]
            roi['corners'] = points.tolist()
            lo = np.floor(points.min(axis=0) + 1e-6).astype(int)
            hi = np.ceil(points.max(axis=0) - 1e-6).astype(int)
            roi['rect'] = (*map(int, lo), *map(int, hi - lo))
        for seed in (*self.plate_seeds.get(pid, []), *self._change_seeds.get(pid, [])):
            p = np.float64([[[seed['cx'], seed['cy']]]])
            seed['cx'], seed['cy'] = map(float, cv2.perspectiveTransform(p, mapping)[0, 0])
        if self._roi_plate == pid:
            self._roi_list = self._copy_rois(self.plate_rois[pid])
        return True

    def _refresh_analysis(self, plates):
        self._invalidate_growth(plates)
        self._invalidate_change(plates)
        for pid in plates:
            self.plate_meas.pop(pid, None)
            self.plate_germ.pop(pid, None)
            self._track_settings.pop(pid, None)
        if self._roi_plate in plates:
            self._roi_load_frame()
        if self._seed_plate_var.get() in plates:
            self._seed_render()
            self._refresh_germ_table()
        if plates:
            self._clear_germ_charts()
            self._refresh_track_progress()

    def _run_drift(self):
        if self._drift_job is not None or self._assay_inputs_locked():
            return
        exp = self.experiment
        if not exp:
            messagebox.showinfo('Not ready', 'Load an experiment first.')
            return
        plates = [(pid, plate) for pid, plate in sorted(exp.plates.items()) if plate.frames]
        if not plates:
            messagebox.showinfo('No frames', 'This experiment has no images.')
            return

        destination = self._results_dir() if self._save_drift_tiff.get() else None

        job = self._drift_job = object()
        self._drift_set_running(True)
        self._drift_progress['value'] = 0
        self._drift_notice.set('')
        total_frames = sum(len(plate.frames) for _, plate in plates)
        references = self._drift_references.copy()
        errors, review, retrack = [], [], []
        export_plates = []
        unavailable = 0

        def active():
            return self.experiment is exp and self._drift_job is job

        def update_progress(done_frames):
            if active():
                self._drift_progress['value'] = done_frames * (50 if destination else 100) / total_frames

        def finish_batch(export_folder=None, export_errors=()):
            if not active():
                return
            self._drift_job = None
            self._drift_set_running(False)
            self._drift_progress['value'] = 100
            self._drift_progress_text.set(
                'Drift-correction is complete' if not errors else 'Drift correction finished with errors')
            notes = []
            if unavailable:
                notes.append(f'{unavailable} frames could not be corrected.')
            if review:
                notes.append(f'Review ROI and seed positions for {", ".join(review)}.')
            if retrack:
                notes.append('Rerun germination tracking for the updated plates.')
            if export_folder is not None and len(export_errors) < len(export_plates):
                notes.append('TIFF stacks saved in results.')
            elif destination is not None and not export_plates:
                notes.append('No corrected frames available for TIFF export.')
            self._drift_notice.set(' '.join(notes))
            self._autosave_session()
            if errors:
                messagebox.showwarning('Drift correction', '\n'.join(errors))
            if export_errors:
                messagebox.showwarning('TIFF export', '\n'.join(export_errors))

        def update_export(pid, written, total):
            if active():
                self._drift_progress_text.set(f'Saving {pid} TIFF stack…')
                self._drift_progress['value'] = 50 + 50 * written / total

        def export():
            try:
                folder, failures = export_drift_stacks(
                    destination, export_plates,
                    lambda *args: self.after(0, update_export, *args))
            except Exception as exc:
                folder, failures = None, [str(exc)]
            self.after(0, finish_batch, folder, failures)

        def accept_result(pid, plate, result):
            nonlocal unavailable
            previous = self._analysis_drift(pid)
            self.drift_results[pid] = result
            plate.warps = result.warps
            current = self._analysis_drift(pid)
            if previous is not current:
                if not self._update_analysis_coordinates(pid, previous, current):
                    review.append(pid)
                self._refresh_analysis([pid])
                if self.plate_seeds.get(pid):
                    retrack.append(pid)
            registered = result.frame_status.count('Registered')
            unavailable += len(plate.frames) - registered - int(result.reference_idx is not None)
            plate.drift_ok = registered > 0
            if result.reference_idx is not None and destination is not None:
                export_plates.append((pid, plate.frames, result))
            if self._drift_plate_var.get() == pid:
                self._drift_render()

        def run_plate(index, done_frames):
            if not active():
                return
            if index == len(plates):
                if export_plates:
                    self._drift_progress_text.set('Saving corrected TIFF stacks…')
                    threading.Thread(target=export, daemon=True).start()
                else:
                    finish_batch()
                return
            pid, plate = plates[index]
            self._drift_progress_text.set(f'Correcting {pid} ({index + 1} of {len(plates)})…')

            def progress(i, n, _message):
                if i % 3 == 0 or i == n:
                    self.after(0, update_progress, done_frames + i - 1)

            def finish_plate(result=None, error=None):
                if not active():
                    return
                if error is None:
                    accept_result(pid, plate, result)
                else:
                    errors.append(f'{pid}: {error}')
                processed = done_frames + len(plate.frames)
                update_progress(processed)
                run_plate(index + 1, processed)

            compute_drift_async(
                plate.frames, self.display_cache, progress,
                done_cb=lambda result: self.after(0, finish_plate, result),
                error_cb=lambda error: self.after(0, finish_plate, None, error),
                reference_idx=references.get(pid))

        run_plate(0, 0)

    def _drift_render(self):
        self._drift_viewports.clear()
        if not self._drift_frames:
            self._drift_orig_c.delete('all')
            self._drift_reg_c.delete('all')
            self._drift_frame_number.set('—')
            if self._drift_plate_var.get():
                self._drift_info.set('No frames for this plate.')
            return

        idx = min(self._drift_idx, len(self._drift_frames) - 1)
        f = self._drift_frames[idx]
        self._drift_frame_number.set(str(idx + 1))
        result = self.drift_results.get(f.plate_id)
        status = result.frame_status[idx] if result else ''
        orig = self.display_cache.get(f.path)
        if orig is None:
            try:
                orig = load_display(f.path)
            except (FileNotFoundError, cv2.error):
                status = 'Unreadable image'

        def show(canvas, bgr=None, message=''):
            canvas.delete('all')
            if bgr is not None:
                pil, scale, pad, crop, self._drift_pan, _ = _preview_geometry(
                    bgr, canvas, self._drift_zoom, self._drift_pan, self._drift_interior.get())
                self._drift_viewports[canvas] = (scale, pad, crop, pil.size)
                canvas._drift_photo = piltk(pil)
                canvas.create_image(*pad, anchor='nw', image=canvas._drift_photo)
            else:
                canvas.create_text(canvas.winfo_width() // 2, canvas.winfo_height() // 2,
                                   text=message, fill=FG, font=UI_FONT)

        show(self._drift_orig_c, orig, 'Image could not be read')

        if orig is not None and status in ('Reference', 'Registered'):
            warp = scale_warp(result.get_warp(idx), DISPLAY_SCALE)
            show(self._drift_reg_c, apply_warp(orig, warp))
            if status == 'Registered':
                status = result.frame_model[idx] or status
        elif status == 'Unmatched':
            show(self._drift_reg_c, message='Drift correction unavailable · low confidence')
        else:
            show(self._drift_reg_c, message=status or 'Run drift correction to compare frames')

        info = (f'Frame {idx + 1}/{len(self._drift_frames)}  '
                f'{f.datetime:%Y-%m-%d %H:%M}  [{f.mode}]  ·  {f.elapsed_h:.1f} h')
        self._drift_info.set(f'{info}  ·  {status}' if status else info)

    def _drift_reset_zoom(self):
        self._drift_zoom = 1.0
        self._drift_pan = (0.0, 0.0)
        self._drift_drag_start = None
        self._drift_render()

    def _drift_scroll(self, event):
        geometry = self._drift_viewports.get(event.widget)
        if geometry is not None:
            updated = _preview_zoom(event, event.widget, self._drift_zoom, *geometry)
            if updated:
                self._drift_zoom, self._drift_pan = updated
                self._drift_render()

    def _drift_pan_start(self, event):
        geometry = self._drift_viewports.get(event.widget)
        if geometry is not None and self._drift_zoom > 1:
            self._drift_drag_start = (event.x, event.y, geometry[0], self._drift_pan)

    def _drift_pan_drag(self, event):
        if self._drift_drag_start is not None:
            start_x, start_y, scale, (pan_x, pan_y) = self._drift_drag_start
            self._drift_pan = (pan_x + (start_x - event.x) / scale, pan_y + (start_y - event.y) / scale)
            self._drift_render()

    def _on_drift_slide(self, val):
        self._drift_idx=int(float(val)); self._drift_render()

    def _drift_toggle_play(self):
        self._drift_playing=not self._drift_playing
        self._drift_play_btn.configure(
            text='⏸' if self._drift_playing else '▶')
        if self._drift_playing: self._drift_tick()

    def _drift_tick(self):
        if not self._drift_playing or not self._drift_frames: return
        n=len(self._drift_frames)
        self._drift_idx=(self._drift_idx+1)%n
        self._drift_slider.set(self._drift_idx)
        self._drift_render()
        self.after(max(50,1100-self._drift_speed.get()*100),self._drift_tick)

    # ══════════════════════════════════════════════════════════════════
    # TAB 3 — TEST GROUPS
    # ══════════════════════════════════════════════════════════════════
    def _build_tab3(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text='  3. Test groups  ')

        self._roi_progress_text = tk.StringVar()
        footer, self._roi_progress = self._progress_footer(tab, self._roi_progress_text)
        self._roi_finfo = tk.StringVar()
        ttk.Label(footer, textvariable=self._roi_finfo, font=UI_FONT_SM).pack(side='left')

        pane = ttk.PanedWindow(tab, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=4)

        table_box = ttk.Frame(pane, padding=(8, 0, 10, 0))
        pane.add(table_box, weight=0)
        self._roi_clear_btn = RoundedButton(table_box, text='Clear groups', width=118, height=34,
                                              command=self._roi_clear)
        self._roi_clear_btn.pack(anchor='w', pady=(0, 8))
        self._roi_tree = ttk.Treeview(table_box, columns=('Plate', 'Group'), show='headings', height=12)
        self._roi_tree.heading('Plate', text='Plate')
        self._roi_tree.heading('Group', text='Group')
        self._roi_tree.column('Plate', width=75, anchor='center')
        self._roi_tree.column('Group', width=175, anchor='w')
        sb = ttk.Scrollbar(table_box, orient='vertical', command=self._roi_tree.yview)
        self._roi_tree.configure(yscrollcommand=sb.set)
        self._roi_tree.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        self._roi_tree.bind('<Delete>', self._roi_delete_sel)
        self._roi_tree.bind('<Double-1>', self._roi_rename)
        self._roi_tree.bind('<F2>', lambda _event: self._roi_rename())
        self._roi_tree.bind('<Button-3>', self._roi_context_menu)
        self._roi_menu = tk.Menu(
            self._roi_tree, tearoff=False, background=BG2, foreground=FG,
            activebackground=BG3, activeforeground=SPIRO_G, font=UI_FONT)
        self._roi_menu.add_command(label='Rename group…', command=self._roi_rename, accelerator='F2')

        rf = ttk.Frame(pane, padding=(8, 0, 8, 0))
        pane.add(rf, weight=1)

        cv_row = ttk.Frame(rf)
        cv_row.pack(anchor='center', pady=(0, 4))
        self._roi_playing = False
        self._roi_play_btn, self._roi_frame_slider, self._roi_speed = self._build_playback(
            cv_row, self._roi_toggle_play, self._on_roi_slide)
        ttk.Label(cv_row, text='Select plate #').pack(side='left', padx=(12, 4))
        self._roi_plate_var = tk.StringVar()
        self._roi_plate_combo = PlateSelector(cv_row, self._roi_plate_var, self._roi_switch_plate)
        self._roi_plate_combo.pack(side='left')
        self._roi_interior = tk.BooleanVar(value=False)
        ttk.Checkbutton(cv_row, text='Show plate interior only', variable=self._roi_interior,
                        command=self._roi_reset_zoom).pack(side='left', padx=8)
        ttk.Label(rf, text='Scroll up to zoom in, down to zoom out.',
                  foreground=ACCENT, font=UI_FONT_SM).pack(before=cv_row, anchor='center', pady=(0, 4))

        self._roi_canvas = tk.Canvas(rf, bg=BG, cursor='crosshair',
                                      highlightthickness=0, bd=0)
        self._roi_canvas.pack(fill='both', expand=True)
        self._roi_canvas.bind('<ButtonPress-1>',  self._roi_press)
        self._roi_canvas.bind('<B1-Motion>',       self._roi_drag)
        self._roi_canvas.bind('<ButtonRelease-1>', self._roi_release)
        self._roi_canvas.bind('<Configure>',       lambda e:self._roi_redraw())
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self._roi_canvas.bind(event, self._roi_scroll)
        self._roi_zoom, self._roi_pan = 1.0, (0.0, 0.0)
        self._roi_zoom_geometry = None
        self._roi_img_tk   = None
        self._roi_img_cur  = None

        # Resize handles via corner drag
        self._roi_resize_id     = None
        self._roi_resize_corner = None

    def _roi_refresh_tree(self):
        if not hasattr(self, '_roi_tree'):
            return

        for i in self._roi_tree.get_children():
            self._roi_tree.delete(i)

        plates = sorted(self.experiment.plates) if self.experiment else []
        complete = 0
        for pid in plates:
            rois = self._roi_list if pid == self._roi_plate else self.plate_rois.get(pid, [])
            complete += bool(rois)
            for roi in rois:
                tree_iid = f'{pid}_{roi["id"]}'
                self._roi_tree.insert(
                    '',
                    'end',
                    iid=tree_iid,
                    values=(pid, roi['name'])
                )
        self._roi_progress['value'] = 100 * complete / len(plates) if plates else 0
        self._roi_progress_text.set(
            f'Groups selected on {complete} of {len(plates)} plates' if plates else '')

    def _copy_rois(self, rois):
        """Return independent ROI dictionaries so plates never share mutable ROI state."""
        copied = []
        for r in rois or []:
            copied.append({
                'id': int(r['id']),
                'name': str(r.get('name', '')),
                'rect': tuple(r.get('rect', (0, 0, 0, 0))),
                'color': r.get('color', SPIRO_G),
            })
            if 'corners' in r:
                copied[-1]['corners'] = [list(point) for point in r['corners']]
        return copied

    def _roi_autosave(self, status=True, pid=None):
        # Save only the ROIs belonging to the plate currently shown in the viewer.
        pid = pid or self._roi_plate
        if not pid:
            return
        self.plate_rois[pid] = self._copy_rois(self._roi_list)
        if status:
            self._roi_refresh_tree()

    def _roi_switch_plate(self):
        new_pid = self._roi_plate_var.get()
        if not new_pid or not self.experiment:
            return
        # Save the previously viewed plate under its own ID before changing plates.
        old_pid = self._roi_plate
        if old_pid:
            self._roi_autosave(status=False, pid=old_pid)

        self._roi_plate = new_pid
        self._roi_zoom, self._roi_pan = 1.0, (0.0, 0.0)
        self._roi_draw_start = self._roi_drag_end = None
        self._roi_resize_id = self._roi_resize_corner = None
        frames = self.experiment.plates[new_pid].frames
        self._roi_frame_slider.configure(to=max(0, len(frames)-1))
        self._roi_frame_slider.set(0)
        self._roi_frame_idx = 0
        # Restore only ROIs saved for this exact plate. Do not copy/suggest ROIs from other plates.
        self._roi_list     = self._copy_rois(self.plate_rois.get(new_pid, []))
        self._next_roi_id  = max((r['id'] for r in self._roi_list), default=0) + 1
        self._roi_refresh_tree()
        self._roi_load_frame()

    def _on_roi_slide(self, val):
        self._roi_frame_idx = int(round(float(val)))
        self._roi_load_frame()

    def _roi_load_frame(self):
        pid = self._roi_plate
        if not pid or not self.experiment: return
        frames = self.experiment.plates[pid].frames
        if not frames:
            self._roi_img_cur = None
            self._roi_canvas.delete('all')
            self._roi_finfo.set('No frames for this plate.')
            return
        idx = max(0, min(int(self._roi_frame_idx), len(frames)-1))
        self._roi_frame_idx = idx
        if hasattr(self, '_roi_frame_slider'):
            self._roi_frame_slider.set(idx)
        f   = frames[idx]
        drift = self._analysis_drift(pid)
        try:
            self._roi_img_cur = self._analysis_image(f, drift)
        except (FileNotFoundError, cv2.error):
            self._roi_img_cur = None
        if self._roi_img_cur is None:
            self._roi_canvas.delete('all')
            self._roi_canvas.create_text(16, 16, anchor='nw', fill=FG,
                                         text='Frame unavailable for analysis')
        self._roi_finfo.set(
            f'Frame {idx+1}/{len(frames)}  '
            f'{f.datetime.strftime("%Y-%m-%d %H:%M")}  '
            f'[{f.mode}]  ·  {f.elapsed_h:.1f} h')
        self._roi_redraw()

    def _roi_reset_zoom(self):
        self._roi_zoom, self._roi_pan = 1.0, (0.0, 0.0)
        self._roi_redraw()

    def _roi_scroll(self, event):
        if self._roi_img_cur is None or self._roi_zoom_geometry is None or self._roi_resize_id or self._roi_draw_start:
            return
        updated = _preview_zoom(event, self._roi_canvas, self._roi_zoom, *self._roi_zoom_geometry)
        if updated:
            self._roi_zoom, self._roi_pan = updated
            self._roi_redraw()

    def _roi_redraw(self):
        canvas = self._roi_canvas
        img    = self._roi_img_cur
        if img is None: return
        pil, scale, (px, py), crop, self._roi_pan, (rows, cols) = _preview_geometry(
            img, canvas, self._roi_zoom, self._roi_pan, self._roi_interior.get())
        self._roi_zoom_geometry = (scale, (px, py), crop, pil.size)
        left, top = cols.start + crop[0] / scale, rows.start + crop[1] / scale
        right, bottom = min(cols.stop, left + pil.width / scale), min(rows.stop, top + pil.height / scale)
        self._roi_bounds = (left, top, right, bottom)
        self._roi_scale = (scale, scale)
        ox, oy = self._roi_origin = (px - left * scale, py - top * scale)
        self._roi_img_tk = piltk(pil)
        canvas.delete('all')
        canvas.create_image(px, py, anchor='nw', image=self._roi_img_tk)

        def display_point(x, y):
            return ox + x * scale, oy + y * scale

        # Draw ROIs
        for roi in self._roi_list:
            x,y,w,h=roi['rect']
            col=roi['color']
            x1, y1 = max(x, left), max(y, top)
            x2, y2 = min(x + w, right), min(y + h, bottom)
            if x1 >= x2 or y1 >= y2:
                continue
            box_left, box_top = display_point(x1, y1)
            canvas.create_rectangle(box_left, box_top, *display_point(x2, y2),
                                    outline=col, width=2)
            canvas.create_text(box_left + 4, box_top + 14, text=roi['name'],
                               fill=col,anchor='nw',
                               font=UI_FONT_SM)
            for corner in [(x, y), (x+w, y), (x, y+h), (x+w, y+h)]:
                if not self._roi_point_visible(*corner):
                    continue
                cx2, cy2 = display_point(*corner)
                canvas.create_rectangle(
                    cx2-5, cy2-5, cx2+5, cy2+5,
                    fill=col,outline=BORDER,width=1)
        if self._roi_draw_start and self._roi_drag_end:
            canvas.create_rectangle(*display_point(*self._roi_draw_start),
                                    *display_point(*self._roi_drag_end),
                                     outline=BORDER,width=1,dash=(3,3))

    def _roi_image_point(self, event, *, clamp=False):
        sx, sy = self._roi_scale
        ox, oy = self._roi_origin
        x, y = (event.x - ox) / sx, (event.y - oy) / sy
        if clamp:
            left, top, right, bottom = self._roi_bounds
            x, y = max(left, min(right, x)), max(top, min(bottom, y))
        return x, y

    def _roi_point_visible(self, x, y):
        left, top, right, bottom = self._roi_bounds
        return left <= x <= right and top <= y <= bottom

    def _roi_press(self, e):
        if self._assay_inputs_locked() or not self._roi_plate or self._roi_img_cur is None:
            return
        sx, sy = self._roi_scale
        ix, iy = self._roi_image_point(e)
        self._roi_draw_start = self._roi_drag_end = None
        self._roi_resize_id = self._roi_resize_corner = None
        for roi in self._roi_list:
            x,y,w,h=roi['rect']
            for cname,(cx2,cy2) in [('tl',(x,y)),('tr',(x+w,y)),
                                     ('bl',(x,y+h)),('br',(x+w,y+h))]:
                if (self._roi_point_visible(cx2, cy2)
                        and abs(ix - cx2) * sx < 10 and abs(iy - cy2) * sy < 10):
                    self._roi_resize_id=roi['id']
                    self._roi_resize_corner=cname
                    return
        if self._roi_point_visible(ix, iy):
            self._roi_draw_start = self._roi_drag_end = (ix, iy)

    def _roi_drag(self, e):
        if self._assay_inputs_locked() or self._roi_img_cur is None:
            return
        if self._roi_resize_id is not None:
            roi=next((r for r in self._roi_list if r['id']==self._roi_resize_id),None)
            if roi:
                x,y,w,h=roi['rect']
                ix, iy = self._roi_image_point(e, clamp=True)
                c=self._roi_resize_corner
                if c=='tl':   x2=x+w;y2=y+h;x=min(ix,x2-5);y=min(iy,y2-5);w=x2-x;h=y2-y
                elif c=='tr': y2=y+h;w=max(5,ix-x);y=min(iy,y2-5);h=y2-y
                elif c=='bl': x2=x+w;x=min(ix,x2-5);w=x2-x;h=max(5,iy-y)
                elif c=='br': w=max(5,ix-x);h=max(5,iy-y)
                roi['rect']=(int(x),int(y),int(w),int(h))
                roi.pop('corners', None)
            self._roi_redraw(); return
        if self._roi_draw_start:
            self._roi_drag_end = self._roi_image_point(e, clamp=True)
            self._roi_redraw()

    def _roi_release(self, e):
        if self._assay_inputs_locked() or not self._roi_plate or self._roi_img_cur is None:
            return
        if self._roi_resize_id:
            self._roi_resize_id=None
            self._roi_resize_corner=None
            self._roi_autosave()
            self._autosave_session()
            return
        if not self._roi_draw_start: return
        x0, y0 = self._roi_draw_start
        x1, y1 = self._roi_image_point(e, clamp=True)
        self._roi_draw_start=self._roi_drag_end=None
        sx, sy = self._roi_scale
        if abs(x1-x0)*sx<8 or abs(y1-y0)*sy<8:
            self._roi_redraw(); return
        rx, ry = int(min(x0,x1)), int(min(y0,y1))
        rw, rh = int(max(x0,x1)) - rx, int(max(y0,y1)) - ry
        name=simpledialog.askstring('Test group','Group name:',
            initialvalue=f'Group {self._next_roi_id}',parent=self) or \
             f'Group {self._next_roi_id}'
        col=ROI_PALETTE[(self._next_roi_id-1)%len(ROI_PALETTE)]
        roi={'id':self._next_roi_id,'name':name,
             'rect':(rx,ry,rw,rh),'color':col}
        self._roi_list.append(roi)
        self._next_roi_id+=1
        self._roi_autosave()
        self._autosave_session()
        self._roi_redraw()

    def _roi_delete_sel(self,e=None):
        if self._assay_inputs_locked() or not self._roi_plate:
            return

        changed_current = False

        for iid in self._roi_tree.selection():
            try:
                pid, rid_str = str(iid).rsplit('_', 1)
                rid = int(rid_str)
            except Exception:
                continue

            # Only allow deletion for the currently edited plate.
            if pid != self._roi_plate:
                continue

            self._roi_list = [r for r in self._roi_list if r['id'] != rid]
            changed_current = True

        if changed_current:
            self._roi_autosave()
            self._autosave_session()

        self._roi_redraw()

    def _roi_context_menu(self, event):
        item = self._roi_tree.identify_row(event.y)
        if item:
            self._roi_tree.selection_set(item)
            self._roi_tree.focus(item)
            try:
                self._roi_menu.tk_popup(event.x_root, event.y_root)
            finally:
                self._roi_menu.grab_release()

    def _roi_rename(self, event=None):
        if self._assay_inputs_locked():
            return
        items = self._roi_tree.selection()
        item = self._roi_tree.identify_row(event.y) if event else next(iter(items), '')
        try:
            pid, rid_str = item.rsplit('_', 1)
            rid = int(rid_str)
        except ValueError:
            return

        rois = self._roi_list if pid == self._roi_plate else self.plate_rois.get(pid, [])
        roi = next((r for r in rois if r['id'] == rid), None)
        if not roi:
            return
        name=simpledialog.askstring('Rename group','Group name:',
            initialvalue=roi['name'],parent=self)
        if not name or not name.strip():
            return
        roi['name'] = name.strip()
        for seed in self.plate_seeds.get(pid, []):
            if seed.get('roi_id') == rid:
                seed['genotype'] = roi['name']
                seed['label'] = f'{roi["name"]} ({pid})'
                germ = self.plate_germ.get(pid, {}).get(seed['id'])
                if germ is not None:
                    germ.genotype = seed['label']
        if pid == self._roi_plate:
            self._roi_autosave()
            self._roi_redraw()
        else:
            self._roi_refresh_tree()
        if pid == self._seed_plate_var.get():
            self._refresh_germ_table()
        self._clear_germ_charts()
        self._relabel_growth_groups(pid)
        self._autosave_session()

    def _roi_clear(self):
        if self._assay_inputs_locked():
            return
        pid = self._roi_plate
        if not pid:
            return
        if self._roi_list:
            ok = messagebox.askyesno('Clear groups',
                f'Clear all groups for {pid}?')
            if not ok:
                return
        self._roi_list=[]; self._next_roi_id=1
        self.plate_rois[pid]=[]
        self._roi_refresh_tree()
        self._roi_redraw()
        self._autosave_session()

    # Backwards-compatible wrappers retained for saved sessions / callbacks.
    def _roi_save_plate(self):
        self._roi_autosave()

    def _roi_confirm_all(self):
        self._roi_autosave()

    def _roi_toggle_play(self):
        self._roi_playing = not getattr(self, '_roi_playing', False)
        self._roi_play_btn.configure(text='⏸' if self._roi_playing else '▶')
        if self._roi_playing:
            self._roi_play_tick()

    def _roi_play_tick(self):
        if not getattr(self, '_roi_playing', False):
            return
        pid = self._roi_plate_var.get()
        if not pid or not self.experiment:
            return
        n = len(self.experiment.plates[pid].frames)
        if n == 0:
            return
        self._roi_frame_idx = (self._roi_frame_idx + 1) % n
        self._roi_frame_slider.set(self._roi_frame_idx)
        self._roi_load_frame()
        ms=max(50,1100-int(self._roi_speed.get())*100)
        self.after(ms,self._roi_play_tick)

    # ══════════════════════════════════════════════════════════════════
    # TAB 4 — GERMINATION PER PLATE
    # ══════════════════════════════════════════════════════════════════
    def _build_tab4(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab,text='  4. Germination assay  ')
        self._track_progress_text = tk.StringVar()
        footer, self._track_progress = self._progress_footer(tab, self._track_progress_text)
        self._seed_finfo = tk.StringVar()
        self._seed_action_status = tk.StringVar()
        self._germ_save_info = tk.StringVar()
        ttk.Label(footer, textvariable=self._germ_save_info, font=UI_FONT_SM,
                  foreground=ACCENT).pack(side='left', padx=(0, 12))
        ttk.Label(footer, textvariable=self._seed_finfo, font=UI_FONT_SM).pack(side='left')
        ttk.Label(footer, textvariable=self._seed_action_status, font=UI_FONT_SM).pack(side='left', padx=8)

        pane = ttk.PanedWindow(tab, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=4)
        sidebar = ttk.Frame(pane, padding=(14, 12))
        pane.add(sidebar, weight=0)

        picker = self._step_panel(sidebar, 'Select plate', spread=True)
        self._seed_plate_var = tk.StringVar()
        self._seed_plate_combo = self._plate_picker(picker, self._seed_plate_var, self._seed_switch_plate)

        detection = self._step_panel(sidebar, 'Confirm seed detection', spread=True)
        self._seed_detect_btn = RoundedButton(detection, text='Detect seeds', primary=True, bg=PANEL,
                                               command=self._detect_all_seeds)
        self._seed_detect_btn.pack(fill='x')
        ttk.Label(detection, text='Check the seeds in the preview: left-click removes a seed, '
                  'right-click adds one.', style='Sidebar.TLabel', wraplength=265,
                  justify='left').pack(anchor='w', pady=(8, 0))

        subset = self._step_panel(sidebar, 'Trim the time-lapse', spread=True)
        (ranges, self._track_subset, self._track_first, self._track_last, fields,
         self._track_subset_btn) = self._build_frame_range(subset, self._track_range_edited)
        self._track_first_field, self._track_last_field = fields
        ranges.pack(fill='x')

        step = self._step_panel(sidebar, 'Germination tracking', spread=True)
        settings = ttk.Frame(step, style='Panel.TFrame')
        settings.pack(fill='x')
        settings.columnconfigure(0, weight=1)
        self._persist_var = tk.IntVar(value=DEFAULT_PERSIST_N)
        self._perim_var = tk.DoubleVar(value=DEFAULT_PERIM_THRESH)
        ttk.Label(settings, text='Consecutive frames to confirm', style='Sidebar.TLabel', font=UI_FONT).grid(
            row=1, column=0, sticky='w', pady=2)
        persistence = ttk.Spinbox(settings, from_=2, to=15, width=6, font=UI_FONT,
                                   textvariable=self._persist_var)
        persistence.grid(row=1, column=1, sticky='e', pady=2)
        ttk.Label(settings, text='Minimum perimeter (× baseline)', style='Sidebar.TLabel', font=UI_FONT).grid(
            row=2, column=0, sticky='w', pady=2)
        perimeter = ttk.Spinbox(settings, from_=1.05, to=2.0, increment=0.05, width=6, font=UI_FONT,
                                 textvariable=self._perim_var, format='%.2f')
        perimeter.grid(row=2, column=1, sticky='e', pady=2)
        self._germ_parameter_fields = (persistence, perimeter)
        self._track_btn = RoundedButton(settings, text='Track germination', primary=True, bg=PANEL,
                                        command=self._track_all)
        self._track_btn.grid(row=3, column=0, columnspan=2, sticky='ew', pady=(9, 0))

        viewer = ttk.Frame(pane, padding=(8, 4))
        pane.add(viewer, weight=1)
        self._seed_preview_hint = tk.StringVar(value='Left-click to delete · Right-click to add')
        ttk.Label(viewer, textvariable=self._seed_preview_hint,
                  foreground=YELLOW, font=UI_FONT_SM, anchor='center').pack(fill='x', pady=(0, 4))
        vcb = ttk.Frame(viewer)
        vcb.pack(anchor='center', pady=(0, 4))
        self._seed_image_controls = ttk.Frame(vcb)
        self._seed_image_controls.pack(side='left')
        self._seed_frame_number = tk.StringVar(value='—')
        self._seed_play_btn, self._seed_slider, self._seed_speed = self._build_playback(
            self._seed_image_controls, self._seed_toggle_play, self._on_seed_slide,
            frame_number=self._seed_frame_number)
        self._seed_interior = tk.BooleanVar(value=False)
        self._seed_interior_btn = ttk.Checkbutton(self._seed_image_controls, text='Show plate interior only',
                                                variable=self._seed_interior, command=self._seed_toggle_interior)
        self._seed_interior_btn.pack(side='left', padx=8)
        self._seed_show_masks = tk.BooleanVar(value=True)
        ttk.Checkbutton(self._seed_image_controls, text='Show masks', variable=self._seed_show_masks,
                        command=self._seed_render).pack(side='left', padx=4)
        self._seed_show_label = ttk.Label(vcb, text='Show')
        self._seed_show_label.pack(side='left', padx=(8, 4))
        self._germ_view = tk.StringVar(value='Plate preview')
        view_choice = ttk.Combobox(vcb, values=('Plate preview', 'Plate chart', 'All groups', SEED_TABLE_VIEW),
                                   textvariable=self._germ_view, state='readonly', width=14, font=UI_FONT)
        view_choice.pack(side='left')

        body = ttk.Frame(viewer)
        body.pack(fill='both', expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self._germ_table = ttk.Frame(body)
        self._germ_table.grid(row=0, column=0, sticky='nsew')
        cols = ('Group', 'Seed', 'Germinated', 'Frame', 'Elapsed h')
        self._germ_tree = ttk.Treeview(self._germ_table, columns=cols, show='headings')
        for column, width in zip(cols, (220, 70, 110, 80, 100)):
            self._germ_tree.heading(column, text=column)
            self._germ_tree.column(column, width=width, anchor='w' if column == 'Group' else 'center')
        scrollbar = ttk.Scrollbar(self._germ_table, orient='vertical', command=self._germ_tree.yview)
        self._germ_tree.configure(yscrollcommand=scrollbar.set)
        self._germ_tree.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        self._germ_tree.bind('<Double-1>', self._germ_tree_sel)
        self._germ_tree.bind('<Return>', self._germ_tree_sel)
        self._germ_chart = tk.Canvas(body, bg=BG, highlightthickness=0)
        self._germ_chart.grid(row=0, column=0, sticky='nsew')
        self._germ_chart.bind('<Configure>', lambda _e: self._draw_germ_chart())
        self._germ_chart.bind('<Button-1>', self._germ_chart_click)
        self._seed_viewer=tk.Canvas(body,bg=BG,highlightthickness=0)
        self._seed_viewer.grid(row=0, column=0, sticky='nsew')
        self._seed_viewer.bind('<Configure>',lambda e:self._seed_render())
        self._seed_viewer.bind('<Button-1>',self._seed_click)
        self._seed_viewer.bind('<Button-3>',self._seed_rclick)
        self._seed_viewer.bind('<MouseWheel>',self._seed_scroll)
        self._seed_viewer.bind('<Button-4>',self._seed_scroll)   # Linux
        self._seed_viewer.bind('<Button-5>',self._seed_scroll)   # Linux
        self._seed_zoom = 1.0
        self._seed_pan = (0.0, 0.0)
        self._germ_view.trace_add('write', lambda *_: self._germ_view_changed())

    def _detect_all_seeds(self):
        if self._drift_job is not None or self._assay_inputs_locked():
            return
        if not self.experiment:
            messagebox.showinfo('Not ready','Load experiment first.'); return
        if not self.plate_rois:
            messagebox.showinfo('No ROIs',
                'Define groups in Tab 3 first.'); return

        pid = self._seed_plate_var.get()
        if not pid:
            plates = sorted(self.experiment.plates.keys())
            if not plates:
                return
            pid = plates[0]
            self._seed_plate_var.set(pid)

        rois = self.plate_rois.get(pid, [])
        if not rois:
            messagebox.showinfo('No ROIs',
                f'No ROIs defined for {pid}.'); return

        existing = self.plate_seeds.get(pid, [])
        if existing and not messagebox.askyesno(
                'Redetect seeds', f'Replace the seeds on {pid} and clear its current assay measurements?'):
            return

        frames = self._seed_frames()
        drift = self._analysis_drift(pid)
        img = None
        for day0 in sorted(frames, key=lambda frame: frame.mode != 'day'):
            try:
                img = self._analysis_image(day0, drift)
            except (FileNotFoundError, cv2.error):
                continue
            if img is not None:
                break
        if img is None:
            messagebox.showwarning('No usable frames', f'No images available for seed detection on {pid}.')
            return

        seeds_plate=[]
        gid=1

        for roi in rois:
            seeds=detect_seeds_in_roi(img,roi['rect'],day0.mode)
            if 'corners' in roi:
                boundary = np.float32(roi['corners'])
                seeds = [s for s in seeds
                         if cv2.pointPolygonTest(boundary, (s['cx'], s['cy']), False) >= 0]
            seeds.sort(key=lambda s:(round(s['cy']/15),s['cx']))

            for local_idx,s in enumerate(seeds):
                s['genotype']=roi['name']
                s['roi_id']=roi['id']
                s['color']=roi['color']
                s['id']=gid
                s['group_num']=local_idx+1
                s['plate_id']=pid
                s['label']=f'{roi["name"]} ({pid})'
                gid+=1

            seeds_plate.extend(seeds)

        if existing and not seeds_plate:
            self._seed_action_status.set(f'No seeds found on {pid}. Existing seeds kept.')
            return
        self.plate_seeds[pid]=seeds_plate
        self._refresh_analysis([pid])

        pids=sorted(self.experiment.plates.keys()) if self.experiment else sorted(self.plate_seeds.keys())
        self._seed_plate_combo.set_plates(pids)

        self._germ_view.set('Plate preview')
        self._seed_idx = day0.frame_idx

        self._seed_slider.configure(to=max(0,len(frames)-1))
        self._seed_slider.set(self._seed_idx)
        self._seed_render()
        self._refresh_germ_table()
        self._autosave_session()

        self._seed_action_status.set(f'Detected {len(seeds_plate)} seeds for {pid}.')

        messagebox.showinfo(
            'Seeds detected',
            f'{len(seeds_plate)} seeds detected for {pid}.\n\n'
            'Review them in the plate preview before tracking. '
            'Left-click an incorrectly detected seed to remove it. '
            'Right-click a missed seed to add it.'
        )

    def _seed_frames(self):
        pid = self._seed_plate_var.get()
        plate = self.experiment.plates.get(pid) if self.experiment else None
        return plate.frames if plate else []

    def _seed_switch_plate(self):
        """Switch Tab 4 viewer to another plate, even before seeds were detected there."""
        pid = self._seed_plate_var.get()
        self._show_track_range()
        self._seed_idx = 0
        self._seed_zoom = 1.0
        self._seed_pan = (0.0, 0.0)
        self._seed_slider.configure(to=max(0, len(self._seed_frames()) - 1))
        self._seed_slider.set(0)
        self._seed_render()
        self._refresh_germ_table()
        self._draw_germ_chart()

    def _seed_preview_image(self, frame, drift):
        return self._analysis_image(frame, drift)

    def _seed_mask_contours(self, pid, idx, seeds):
        """Tracked seed outlines on frame idx, in preview coordinates, by seed id."""
        contours = {}
        measurements = self.plate_meas.get(pid, {})
        for seed in seeds:
            series = measurements.get(seed['id'], [])
            i = idx - series[0].frame_idx if series else -1
            if 0 <= i < len(series) and series[i].frame_idx == idx:
                contours[seed['id']] = getattr(series[i], 'contour_disp', None)
        return contours

    def _seed_preview_detail(self, pil, frame, drift, display_shape, interior, scale, crop):
        """Return the visible preview; subclasses may replace it with a sharper rendering."""
        return pil

    def _seed_render(self):
        pid=self._seed_plate_var.get()
        detect_label = 'Redetect seeds…' if self.plate_seeds.get(pid) else 'Detect seeds'
        if self._seed_detect_btn.text != detect_label:
            self._seed_detect_btn.configure(text=detect_label)
        frames = self._seed_frames()
        self._seed_frame_available = False
        if not frames:
            self._seed_viewer.delete('all')
            self._seed_frame_number.set('—')
            self._seed_finfo.set('No frames')
            return
        idx = min(self._seed_idx, len(frames) - 1)
        f = frames[idx]
        self._seed_frame_number.set(str(idx + 1))
        self._seed_finfo.set(
            f'Frame {idx + 1}/{len(frames)}  '
            f'{f.datetime:%Y-%m-%d %H:%M}  [{f.mode}]  ·  {f.elapsed_h:.1f} h')
        if self._germ_view.get() != 'Plate preview':
            self._germ_chart_cursor()
            return
        drift = self._analysis_drift(pid)
        try:
            base = self._seed_preview_image(f, drift)
        except (FileNotFoundError, cv2.error):
            base = None
        if base is None:
            self._seed_viewer.delete('all')
            self._seed_viewer.create_text(16, 16, anchor='nw', fill=FG,
                                          text='Frame unavailable for analysis')
            return
        self._seed_frame_available = True
        seeds=self.plate_seeds.get(pid,[])

        canvas = self._seed_viewer
        pil, sf, pad, crop, self._seed_pan, (rows, cols) = _preview_geometry(
            base, canvas, self._seed_zoom, self._seed_pan, self._seed_interior.get())
        pil = self._seed_preview_detail(pil, f, drift, base.shape, (rows, cols), sf, crop)
        width, height = pil.size
        x_pad, y_pad = pad
        crop_x, crop_y = crop
        self._seed_zoom_geometry = (sf, pad, crop, pil.size)
        self._seed_image_bounds = (cols.start, rows.start, cols.stop, rows.stop)
        canvas.delete('all')
        self._seed_display_scale = sf
        self._seed_crop_offset = (crop_x - x_pad + cols.start * sf, crop_y - y_pad + rows.start * sf)

        def image_point(x, y):
            return (x - cols.start) * sf - crop_x, (y - rows.start) * sf - crop_y

        def map_pt(x, y):
            px, py = image_point(x, y)
            return px + x_pad, py + y_pad

        # Draw semi-transparent full-resolution segmentation masks, converted back to preview coordinates.
        contours = self._seed_mask_contours(pid, idx, seeds) if self._seed_show_masks.get() else {}
        germ_all = self.plate_germ.get(pid, {})

        def seed_color(seed):
            g = germ_all.get(seed['id'])
            if g is not None and g.germinated and g.frame_reported is not None and idx >= g.frame_reported:
                return GREEN, 2
            return seed.get('color') or '#6fbe44', 1

        overlay = Image.new('RGBA', pil.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay, 'RGBA')
        for seed in seeds:
            contour = contours.get(seed['id'])
            if contour and len(contour) >= 3:
                pts = [image_point(x, y) for x, y in contour]
                col, _ = seed_color(seed)
                try:
                    rgb = tuple(int(col.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
                except Exception:
                    rgb = (111, 190, 68)
                odraw.polygon(pts, fill=rgb + (80,), outline=rgb + (170,))
        if overlay.getbbox():
            pil = Image.alpha_composite(pil.convert('RGBA'), overlay).convert('RGB')

        t=piltk(pil)
        canvas.create_image(x_pad, y_pad, anchor='nw', image=t)
        canvas._t=t

        # Draw genotype/group ROIs using their saved colors.
        for roi in self.plate_rois.get(pid,[]):
            x,y,w,h=roi['rect']
            x0, y0 = map_pt(x, y)
            x1, y1 = map_pt(x + w, y + h)
            x0, y0 = max(x_pad, x0), max(y_pad, y0)
            x1, y1 = min(x_pad + width, x1), min(y_pad + height, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            col=roi.get('color','#000000')
            canvas.create_rectangle(x0,y0,x1,y1,outline=col,width=1)

        # Draw seed circles and keep germination visible beyond the measured range.
        r=max(4,10*sf)
        for seed in seeds:
            cx,cy=float(seed['cx']),float(seed['cy'])
            x0,y0=map_pt(cx,cy)
            if not (x_pad <= x0 < x_pad + width and y_pad <= y0 < y_pad + height):
                continue
            col, line_width = seed_color(seed)
            canvas.create_oval(x0-r,y0-r,x0+r,y0+r,outline=col,width=line_width)
            canvas.create_text(x0,y0-r-8,text=str(seed.get('group_num',seed['id'])),
                               fill='black',font=(UI_FONT[0],8))

    def _on_seed_slide(self,val):
        self._seed_idx=int(float(val)); self._seed_render()

    def _seed_toggle_play(self):
        self._seed_playing=not self._seed_playing
        self._seed_play_btn.configure(
            text='⏸' if self._seed_playing else '▶')
        if self._seed_playing: self._seed_tick()

    def _seed_tick(self):
        n = len(self._seed_frames())
        if not self._seed_playing or not n: return
        self._seed_idx=(self._seed_idx+1)%n
        self._seed_slider.set(self._seed_idx)
        self._seed_render()
        self.after(max(50,1100-self._seed_speed.get()*100),self._seed_tick)

    def _seed_click(self,event):
        """Left-click inside circle → delete seed."""
        pid=self._seed_plate_var.get()
        if not pid or not self._seed_frame_available or self._assay_inputs_locked():
            return
        point = self._seed_image_point(event.x, event.y)
        if point is None:
            return
        ix, iy = point
        radius = max(10, 4 / self._seed_display_scale)
        seeds=self.plate_seeds.get(pid,[])
        hit=[s for s in seeds
             if ((s['cx']-ix)**2+(s['cy']-iy)**2) <= radius**2]
        if not hit: return
        target=min(hit,key=lambda s:(s['cx']-ix)**2+(s['cy']-iy)**2)
        sid=target['id']
        self.plate_seeds[pid]=[s for s in seeds if s['id']!=sid]
        self.plate_meas.get(pid,{}).pop(sid,None)
        self.plate_germ.get(pid,{}).pop(sid,None)
        self._invalidate_growth([pid])
        try: self._germ_tree.delete(f'{pid}_{sid}')
        except: pass
        self._seed_render()
        self._refresh_germ_table()
        self._clear_germ_charts()
        self._refresh_track_progress()
        self._autosave_session()
        self._seed_action_status.set(f'Deleted seed {sid} from {pid}.')

    def _seed_rclick(self,event):
        """Right-click → add seed."""
        pid=self._seed_plate_var.get()
        if not pid or not self._seed_frame_available or self._assay_inputs_locked():
            return
        point = self._seed_image_point(event.x, event.y)
        if point is None:
            return
        ix, iy = point
        rois=self.plate_rois.get(pid,[])
        geno, color, roi_id = 'Unknown', '#aaaaaa', 0
        for roi in rois:
            x,y,w,h=roi['rect']
            if x<=ix<=x+w and y<=iy<=y+h:
                geno, color, roi_id = roi['name'], roi['color'], roi['id']
                break
        existing=self.plate_seeds.get(pid,[])
        new_id=max((s['id'] for s in existing),default=0)+1
        g_seeds=[s for s in existing if s.get('genotype')==geno]
        new_seed={'id':new_id,'cx':ix,'cy':iy,
                  'diameter_px':22.0,'area_px':380.0,
                  'genotype':geno,'roi_id':roi_id,'color':color,
                  'group_num':len(g_seeds)+1,'plate_id':pid,
                  'label':f'{geno} ({pid})'}
        existing.append(new_seed)
        self.plate_seeds[pid]=existing
        self._invalidate_growth([pid])
        self._seed_render()
        self._refresh_germ_table()
        self._refresh_track_progress()
        self._autosave_session()
        self._seed_action_status.set(f'Added seed {new_id} to {pid}. Rerun tracking.')

    def _trackable_plates(self):
        if not self.experiment:
            return []
        return [pid for pid, plate in sorted(self.experiment.plates.items())
                if plate.frames and self.plate_seeds.get(pid)]

    @staticmethod
    def _frame_range_values(selections, pid, frame_count):
        return selections.get(pid, ('1', str(max(1, frame_count)), True))

    @staticmethod
    def _saved_frame_ranges(saved, plates):
        ranges = {}
        if isinstance(saved, dict):
            for pid, selection in saved.items():
                if pid in plates and isinstance(selection, (list, tuple)) and len(selection) == 3:
                    first, last, enabled = selection
                    ranges[pid] = (str(first), str(last), enabled is True)
        return ranges

    def _show_track_range(self):
        pid = self._seed_plate_var.get()
        last_frame = len(self._seed_frames())
        first, last, enabled = self._frame_range_values(self._track_ranges, pid, last_frame)
        self._track_range_plate = None
        self._track_first.set(first)
        self._track_last.set(last)
        self._track_subset.set(enabled)
        self._track_range_plate = pid
        for field in (self._track_first_field, self._track_last_field):
            field.configure(to=max(1, last_frame), state='normal' if enabled and last_frame else 'disabled')

    def _track_range_edited(self, *_):
        pid = self._track_range_plate
        if not pid or self._assay_inputs_locked():
            return
        enabled = self._track_subset.get()
        self._track_ranges[pid] = (self._track_first.get(), self._track_last.get(), enabled)
        state = 'normal' if enabled and self._seed_frames() else 'disabled'
        for field in (self._track_first_field, self._track_last_field):
            field.configure(state=state)
        self._refresh_track_progress()

    def _tracking_frames(self, pid):
        return self._frames_in_range(pid, self._track_ranges)

    def _frames_in_range(self, pid, selections):
        frames = self.experiment.plates[pid].frames
        first, last, enabled = self._frame_range_values(selections, pid, len(frames))
        if not enabled or not frames:
            return frames
        try:
            first, last = int(first), int(last)
            if 1 <= first <= last <= len(frames):
                return frames[first - 1:last]
        except ValueError:
            pass
        raise ValueError(f'{pid}: enter an inclusive frame range from 1 to {len(frames)}.')

    def _tracking_is_current(self, pid):
        seeds = self.plate_seeds.get(pid)
        if not seeds or pid not in self.plate_germ:
            return False
        try:
            frames = self._tracking_frames(pid)
        except ValueError:
            return False
        for seed in seeds:
            series = self.plate_meas.get(pid, {}).get(seed['id'], [])
            if (len(series) != len(frames) or not series
                    or series[0].frame_idx != frames[0].frame_idx
                    or series[-1].frame_idx != frames[-1].frame_idx):
                return False
        return True

    def _refresh_track_progress(self):
        if self._track_job is not None:
            return
        plates = self._trackable_plates()
        total = sum(bool(plate.frames) for plate in self.experiment.plates.values()) if self.experiment else 0
        complete = sum(self._tracking_is_current(pid) for pid in plates)
        self._track_progress['value'] = 100 if complete else 0
        self._track_progress_text.set(
            f'{complete} out of {total} plates processed' if total else '')

    def _autosave_germination(self):
        self._export_all()

    def _track_parameters(self):
        try:
            perimeter, persistence = self._perim_var.get(), self._persist_var.get()
        except tk.TclError:
            return None
        if 1.05 <= perimeter <= 2 and 2 <= persistence <= 15:
            return perimeter, persistence
        return None

    def _assay_inputs_locked(self):
        return (self._track_job is not None or self._growth_job is not None
                or self._change_job is not None)

    def _assay_controls_changed(self):
        locked = self._assay_inputs_locked()
        # Tab 6 setup (plate, frames, ROIs, seedlings, treatment frame) stays editable during
        # any tracking job so the next plates can be prepared; only starting a new run waits.
        for selector in (self._seed_plate_combo, self._growth_combo):
            selector.configure(state='disabled' if locked else 'readonly')
        for widget in (*self._germ_parameter_fields, self._track_subset_btn, self._growth_subset_btn):
            widget.configure(state='disabled' if locked else 'normal')
        for button, command in ((self._track_btn, self._track_all),
                                (self._seed_detect_btn, self._detect_all_seeds),
                                (self._roi_clear_btn, self._roi_clear),
                                (self._growth_track_btn, self._run_growth),
                                (self._change_track_btn, self._run_change)):
            button.configure(command=None if locked else command)
        if locked:
            for field in (self._track_first_field, self._track_last_field, *self._growth_range_fields):
                field.configure(state='disabled')
            self._growth_roi_drag = self._roi_draw_start = self._roi_drag_end = None
            self._roi_resize_id = self._roi_resize_corner = None
            self._growth_edit_hint.pack_forget()
        else:
            self._show_track_range()
            self._show_growth_range()
        self._update_growth_remove_button()

    def _show_assay_plate(self, bar, label, pid):
        available = [name for name, plate in sorted(self.experiment.plates.items()) if plate.frames]
        number = available.index(pid) + 1
        name = f'plate {number}' if pid == f'plate{number}' else pid
        bar['value'] = 0
        label.set(f'Processing {name} out of {len(available)}')

    def _track_all(self):
        if self._assay_inputs_locked() or self._drift_job is not None:
            return
        pid = self._seed_plate_var.get()
        seeds = self.plate_seeds.get(pid, [])
        if not self.experiment or not seeds:
            self._seed_action_status.set('Detect seeds on the selected plate first')
            return
        try:
            frames = self._tracking_frames(pid)
        except ValueError as exc:
            messagebox.showwarning('Frame range', str(exc))
            return
        if not frames:
            self._seed_action_status.set('The selected plate has no frames')
            return
        settings = self._track_parameters()
        if settings is None:
            messagebox.showwarning('Tracking settings',
                                   'Set consecutive frames to 2–15 and the perimeter multiplier to 1.05–2.00.')
            return
        drift = self._analysis_drift(pid)
        reference = self.experiment.plates[pid].frames[drift.reference_idx] if drift else frames[0]
        job = self._track_job = object()
        self._drift_set_running(False)
        self._assay_controls_changed()
        self._seed_action_status.set('')
        self._show_assay_plate(self._track_progress, self._track_progress_text, pid)
        threading.Thread(target=self._track_worker,
                         args=(job, pid, list(map(dict, seeds)), frames, drift, reference,
                               (self.px_per_cm, *settings)), daemon=True).start()

    def _track_worker(self, job, pid, seeds, frames, drift, reference, params):
        px_per_cm, perim_thresh, persist_n = params
        # Set on the main thread before the job starts by subclasses with segmentation settings.
        segmentation = getattr(self, '_job_seed_segmentation', None)

        def update_progress(value):
            if self._track_job is job:
                self._track_progress['value'] = value

        def progress(i, n, _message):
            self.after(0, update_progress, 100 * i / n)

        def finish(measured=None, germinated=None, error=None):
            if self._track_job is not job:
                return
            self._track_job = None
            self._drift_set_running(False)
            self._assay_controls_changed()
            if error is not None:
                self._refresh_track_progress()
                messagebox.showerror('Tracking failed', f'{pid}: {error}')
                return
            self.plate_meas[pid] = measured
            self.plate_germ[pid] = germinated
            self._track_settings[pid] = {'perim_thresh': perim_thresh, 'persist_n': persist_n}
            if segmentation is not None:
                self._track_settings[pid]['segmentation'] = dict(segmentation)
            self._invalidate_growth([pid])
            self._refresh_track_progress()
            self._on_track_done(pid)
            self._autosave_session()
            self._autosave_germination()

        try:
            display_shape = self._analysis_image(reference, drift).shape
            images = (self._analysis_image(frame, drift, full=True) for frame in frames)
            measured = track_seeds_fullres(seeds, frames, images, display_shape,
                                           search_r_display=22, roll_window=3,
                                           px_per_cm_full=px_per_cm, progress_cb=progress,
                                           segmentation=segmentation)
            for series in measured.values():
                for m in series:
                    if m.excluded:
                        unavailable = drift is not None and drift.frame_status[m.frame_idx] not in (
                            'Reference', 'Registered')
                        m.measurement_source = 'unregistered' if unavailable else 'unreliable_seed_mask'
                    else:
                        m.measurement_source = ('drift_corrected_full_resolution'
                                                if drift is not None else 'full_resolution')
            germinated = detect_all_germinations(seeds, measured,
                                                  perim_thresh=perim_thresh, persist_n=persist_n)
            for seed in seeds:
                germinated[seed['id']].genotype = seed.get('label', seed.get('genotype', ''))
        except Exception as exc:
            self.after(0, lambda error=str(exc): finish(error=error))
        else:
            self.after(0, finish, measured, germinated)

    def _on_track_done(self, pid):
        self._seed_render()
        self._refresh_germ_table()
        germination = self.plate_germ[pid]
        n_germ = sum(g.germinated for g in germination.values())
        n_total = len(self.plate_seeds[pid])
        series = tuple(self.plate_meas[pid].values())
        skipped = sum(m.measurement_source == 'unregistered' for m in (series[0] if series else []))
        unreliable = sum(m.measurement_source == 'unreliable_seed_mask' for track in series for m in track)
        summary = f'{n_germ}/{n_total} seeds germinated on {pid}'
        if skipped:
            summary += f' · {skipped} unregistered frames skipped'
        if unreliable:
            summary += f' · {unreliable} unreliable seed masks skipped'
        self._seed_action_status.set(summary)
        self._clear_germ_charts()

    def _clear_germ_charts(self):
        self._germ_chart_cache.clear()
        if self._germ_view.get() != 'Plate preview':
            self._draw_germ_chart()

    @staticmethod
    def _raster_chart(figure):
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba()).copy())
        ax = figure.axes[0]
        x, y, w, h = ax.bbox.bounds
        iw, ih = image.size
        bounds = (x / iw, (ih - y - h) / ih, (x + w) / iw, (ih - y) / ih)
        return image, bounds, ax.get_xlim()

    @staticmethod
    def _draw_chart_canvas(canvas, chart, empty_text):
        canvas.delete('all')
        canvas._chart_fit = None
        cw, ch = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        if chart is None:
            canvas.create_text(cw / 2, ch / 2, text=empty_text, fill=FG, font=UI_FONT)
            return
        image, (x0, y0, x1, y1), limits = chart
        factor = min(cw / image.width, ch / image.height)
        w, h = max(1, round(image.width * factor)), max(1, round(image.height * factor))
        x, y = (cw - w) // 2, (ch - h) // 2
        canvas._chart_photo = piltk(image.resize((w, h), Image.LANCZOS))
        canvas.create_image(x, y, anchor='nw', image=canvas._chart_photo)
        canvas._chart_fit = (x + x0 * w, y + y0 * h, x + x1 * w, y + y1 * h, limits)

    def _germ_view_changed(self):
        preview = self._germ_view.get() == 'Plate preview'
        self._seed_interior_btn.configure(state='normal' if preview else 'disabled')
        if preview:
            if not self._seed_image_controls.winfo_manager():
                self._seed_image_controls.pack(before=self._seed_show_label, side='left')
            tk.Misc.tkraise(self._seed_viewer)
            self._seed_preview_hint.set('Left-click to delete · Right-click to add')
        else:
            self._seed_image_controls.pack_forget()
            self._seed_playing = False
            self._seed_play_btn.configure(text='▶')
            if self._germ_view.get() == SEED_TABLE_VIEW:
                tk.Misc.tkraise(self._germ_table)
                self._seed_preview_hint.set('Double-click a seed to open its germination frame')
                self._refresh_germ_table()
            else:
                tk.Misc.tkraise(self._germ_chart)
                self._seed_preview_hint.set('Click the chart to open the corresponding frame')
                self._draw_germ_chart()
        self._seed_render()

    def _draw_germ_chart(self):
        view = self._germ_view.get()
        if view in ('Plate preview', SEED_TABLE_VIEW):
            return
        pid = self._seed_plate_var.get() if view == 'Plate chart' else None
        if pid not in self._germ_chart_cache:
            figure = germination_figure(self.plate_seeds, self.plate_germ, self.plate_meas, pid)
            self._germ_chart_cache[pid] = self._raster_chart(figure) if figure is not None else None
        self._draw_chart_canvas(self._germ_chart, self._germ_chart_cache[pid],
                                'Run germination tracking to see curves')
        self._germ_chart_cursor()

    def _germ_chart_cursor(self):
        chart = self._germ_chart
        chart.delete('frame_cursor')
        frames = self._seed_frames()
        fit = getattr(chart, '_chart_fit', None)
        if not fit or not frames:
            return
        x0, y0, x1, y1, (lo, hi) = fit
        time = frames[min(self._seed_idx, len(frames) - 1)].elapsed_h
        if lo <= time <= hi:
            x = x0 + (time - lo) / (hi - lo) * (x1 - x0)
            chart.create_line(x, y0, x, y1, fill='#dedede', dash=(3, 4), tags='frame_cursor')

    def _germ_chart_click(self, event):
        fit = getattr(self._germ_chart, '_chart_fit', None)
        frames = self._seed_frames()
        if not fit or not frames:
            return
        x0, y0, x1, y1, (lo, hi) = fit
        if x0 <= event.x <= x1 and y0 <= event.y <= y1:
            time = lo + (event.x - x0) / (x1 - x0) * (hi - lo)
            idx = min(range(len(frames)), key=lambda i: abs(frames[i].elapsed_h - time))
            self._seed_slider.set(idx)
            self._seed_idx = idx
            self._germ_view.set('Plate preview')


    def _germ_tree_sel(self, event):
        """Open the selected seed's germination frame in the plate preview."""
        row = self._germ_tree.identify_row(event.y) if event.type == tk.EventType.ButtonPress else ''
        sel = (row,) if row else self._germ_tree.selection()
        if not sel: return
        iid=sel[0]
        try:
            pid,sid_str=iid.rsplit('_',1); sid=int(sid_str)
        except ValueError: return
        germ=self.plate_germ.get(pid,{})
        g=germ.get(sid)
        if g and g.frame_reported is not None:
            frames=self.experiment.plates[pid].frames
            self._seed_idx=min(g.frame_reported,len(frames)-1)
            self._seed_slider.set(self._seed_idx)
            self._germ_view.set('Plate preview')

    # ══════════════════════════════════════════════════════════════════
    # ASSAY EXPORTS
    # ══════════════════════════════════════════════════════════════════
    def _results_dir(self):
        return Path(self.experiment.folder) / 'results'

    @contextmanager
    def _assay_output(self, results, assay, replacement=None, coverage=''):
        results = results.resolve()
        stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
        name = f'{assay} {stamp}'
        out = results / (f'{name} ({coverage})' if coverage else name)
        staging = results / f'.{name}.partial'
        staging.mkdir(parents=True, exist_ok=False)
        try:
            yield staging, out
            if replacement is None:
                staging.rename(out)
            else:
                previous, identity = replacement
                backup = results / f'.{name}.previous'
                if (previous.parent != results or previous.resolve() != previous or previous.is_symlink()
                        or backup.exists()):
                    raise OSError('The previous results folder changed during the save. Save again to review it.')
                previous.rename(backup)
                try:
                    original = backup.stat()
                    if (original.st_dev, original.st_ino, original.st_mtime_ns) != identity:
                        raise OSError('The previous results folder changed during the save. Save again to review it.')
                    staging.rename(out)
                except OSError:
                    backup.rename(previous)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
        finally:
            if staging.exists():
                for path in staging.iterdir():
                    if path.is_file():
                        path.unlink(missing_ok=True)
                staging.rmdir()

    def _save_assay_snapshot(self, assay, write):
        exp = self.experiment
        info = {'Germination assay': self._germ_save_info, 'Growth assay': self._growth_save_info,
                'Growth change assay': self._change_save_info}[assay]
        if assay in self._assay_save_jobs:
            self._assay_save_queue[assay] = exp, write
            return
        self._assay_save_jobs[assay] = exp
        results = self._results_dir()
        info.set('Saving results…')

        def worker():
            try:
                with self._assay_output(results, assay) as (staging, out):
                    write(staging)
            except Exception as exc:
                self.after(0, finish, str(exc))
            else:
                self.after(0, finish, None, out.name)

        def finish(error, folder=''):
            self._assay_save_jobs.pop(assay, None)
            if self.experiment is exp:
                info.set('Saving results failed' if error else f'Results saved to results/{folder}')
                if error:
                    messagebox.showerror('Export failed', error)
            queued = self._assay_save_queue.pop(assay, None)
            if queued and queued[0] is self.experiment:
                self._save_assay_snapshot(assay, queued[1])

        threading.Thread(target=worker, daemon=True).start()

    def _export_all(self):
        if not self.experiment or self._track_job is not None:
            return
        plates = [pid for pid in self.plate_germ if self.plate_seeds.get(pid) and self._tracking_is_current(pid)]
        if not plates:
            return
        session = self._collect_session_data()
        measurements = {pid: self.plate_meas[pid].copy() for pid in plates}
        germination = {pid: self.plate_germ[pid].copy() for pid in plates}
        self._save_assay_snapshot('Germination assay',
                                  lambda out: self._export_worker(out, session, measurements, germination))

    @staticmethod
    def _export_steps(germination):
        """Number of tick() calls _export_worker makes for these plates."""
        return 4 + len(germination)

    @white_chart_exports()
    def _export_worker(self, out, session, measurements, germination, tick=None):
        import pandas as pd
        tick = tick or (lambda: None)
        seeds_by_plate = {pid: session['plate_seeds'][pid] for pid in germination}

        # 1. Germination CSV
        rows=[]
        for pid,seeds in seeds_by_plate.items():
            germ = germination.get(pid, {})
            for s in seeds:
                g=germ.get(s['id'])
                rows.append({
                    'plate_id':     pid,
                    'seed_id':      s['id'],
                    'group_num':    s.get('group_num',''),
                    'genotype':     s.get('genotype',''),
                    'label':        s.get('label',''),
                    't_earliest_h': g.t_earliest_h  if g else None,
                    't_confirmed_h':g.t_confirmed_h if g else None,
                    'germinated':   g.germinated    if g else None,
                    'frame_earliest': g.frame_earliest if g else None,
                    'frame_confirmed':g.frame_confirmed if g else None,
                })
        pd.DataFrame(rows).to_csv(out/'germination_times.csv',index=False)
        tick()

        # 2. Measurements CSV
        rows=[]
        px=max(1.0,session['px_per_cm'])
        for pid,seeds in seeds_by_plate.items():
            meas_plate = measurements.get(pid, {})
            for s in seeds:
                for m in meas_plate.get(s['id'],[]):
                    rows.append({
                        'plate_id':   pid,
                        'seed_id':    s['id'],
                        'group_num':  s.get('group_num',''),
                        'genotype':   s.get('genotype',''),
                        'label':      s.get('label',''),
                        'frame_idx':  m.frame_idx,
                        'elapsed_h':  m.elapsed_h,
                        'mode':       m.mode,
                        'area_px':    None if m.excluded else round(m.area_px,1),
                        'area_cm2':   None if m.excluded else round(getattr(m, 'area_cm2', m.area_px/px**2),6),
                        'perim_px':   None if m.excluded else round(m.perim_px,1),
                        'perim_cm':   None if m.excluded else round(getattr(m, 'perim_cm', m.perim_px/px),6),
                        'convexity':  None if m.excluded else round(m.convexity,4),
                        'eccentricity':None if m.excluded else round(m.eccentricity,4),
                        'white_frac': None if m.excluded else round(m.white_frac,4),
                        'area_rm_px': None if m.excluded else round(m.area_rm,1),
                        'area_rm_cm2':None if m.excluded else round(m.area_rm/px**2,6),
                        'perim_rm_px':None if m.excluded else round(m.perim_rm,1),
                        'perim_rm_cm':None if m.excluded else round(m.perim_rm/px,6),
                        'conv_rm':    None if m.excluded else round(m.conv_rm,4),
                        'measurement_source': getattr(m, 'measurement_source', 'full_resolution'),
                    })
        pd.DataFrame(rows).to_csv(out/'seed_measurements.csv',index=False)
        tick()

        for pid in (None, *sorted(germination)):
            figure = germination_figure(seeds_by_plate, germination, measurements, pid)
            if figure is not None:
                stem = 'kaplan_meier' if pid is None else f'{pid}_germination'
                figure.savefig(out / f'{stem}.png')
                figure.savefig(out / f'{stem}.pdf')
            tick()

        # 4. Session JSON
        session['exported_at'] = datetime.now().isoformat()
        self._write_session(out / 'session.json', session)
        tick()


    def _build_tab6(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text='  5. Growth assay  ')
        self._growth_progress_text = tk.StringVar()
        footer, self._growth_progress = self._progress_footer(tab, self._growth_progress_text)
        self._growth_finfo = tk.StringVar()
        self._growth_save_info = tk.StringVar()
        ttk.Label(footer, textvariable=self._growth_save_info, font=UI_FONT_SM,
                  foreground=ACCENT).pack(side='left', padx=(0, 12))
        ttk.Label(footer, textvariable=self._growth_finfo, font=UI_FONT_SM).pack(side='left')

        pane = ttk.PanedWindow(tab, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=4)
        sidebar = ttk.Frame(pane, padding=(14, 12))
        pane.add(sidebar, weight=0)
        picker = self._step_panel(sidebar, 'Select plate', pady=(0, 18))
        self._growth_plate_var = tk.StringVar()
        self._growth_combo = self._plate_picker(picker, self._growth_plate_var, self._growth_switch_plate)
        groups = self._step_panel(sidebar, 'Adjust groups selection', pady=(0, 12))
        self._growth_group_tree = ttk.Treeview(groups, columns=('Group', 'Seeds'), show='headings', height=4)
        self._growth_group_tree.heading('Group', text='Group')
        self._growth_group_tree.heading('Seeds', text='Seeds')
        self._growth_group_tree.column('Group', width=150, anchor='w')
        self._growth_group_tree.column('Seeds', width=45, anchor='center', stretch=False)
        self._growth_group_tree.pack(fill='x')
        self._growth_group_tree.bind('<Delete>', self._growth_delete_roi)
        self._growth_group_tree.bind('<<TreeviewSelect>>', lambda _event: self._update_growth_remove_button())
        self._growth_remove_btn = ttk.Button(groups, text='Remove selected group',
                                             command=self._growth_delete_roi, state='disabled')
        self._growth_remove_btn.pack(anchor='w', pady=(6, 0))
        settings = self._step_panel(sidebar, 'Trim the time-lapse', pady=(0, 12))
        (frames, self._growth_subset, self._growth_first, self._growth_last,
         self._growth_range_fields, self._growth_subset_btn) = self._build_frame_range(
            settings, self._growth_range_edited)
        frames.pack(fill='x')
        self._growth_save_masks = tk.BooleanVar(value=False)
        ttk.Checkbutton(sidebar, text='Save masks for debugging', variable=self._growth_save_masks,
                        command=self._save_current_growth_masks).pack(anchor='w', pady=(0, 5))
        self._growth_track_btn = RoundedButton(sidebar, text='Track root and shoot growth', primary=True, bg=BG,
                                               command=self._run_growth)
        self._growth_track_btn.pack(fill='x', pady=(0, 10))
        measurements = ttk.Frame(sidebar, style='Card.TFrame', padding=(14, 10))
        measurements.pack(fill='both', expand=True)
        ttk.Label(measurements, text='Seedling measurements', style='SidebarHeading.TLabel').pack(
            anchor='w', pady=(0, 8))
        table = ttk.Frame(measurements, style='Panel.TFrame')
        table.pack(fill='both', expand=True)
        columns = ('Group', 'Seed', 'Primary (cm)', 'Shoot (µm²)')
        self._growth_table = ttk.Treeview(table, columns=columns, show='headings', height=10)
        for column, width in zip(columns, (105, 43, 76, 84)):
            self._growth_table.heading(column, text=column)
            self._growth_table.column(column, width=width, anchor='center')
        scroll = ttk.Scrollbar(table, orient='vertical', command=self._growth_table.yview)
        self._growth_table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self._growth_table.pack(side='left', fill='both', expand=True)

        viewer = ttk.Frame(pane, padding=(4, 2))
        pane.add(viewer, weight=1)
        self._growth_edit_hint = ttk.Label(
            viewer, text='Drag an ROI edge or corner to resize it.',
            font=UI_FONT_SM)
        playback = ttk.Frame(viewer)
        playback.pack(anchor='center', pady=(0, 4))
        self._growth_frame_number = tk.StringVar(value='—')
        self._growth_play_btn, self._growth_slider, self._growth_speed = self._build_playback(
            playback, self._growth_toggle_play, self._growth_slide,
            frame_number=self._growth_frame_number, frame_width=150, speed_width=50)
        self._growth_interior = tk.BooleanVar(value=False)
        self._growth_interior_btn = ttk.Checkbutton(playback, text='Plate interior only',
                                                   variable=self._growth_interior,
                                                   command=self._growth_reset_zoom)
        self._growth_interior_btn.pack(side='left', padx=8)
        self._growth_show_masks = tk.BooleanVar(value=True)
        self._growth_mask_btn = ttk.Checkbutton(playback, text='Show masks', variable=self._growth_show_masks,
                                               command=self._growth_render)
        self._growth_mask_btn.pack(side='left')
        ttk.Label(playback, text='View').pack(side='left', padx=(8, 4))
        self._growth_view = tk.StringVar(value='Plate preview')
        choice = ttk.Combobox(playback, textvariable=self._growth_view, state='readonly',
                              values=('Plate preview', *GROWTH_CHART_VIEWS), width=17, font=UI_FONT)
        choice.pack(side='left')
        choice.bind('<<ComboboxSelected>>', lambda _e: self._growth_render())
        self._growth_legend = ttk.Frame(playback)
        self._growth_legend.pack(side='left', padx=(10, 0))
        for label, color in (('Seed', GROWTH_SEED_COLOR), ('Roots', GROWTH_ROOT_COLOR),
                             ('Shoot', GROWTH_SHOOT_COLOR)):
            ttk.Label(self._growth_legend, text=label, foreground=color, font=UI_FONT_SM).pack(side='left', padx=4)
        self._growth_viewer = tk.Canvas(viewer, bg=BG, highlightthickness=0)
        self._growth_viewer.pack(fill='both', expand=True)
        self._growth_viewer.bind('<Configure>', lambda _e: self._growth_render())
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self._growth_viewer.bind(event, self._growth_scroll)
        self._growth_viewer.bind('<ButtonPress-1>', self._growth_roi_press)
        self._growth_viewer.bind('<B1-Motion>', self._growth_roi_dragged)
        self._growth_viewer.bind('<ButtonRelease-1>', self._growth_roi_release)
        self._growth_zoom = 1.0
        self._growth_pan = (0.0, 0.0)
        self._growth_geometry = None
        self._growth_roi_drag = None

    def _growth_frames(self):
        plate = self.experiment.plates.get(self._growth_plate_var.get()) if self.experiment else None
        return plate.frames if plate else []

    def _growth_switch_plate(self):
        pid = self._growth_plate_var.get()
        self._growth_roi_drag = None
        self._show_growth_range()
        self._refresh_growth_group_tree()
        rows = self._growth_rows.get(pid, [])
        self._growth_idx = rows[0].frame_idx if rows else 0
        self._growth_slider.configure(to=max(0, len(self._growth_frames()) - 1))
        self._growth_slider.set(self._growth_idx)
        self._growth_reset_zoom()
        if not self._growth_job:
            self._refresh_growth_progress()

    def _show_growth_range(self):
        pid = self._growth_plate_var.get()
        frame_count = len(self._growth_frames())
        first, last, enabled = self._frame_range_values(self._growth_ranges, pid, frame_count)
        self._growth_range_plate = None
        self._growth_first.set(first)
        self._growth_last.set(last)
        self._growth_subset.set(enabled)
        self._growth_range_plate = pid
        for field in self._growth_range_fields:
            field.configure(to=max(1, frame_count), state='normal' if enabled and frame_count else 'disabled')

    def _growth_range_edited(self, *_):
        pid = self._growth_range_plate
        if not pid or self._assay_inputs_locked():
            return
        enabled = self._growth_subset.get()
        self._growth_ranges[pid] = self._growth_first.get(), self._growth_last.get(), enabled
        for field in self._growth_range_fields:
            field.configure(state='normal' if enabled and self._growth_frames() else 'disabled')
        self._growth_chart_cache.clear()
        if not self._growth_job:
            self._refresh_growth_progress()
        self._growth_render()

    def _growth_reset_zoom(self):
        self._growth_zoom, self._growth_pan = 1.0, (0.0, 0.0)
        self._growth_render()

    def _growth_slide(self, value):
        self._growth_idx = int(float(value))
        self._growth_render()

    def _growth_toggle_play(self):
        self._growth_playing = not self._growth_playing
        self._growth_play_btn.configure(text='⏸' if self._growth_playing else '▶')
        if self._growth_playing:
            self._growth_tick()

    def _growth_tick(self):
        frames = self._growth_frames()
        if not self._growth_playing or not frames:
            return
        self._growth_idx = (self._growth_idx + 1) % len(frames)
        self._growth_slider.set(self._growth_idx)
        self._growth_render()
        self.after(max(50, 1100 - self._growth_speed.get() * 100), self._growth_tick)

    def _growth_scroll(self, event):
        if self._growth_geometry is not None and self._growth_roi_drag is None:
            updated = _preview_zoom(event, self._growth_viewer, self._growth_zoom, *self._growth_geometry)
            if updated:
                self._growth_zoom, self._growth_pan = updated
                self._growth_render()

    def _growth_rois(self, pid):
        return self._growth_roi_overrides.get(pid, self.plate_rois.get(pid, []))

    def _growth_memberships(self, pid):
        rois = self._growth_rois(pid)
        if pid not in self._growth_roi_overrides:
            by_id = {roi['id']: roi for roi in rois}
            return {seed['id']: by_id[seed['roi_id']] for seed in self.plate_seeds.get(pid, [])
                    if seed.get('roi_id') in by_id}
        memberships = {}
        for seed in self.plate_seeds.get(pid, []):
            point = (float(seed['cx']), float(seed['cy']))
            hits = []
            for roi in rois:
                x, y, w, h = roi['rect']
                if x <= point[0] <= x + w and y <= point[1] <= y + h:
                    corners = roi.get('corners')
                    if corners is None or cv2.pointPolygonTest(np.float32(corners), point, False) >= 0:
                        hits.append(roi)
            if hits:
                memberships[seed['id']] = next((r for r in hits if r['id'] == seed.get('roi_id')), hits[0])
        return memberships

    def _growth_group_names(self, pid):
        seeds = self.plate_seeds.get(pid, [])
        if pid not in self._growth_roi_overrides:
            return {seed['id']: seed.get('genotype') or 'Unassigned' for seed in seeds}
        return {sid: roi['name'] or 'Unassigned' for sid, roi in self._growth_memberships(pid).items()}

    def _relabel_growth_groups(self, pid):
        rows = self._growth_rows.get(pid, [])
        groups = self._growth_group_names(pid)
        if any(groups.get(row.seed_id, row.group) != row.group for row in rows):
            self._growth_rows[pid] = [replace(row, group=groups.get(row.seed_id, row.group)) for row in rows]
            self._growth_chart_cache.clear()

    def _refresh_growth_group_tree(self):
        pid = self._growth_plate_var.get()
        tree = self._growth_group_tree
        selected = tree.selection()
        tree.delete(*tree.get_children())
        memberships = self._growth_memberships(pid)
        rois = self._growth_rois(pid)
        for roi in rois:
            count = sum(r['id'] == roi['id'] for r in memberships.values())
            tree.insert('', 'end', iid=str(roi['id']), values=(roi['name'], count))
        names = [name for sid, name in self._growth_group_names(pid).items() if sid not in memberships]
        for name in sorted(set(names)):
            tree.insert('', 'end', values=(name, names.count(name)))
        if selected and tree.exists(selected[0]):
            tree.selection_set(selected[0])
        elif rois:
            tree.selection_set(str(rois[0]['id']))
        self._update_growth_remove_button()

    def _update_growth_remove_button(self):
        selected = self._growth_group_tree.selection()
        pid = self._growth_plate_var.get()
        enabled = (not self._assay_inputs_locked() and selected
                   and any(str(roi['id']) == selected[0] for roi in self._growth_rois(pid)))
        self._growth_remove_btn.configure(state='normal' if enabled else 'disabled')

    def _growth_editing(self):
        return (not self._assay_inputs_locked()
                and self._growth_view.get() == 'Plate preview'
                and self._growth_geometry is not None)

    def _growth_roi_point(self, event, clamp=False):
        scale, pad, _, size = self._growth_geometry
        ox, oy = self._growth_origin
        if not clamp and not (pad[0] <= event.x < pad[0] + size[0] and pad[1] <= event.y < pad[1] + size[1]):
            return None
        x = (np.clip(event.x, pad[0], pad[0] + size[0]) - ox) / scale
        y = (np.clip(event.y, pad[1], pad[1] + size[1]) - oy) / scale
        return float(x), float(y)

    @staticmethod
    def _growth_roi_handles(rect):
        x, y, w, h = rect
        return (
            ('nw', x, y), ('n', x + w / 2, y), ('ne', x + w, y),
            ('e', x + w, y + h / 2), ('se', x + w, y + h), ('s', x + w / 2, y + h),
            ('sw', x, y + h), ('w', x, y + h / 2),
        )

    def _growth_roi_press(self, event):
        if not self._growth_editing():
            return
        origin = self._growth_roi_point(event)
        if origin is None:
            return
        pid = self._growth_plate_var.get()
        roi, handle = self._roi_hit(self._growth_rois(pid), origin, 7 / self._growth_geometry[0])
        if roi is not None and handle is not None:
            self._growth_roi_drag = (pid, roi, handle, origin, roi['rect'])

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

    def _dropped_rois(self, rois, roi, start, point, rect, scale, title):
        """Apply a finished ROI drag to a copy of rois; None when nothing changed."""
        if max(abs(point[0]-start[0]), abs(point[1]-start[1])) * scale < 3 or min(rect[2:]) < 3:
            return None
        rois = self._copy_rois(rois)
        rect = tuple(round(v) for v in rect)
        if roi is None:
            rid = max((r['id'] for r in rois), default=0) + 1
            name = simpledialog.askstring(title, 'Group name', initialvalue=f'Group {rid}', parent=self)
            if not name or not name.strip():
                return None
            rois.append(dict(id=rid, name=name.strip(), rect=rect, color=ROI_PALETTE[(rid-1) % len(ROI_PALETTE)]))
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

    def _growth_roi_dragged(self, event):
        if not self._growth_editing() or self._growth_roi_drag is None:
            return
        pid, roi, handle, start, _ = self._growth_roi_drag
        rect = self._dragged_rect(roi, handle, start, self._growth_roi_point(event, clamp=True),
                                  self._growth_image_size)
        self._growth_roi_drag = (pid, roi, handle, start, rect)
        self._draw_growth_roi_drag()

    def _growth_roi_release(self, event):
        if not self._growth_editing() or self._growth_roi_drag is None:
            return
        self._growth_roi_dragged(event)
        pid, roi, _, start, rect = self._growth_roi_drag
        self._growth_roi_drag = None
        self._growth_viewer.delete('growth_roi_drag')
        rois = self._dropped_rois(self._growth_rois(pid), roi, start, self._growth_roi_point(event, clamp=True),
                                  rect, self._growth_geometry[0], 'Growth group')
        if rois is not None:
            self._save_growth_rois(pid, rois)

    def _draw_growth_roi_drag(self):
        canvas = self._growth_viewer
        canvas.delete('growth_roi_drag')
        if self._growth_roi_drag is not None and self._growth_geometry is not None:
            x, y, w, h = self._growth_roi_drag[-1]
            scale = self._growth_geometry[0]
            ox, oy = self._growth_origin
            canvas.create_rectangle(ox+x*scale, oy+y*scale, ox+(x+w)*scale, oy+(y+h)*scale,
                                    outline=FG, dash=(4, 3), tags='growth_roi_drag')

    def _save_growth_rois(self, pid, rois):
        if self._assay_inputs_locked():
            return
        previous = self._growth_group_names(pid)
        self._growth_roi_overrides[pid] = rois
        if self._growth_group_names(pid) != previous:
            self._invalidate_growth([pid])
        self._refresh_growth_group_tree()
        self._growth_render()
        self._autosave_session()

    def _growth_delete_roi(self, _event=None):
        if self._assay_inputs_locked():
            return
        selected = self._growth_group_tree.selection()
        if selected:
            pid = self._growth_plate_var.get()
            rois = self._copy_rois(self._growth_rois(pid))
            kept = [roi for roi in rois if str(roi['id']) != selected[0]]
            if len(kept) != len(rois):
                self._save_growth_rois(pid, kept)

    def _growth_render(self):
        canvas = self._growth_viewer
        self._growth_geometry = None
        canvas.delete('all')
        self._growth_table.delete(*self._growth_table.get_children())
        self._update_growth_remove_button()
        pid = self._growth_plate_var.get()
        frames = self._growth_frames()
        self._growth_finfo.set('')
        if not frames:
            self._growth_frame_number.set('—')
            return
        idx = min(self._growth_idx, len(frames) - 1)
        frame = frames[idx]
        self._growth_frame_number.set(str(idx + 1))
        self._growth_finfo.set(f'Frame {idx + 1}/{len(frames)}  {frame.datetime:%Y-%m-%d %H:%M}  '
                               f'[{frame.mode}]  ·  {frame.elapsed_h:.1f} h')
        current = self._growth_results_current(pid)
        for row in self._growth_rows.get(pid, []) if current else []:
            if row.frame_idx == idx:
                root = '—' if row.root_length_cm is None else f'{row.root_length_cm:.3f}'
                shoot = '—' if row.shoot_area_um2 is None else f'{row.shoot_area_um2:,.0f}'
                self._growth_table.insert('', 'end', values=(row.group, row.group_num, root, shoot))
        view = self._growth_view.get()
        preview = view == 'Plate preview'
        self._growth_interior_btn.configure(state='normal' if preview else 'disabled')
        self._growth_mask_btn.configure(state='normal' if preview else 'disabled')
        if preview and not self._assay_inputs_locked():
            if not self._growth_edit_hint.winfo_manager():
                self._growth_edit_hint.pack(before=canvas, pady=(0, 4))
        else:
            self._growth_edit_hint.pack_forget()
            self._growth_roi_drag = None
        if preview and not self._growth_legend.winfo_manager():
            self._growth_legend.pack(side='left', padx=(10, 0))
        elif not preview:
            self._growth_legend.pack_forget()
        if not preview:
            metric = GROWTH_CHART_VIEWS[view]
            key = (pid, metric)
            if current and key not in self._growth_chart_cache:
                rows = [row for other_pid, series in self._growth_rows.items()
                        if self._growth_results_current(other_pid) for row in series]
                self._growth_chart_cache[key] = self._raster_chart(growth_figure(rows, metric, pid))
            chart = self._growth_chart_cache.get(key) if current else None
            self._draw_chart_canvas(canvas, chart, 'Track growth to see curves')
            return
        try:
            image = self._analysis_image(frame, self._analysis_drift(pid))
        except (FileNotFoundError, cv2.error):
            image = None
        if image is None:
            canvas.create_text(16, 16, anchor='nw', fill=FG, text='Frame unavailable for analysis')
            return
        pil, scale, pad, crop, self._growth_pan, (rows, cols) = _preview_geometry(
            image, canvas, self._growth_zoom, self._growth_pan, self._growth_interior.get())
        self._growth_geometry = (scale, pad, crop, pil.size)
        self._growth_image_size = image.shape[1], image.shape[0]
        offset = (-cols.start * scale - crop[0], -rows.start * scale - crop[1])
        self._growth_origin = (pad[0] + offset[0], pad[1] + offset[1])
        draw = ImageDraw.Draw(pil)

        def display_points(points):
            return [tuple(point) for point in (np.asarray(points) * scale + offset)]

        overlays = self._growth_masks.get(pid, {}).get(idx, {}) if current else {}
        if self._growth_show_masks.get():
            self._draw_growth_masks(draw, overlays, display_points)

        editing = self._growth_editing()
        for roi in self._growth_rois(pid):
            x, y, w, h = roi['rect']
            corners = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
            outline = display_points(roi.get('corners', corners))
            draw.line([*outline, outline[0]], fill=roi['color'], width=1)
            if editing:
                for cx, cy in display_points([(x, y) for _, x, y in self._growth_roi_handles(roi['rect'])]):
                    draw.rectangle((cx-3, cy-3, cx+3, cy+3), fill=roi['color'])

        memberships = self._growth_memberships(pid)
        labels = []
        for seed in self.plate_seeds.get(pid, []):
            (cx, cy), = display_points([(seed['cx'], seed['cy'])])
            roi = memberships.get(seed['id'])
            color = roi['color'] if roi else seed.get('color') or GROWTH_SEED_COLOR
            if editing or seed['id'] not in overlays:
                draw.ellipse((cx-3, cy-3, cx+3, cy+3), outline=color)
            labels.append((cx, cy, seed.get('group_num', seed['id']), color))

        canvas._photo = piltk(pil)
        canvas.create_image(*pad, anchor='nw', image=canvas._photo)
        self._draw_seed_numbers(canvas, labels, pad, pil.size, scale)
        self._draw_growth_roi_drag()
        self._update_growth_remove_button()

    @staticmethod
    def _draw_growth_masks(draw, overlays, display_points):
        for overlay in overlays.values():
            for outline in overlay.seed:
                path = display_points(outline)
                draw.line([*path, path[0]], fill=GROWTH_SEED_COLOR, width=1)
            for outline in overlay.shoot:
                path = display_points(outline)
                draw.line([*path, path[0]], fill=BG, width=4)
                draw.line([*path, path[0]], fill=GROWTH_SHOOT_COLOR, width=2)
            for root in (overlay.primary, *overlay.laterals, *overlay.adventitious):
                if len(root) > 1:
                    draw.line(display_points(root), fill=GROWTH_ROOT_COLOR, width=2, joint='curve')

    @staticmethod
    def _draw_seed_numbers(canvas, labels, pad, size, scale):
        """Number each seedling within its group, as the seeds are numbered in Tab 4."""
        offset = max(4, 10 * scale) + 8
        font = (FONT_NAME, 11)
        for x, y, number, color in labels:
            x, y = x + pad[0], y + pad[1] - offset
            if pad[0] <= x < pad[0] + size[0] and pad[1] <= y + offset < pad[1] + size[1]:
                canvas.create_text(x + 1, y + 1, text=str(number), fill='#000000', font=font)
                canvas.create_text(x, y, text=str(number), fill=color, font=font)

    def _invalidate_growth(self, plates=None):
        for pid in list(self._growth_rows) if plates is None else plates:
            self._growth_rows.pop(pid, None)
            self._growth_masks.pop(pid, None)
        self._growth_chart_cache.clear()
        if self._growth_job is not None:
            self._growth_job = None
            self._drift_set_running(self._drift_job is not None)
            self._assay_controls_changed()
        self._refresh_growth_progress()
        if self.nb.index(self.nb.select()) == 4:
            self._growth_render()

    def _refresh_growth_progress(self):
        total = sum(bool(plate.frames) for plate in self.experiment.plates.values()) if self.experiment else 0
        complete = sum(self._growth_results_current(pid) for pid in self._growth_rows)
        self._growth_progress['value'] = 100 if complete else 0
        summary = f'{complete} out of {total} plates processed' if total else ''
        selected = self._growth_plate_var.get()
        if selected in self._growth_rows and not self._growth_results_current(selected):
            summary += ' · selected range changed'
        self._growth_progress_text.set(summary)

    def _growth_frame_window(self, pid, germination):
        frames = self._frames_in_range(pid, self._growth_ranges)
        onset = min((g.frame_reported for g in germination.values()
                     if g.germinated and g.frame_reported is not None), default=None)
        if not frames or onset is None:
            return []
        return frames[max(0, onset - frames[0].frame_idx):]

    def _growth_selected_germination(self, pid, groups):
        return {sid: result for sid, result in self.plate_germ.get(pid, {}).items()
                if sid in groups and result.germinated and result.frame_reported is not None}

    def _growth_results_current(self, pid):
        rows = self._growth_rows.get(pid)
        if not rows or not self.experiment or not self._tracking_is_current(pid):
            return False
        try:
            groups = self._growth_group_names(pid)
            frames = self._growth_frame_window(pid, self._growth_selected_germination(pid, groups))
        except ValueError:
            return False
        return bool(frames and rows[0].frame_idx == frames[0].frame_idx
                    and rows[-1].frame_idx == frames[-1].frame_idx)

    def _run_growth(self):
        if not self.experiment or self._assay_inputs_locked() or self._drift_job:
            return
        if not np.isfinite(self.px_per_cm) or self.px_per_cm <= 0:
            messagebox.showwarning('Scale required', 'Set the scale in Tab 1 before measuring growth.')
            return
        pid = self._growth_plate_var.get()
        groups = self._growth_group_names(pid)
        germ = self._growth_selected_germination(pid, groups)
        if not germ or not self._tracking_is_current(pid):
            messagebox.showinfo('Germination results needed',
                                'Track germination first and include a group with germinated seeds.')
            return
        try:
            frames = self._growth_frame_window(pid, germ)
        except ValueError as exc:
            messagebox.showwarning('Growth frame range', str(exc))
            return
        if not frames:
            messagebox.showinfo('Growth frame range', 'The selected frame range ends before germination.')
            return

        all_frames = self.experiment.plates[pid].frames
        drift = self._analysis_drift(pid)
        reference = all_frames[drift.reference_idx] if drift is not None else frames[0]
        # Excluded seedlings keep their anchors so a touching root is not
        # reassigned to an included neighbor.
        seeds = [dict(seed, genotype=groups.get(seed['id'], 'Unassigned')) for seed in self.plate_seeds[pid]]
        measured = self.plate_meas[pid].copy()
        scale = self.px_per_cm
        job = self._growth_job = object()
        self._drift_set_running(False)
        self._assay_controls_changed()
        self._show_assay_plate(self._growth_progress, self._growth_progress_text, pid)

        def progress(value):
            if self._growth_job is job:
                self._growth_progress['value'] = value

        def images():
            for frame in frames:
                if self._growth_job is not job:
                    return
                try:
                    yield self._analysis_image(frame, drift, full=True)
                except (FileNotFoundError, cv2.error):
                    yield None

        def worker():
            try:
                shape = self._analysis_image(reference, drift).shape
                rows, overlays = track_growth(pid, seeds, germ, measured, frames, images(), shape, scale,
                                              lambda i, n: self.after(0, progress, 100 * (i - 1) / n))
            except Exception as exc:
                self.after(0, lambda error=str(exc): finish(error=error))
            else:
                self.after(0, finish, rows, overlays)

        def finish(rows=None, overlays=None, error=None):
            if self._growth_job is not job:
                return
            self._growth_job = None
            self._drift_set_running(False)
            self._assay_controls_changed()
            if error is not None:
                self._refresh_growth_progress()
                messagebox.showwarning('Growth tracking', f'{pid}: {error}')
                return
            self._growth_rows[pid] = rows
            self._growth_masks[pid] = overlays
            self._growth_chart_cache.clear()
            self._refresh_growth_progress()
            if rows and self._growth_idx < rows[0].frame_idx:
                self._growth_idx = rows[0].frame_idx
                self._growth_slider.set(self._growth_idx)
            self._growth_render()
            self._autosave_session()
            self._autosave_growth()

        threading.Thread(target=worker, daemon=True).start()

    def _autosave_growth(self):
        """Save once every plate with germinated, tracked seeds has current growth results."""
        required = [pid for pid in self._trackable_plates() if self._tracking_is_current(pid)
                    and any(g.germinated and g.frame_reported is not None
                            for g in self.plate_germ.get(pid, {}).values())]
        done = [pid for pid in required if self._growth_results_current(pid)]
        if required and len(done) == len(required):
            self._export_growth()

    def _save_current_growth_masks(self):
        if self._growth_save_masks.get():
            self._export_growth()

    def _export_growth(self):
        if not self.experiment or self._growth_job:
            return
        valid = [pid for pid in self._growth_rows if self._growth_results_current(pid)]
        for pid in valid:
            self._relabel_growth_groups(pid)
        rows = [row for pid in valid for row in self._growth_rows[pid]]
        if not rows:
            return
        scale = self.px_per_cm
        debug_plates = {
            pid: (self.experiment.plates[pid].frames, self._analysis_drift(pid), self._growth_masks[pid])
            for pid in valid if pid in self._growth_masks
        } if self._growth_save_masks.get() else {}

        @white_chart_exports()
        def write_files(folder):
            self._write_rows(folder / 'growth_measurements.csv', [asdict(row) for row in rows])
            for pid in sorted({row.plate_id for row in rows}):
                for metric in GROWTH_METRICS:
                    growth_figure(rows, metric, pid).savefig(folder / f'{pid}_{metric}.png')
            stats = endpoint_statistics(rows)
            if stats:
                self._write_rows(folder / 'growth_endpoint_statistics.csv', stats)
            curve_stats = list(growth_curve_statistics(rows))
            if curve_stats:
                self._write_rows(folder / 'growth_curve_statistics.csv', curve_stats)
            for metric in GROWTH_METRICS:
                growth_figure(rows, metric).savefig(folder / f'all_groups_{metric}.png')
                endpoint_figure(stats, metric).savefig(folder / f'endpoints_{metric}.png')
            if debug_plates:
                bundle = folder / 'growth_masks.zip'
                try:
                    write_growth_debug(bundle, rows, debug_plates, self._analysis_image, scale)
                except (OSError, ValueError, cv2.error) as error:
                    bundle.unlink(missing_ok=True)
                    (folder / 'growth_mask_export_error.txt').write_text(str(error), encoding='utf-8')

        self._save_assay_snapshot('Growth assay', write_files)

    # ══════════════════════════════════════════════════════════════════
    # TAB 6 — GROWTH CHANGE ASSAY (no germination data required)
    # ══════════════════════════════════════════════════════════════════
    def _build_change_tab(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text='  6. Growth change assay  ')
        self._change_progress_text = tk.StringVar()
        footer, self._change_progress = self._progress_footer(tab, self._change_progress_text)
        self._change_finfo = tk.StringVar()
        self._change_status = tk.StringVar()
        self._change_save_info = tk.StringVar()
        ttk.Label(footer, textvariable=self._change_save_info, font=UI_FONT_SM,
                  foreground=ACCENT).pack(side='left', padx=(0, 12))
        ttk.Label(footer, textvariable=self._change_finfo, font=UI_FONT_SM).pack(side='left')
        ttk.Label(footer, textvariable=self._change_status, font=UI_FONT_SM).pack(side='left', padx=8)

        pane = ttk.PanedWindow(tab, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=4)
        sidebar = ttk.Frame(pane, padding=(14, 12))
        pane.add(sidebar, weight=0)

        picker = self._step_panel(sidebar, 'Select plate', spread=True)
        self._change_plate_var = tk.StringVar()
        self._change_combo = self._plate_picker(picker, self._change_plate_var, self._change_switch_plate)

        frames = self._step_panel(sidebar, 'Trim the time-lapse', spread=True)
        (ranges, self._change_subset, self._change_first, self._change_last,
         self._change_range_fields, self._change_subset_btn) = self._build_frame_range(
            frames, self._change_range_edited)
        ranges.pack(fill='x')

        groups = self._step_panel(sidebar, 'Test groups', spread=True)
        # "Edit ROIs" is only an edit mode. Once a plate's ROIs are adjusted, the
        # adjusted ROIs are kept (also after unticking) until they are reset.
        self._change_adjust_var = tk.BooleanVar(value=False)
        edit_row = ttk.Frame(groups, style='Panel.TFrame')
        edit_row.pack(fill='x', pady=(0, 4))
        self._change_adjust_btn = ttk.Checkbutton(
            edit_row, text='Edit ROIs', variable=self._change_adjust_var,
            command=self._change_edit_toggled, style='Panel.TCheckbutton')
        self._change_adjust_btn.pack(side='left')
        self._change_reset_rois_btn = ttk.Button(edit_row, text='Reset to Tab 3 ROIs',
                                                 command=self._change_reset_rois, state='disabled')
        self._change_reset_rois_btn.pack(side='right')
        self._change_roi_source = tk.StringVar()
        ttk.Label(groups, textvariable=self._change_roi_source, style='Sidebar.TLabel').pack(
            anchor='w', pady=(0, 6))
        self._change_group_tree = ttk.Treeview(groups, columns=('Group', 'Seedlings'), show='headings', height=3)
        self._change_group_tree.heading('Group', text='Group')
        self._change_group_tree.heading('Seedlings', text='Seedlings')
        self._change_group_tree.column('Group', width=165, anchor='w')
        self._change_group_tree.column('Seedlings', width=80, anchor='center', stretch=False)
        self._change_group_tree.pack(fill='x')
        self._change_group_tree.bind('<Double-1>', self._change_rename_roi)
        self._change_group_tree.bind('<F2>', self._change_rename_roi)
        self._change_group_tree.bind('<Delete>', self._change_delete_roi)
        self._change_detect_btn = RoundedButton(groups, text='Redetect seedlings', bg=PANEL, height=34,
                                                command=self._change_redetect)
        self._change_detect_btn.pack(fill='x', pady=(8, 0))

        treatment = self._step_panel(sidebar, 'Treatment start', spread=True)
        row = ttk.Frame(treatment, style='Panel.TFrame')
        row.pack(fill='x')
        ttk.Label(row, text='Frame', style='Panel.TLabel').pack(side='left')
        self._change_treat_var = tk.StringVar(value='1')
        self._change_treat_plate = None
        self._change_treat_field = ttk.Spinbox(row, from_=1, to=1, width=5, font=UI_FONT,
                                               textvariable=self._change_treat_var)
        self._change_treat_field.pack(side='left', padx=(6, 8))
        self._change_treat_here = RoundedButton(row, text='Use shown frame', bg=PANEL, height=34,
                                                command=self._change_use_current_frame)
        self._change_treat_here.pack(side='left', fill='x', expand=True)
        self._change_treat_info = tk.StringVar()
        ttk.Label(treatment, textvariable=self._change_treat_info, style='Sidebar.TLabel',
                  wraplength=265, justify='left').pack(anchor='w', pady=(6, 0))
        self._change_treat_var.trace_add('write', self._change_treatment_edited)
        self._change_track_btn = RoundedButton(treatment, text='Track growth change', primary=True, bg=PANEL,
                                               command=self._run_change)
        self._change_track_btn.pack(fill='x', pady=(10, 0))

        viewer = ttk.Frame(pane, padding=(4, 2))
        pane.add(viewer, weight=1)
        self._change_hint = tk.StringVar()
        ttk.Label(viewer, textvariable=self._change_hint, foreground=ACCENT, font=UI_FONT_SM,
                  anchor='center').pack(fill='x', pady=(0, 4))
        controls = ttk.Frame(viewer)
        controls.pack(anchor='center', pady=(0, 4))
        self._change_image_controls = ttk.Frame(controls)
        self._change_image_controls.pack(side='left')
        self._change_frame_number = tk.StringVar(value='—')
        self._change_play_btn, self._change_slider, self._change_speed = self._build_playback(
            self._change_image_controls, self._change_toggle_play, self._change_slide,
            frame_number=self._change_frame_number, frame_width=150, speed_width=50)
        self._change_interior = tk.BooleanVar(value=False)
        self._change_interior_btn = ttk.Checkbutton(self._change_image_controls, text='Plate interior only',
                                                    variable=self._change_interior,
                                                    command=self._change_reset_zoom)
        self._change_interior_btn.pack(side='left', padx=8)
        self._change_show_masks = tk.BooleanVar(value=True)
        self._change_mask_btn = ttk.Checkbutton(self._change_image_controls, text='Show masks',
                                                variable=self._change_show_masks, command=self._change_render)
        self._change_mask_btn.pack(side='left')
        self._change_show_label = ttk.Label(controls, text='Show')
        self._change_show_label.pack(side='left', padx=(8, 4))
        self._change_view = tk.StringVar(value='Plate preview')
        choice = ttk.Combobox(controls, textvariable=self._change_view, state='readonly', width=24, font=UI_FONT,
                              values=('Plate preview', SEEDLING_TABLE_VIEW, *CHANGE_CHART_VIEWS))
        choice.pack(side='left')
        choice.bind('<<ComboboxSelected>>', lambda _e: self._change_view_changed())
        self._change_means = tk.BooleanVar(value=False)
        self._change_means_btn = ttk.Checkbutton(controls, text='All plates · group means',
                                                 variable=self._change_means, command=self._change_render)

        body = ttk.Frame(viewer)
        body.pack(fill='both', expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self._change_table_frame = ttk.Frame(body)
        self._change_table_frame.grid(row=0, column=0, sticky='nsew')
        columns = ('Group', 'Seedling', 'Primary (cm)', 'Δ Primary', 'Lateral (cm)', 'Δ Lateral',
                   'Shoot (µm²)', 'Δ Shoot')
        self._change_table = ttk.Treeview(self._change_table_frame, columns=columns, show='headings')
        for column, width in zip(columns, (190, 85, 115, 100, 115, 100, 120, 110)):
            self._change_table.heading(column, text=column)
            self._change_table.column(column, width=width, anchor='w' if column == 'Group' else 'center')
        scroll = ttk.Scrollbar(self._change_table_frame, orient='vertical', command=self._change_table.yview)
        self._change_table.configure(yscrollcommand=scroll.set)
        self._change_table.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        self._change_viewer = tk.Canvas(body, bg=BG, highlightthickness=0)
        self._change_viewer.grid(row=0, column=0, sticky='nsew')
        self._change_viewer.bind('<Configure>', lambda _e: self._change_render())
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self._change_viewer.bind(event, self._change_scroll)
        self._change_viewer.bind('<ButtonPress-1>', self._change_press)
        self._change_viewer.bind('<B1-Motion>', self._change_drag)
        self._change_viewer.bind('<ButtonRelease-1>', self._change_release)
        self._change_viewer.bind('<Button-3>', self._change_rclick)
        self._change_zoom = 1.0
        self._change_pan = (0.0, 0.0)
        self._change_geometry = None
        self._change_roi_drag = None
        self._change_resave_job = None
        self._change_view_changed()

    # ── Plate, frames and ROIs ────────────────────────────────────────
    def _change_plate_frames(self):
        plate = self.experiment.plates.get(self._change_plate_var.get()) if self.experiment else None
        return plate.frames if plate else []

    def _change_plates(self):
        """Plates in the growth change assay: every plate with frames and test groups."""
        if not self.experiment:
            return []
        return [pid for pid, plate in sorted(self.experiment.plates.items())
                if plate.frames and self._change_rois(pid)]

    def _change_rois(self, pid):
        """Adjusted ROIs once a plate has any, otherwise the Tab 3 ROIs."""
        if pid in self._change_roi_overrides:
            return self._change_roi_overrides[pid]
        return self.plate_rois.get(pid, [])

    @staticmethod
    def _roi_contains(roi, point):
        x, y, w, h = roi['rect']
        if not (x <= point[0] <= x + w and y <= point[1] <= y + h):
            return False
        corners = roi.get('corners')
        return corners is None or cv2.pointPolygonTest(np.float32(corners), point, False) >= 0

    def _change_switch_plate(self, reset_frame=True):
        pid = self._change_plate_var.get()
        self._change_roi_drag = None
        self._show_change_range()
        self._show_change_treatment()
        if pid and self.experiment:
            self._change_ensure_seeds(pid)
            self._change_assign_groups(pid)
        self._refresh_change_group_tree()
        frames = self._change_plate_frames()
        self._change_slider.configure(to=max(0, len(frames) - 1))
        if reset_frame:
            treat = self._change_treatment_frame(pid) if pid else None
            self._change_idx = treat.frame_idx if treat else 0
            self._change_zoom, self._change_pan = 1.0, (0.0, 0.0)
        self._change_slider.set(self._change_idx)
        self._change_status.set('')
        if not self._change_job:
            self._refresh_change_progress()
        self._change_render()

    def _show_change_range(self):
        pid = self._change_plate_var.get()
        frame_count = len(self._change_plate_frames())
        first, last, enabled = self._frame_range_values(self._change_ranges, pid, frame_count)
        self._change_range_plate = None
        self._change_first.set(first)
        self._change_last.set(last)
        self._change_subset.set(enabled)
        self._change_range_plate = pid
        for field in self._change_range_fields:
            field.configure(to=max(1, frame_count), state='normal' if enabled and frame_count else 'disabled')

    def _change_range_edited(self, *_):
        # Tab 6 setup stays editable while another plate is tracked: a running job
        # works on its own copies, and edits are stored for the plate they belong to.
        pid = self._change_range_plate
        if not pid:
            return
        enabled = self._change_subset.get()
        self._change_ranges[pid] = self._change_first.get(), self._change_last.get(), enabled
        for field in self._change_range_fields:
            field.configure(state='normal' if enabled and self._change_plate_frames() else 'disabled')
        self._change_chart_cache.clear()
        self._show_change_treatment()
        self._refresh_change_progress()
        self._change_render()
        self._schedule_change_resave()

    def _change_edit_toggled(self):
        self._change_roi_drag = None
        self._change_render()

    def _change_reset_rois(self):
        pid = self._change_plate_var.get()
        if pid not in self._change_roi_overrides:
            return
        if not messagebox.askyesno('Reset test groups',
                                   f'Discard the adjusted ROIs on {pid} and use the Tab 3 ROIs again?'):
            return
        del self._change_roi_overrides[pid]
        self._change_roi_drag = None
        self._change_rois_changed(pid)

    def _change_rois_changed(self, pid):
        self._change_ensure_seeds(pid)
        self._change_assign_groups(pid)
        self._change_chart_cache.clear()
        self._refresh_change_group_tree()
        self._refresh_change_progress()
        self._change_render()
        self._autosave_session()

    def _save_change_rois(self, pid, rois):
        self._change_roi_overrides[pid] = rois
        self._change_rois_changed(pid)

    def _refresh_change_group_tree(self):
        pid = self._change_plate_var.get()
        adjusted = pid in self._change_roi_overrides
        self._change_roi_source.set('Using adjusted ROIs' if adjusted else 'Using Tab 3 ROIs' if pid else '')
        self._change_reset_rois_btn.configure(state='normal' if adjusted else 'disabled')
        tree = self._change_group_tree
        tree.delete(*tree.get_children())
        seeds = self._change_seeds.get(pid, [])
        for roi in self._change_rois(pid):
            tree.insert('', 'end', iid=str(roi['id']),
                        values=(roi['name'], sum(s.get('roi_id') == roi['id'] for s in seeds)))
        outside = sum(s.get('roi_id') is None for s in seeds)
        if outside:
            tree.insert('', 'end', values=('Outside groups (not tracked)', outside))

    def _change_rename_roi(self, event):
        if not self._change_editing():
            return
        selected = self._change_group_tree.selection()
        rid = self._change_group_tree.identify_row(event.y) if event.type == tk.EventType.ButtonPress else (
            selected[0] if selected else '')
        pid = self._change_plate_var.get()
        rois = self._copy_rois(self._change_rois(pid))
        roi = next((r for r in rois if str(r['id']) == rid), None)
        if roi is not None:
            name = simpledialog.askstring('Rename test group', 'Group name', initialvalue=roi['name'], parent=self)
            if name and name.strip():
                roi['name'] = name.strip()
                self._save_change_rois(pid, rois)

    def _change_delete_roi(self, _event):
        if not self._change_editing():
            return
        selected = self._change_group_tree.selection()
        if selected:
            pid = self._change_plate_var.get()
            rois = self._copy_rois(self._change_rois(pid))
            kept = [roi for roi in rois if str(roi['id']) != selected[0]]
            if len(kept) != len(rois):
                self._save_change_rois(pid, kept)

    # ── Seedlings ────────────────────────────────────────────────────
    def _change_ensure_seeds(self, pid):
        """Reuse Tab 4 seed positions when available, otherwise detect seedlings in the ROIs."""
        if pid in self._change_seeds or not self._change_rois(pid):
            return
        source = self.plate_seeds.get(pid)
        if source:
            seeds = [{key: seed[key] for key in ('id', 'cx', 'cy', 'diameter_px', 'roi_id', 'group_num')
                      if key in seed} for seed in source]
        else:
            seeds = self._change_detect_seeds(pid)
        self._change_seeds[pid] = seeds

    def _change_detect_seeds(self, pid):
        rois = self._change_rois(pid)
        try:
            frames = self._frames_in_range(pid, self._change_ranges)
        except ValueError:
            frames = self.experiment.plates[pid].frames
        drift = self._analysis_drift(pid)
        for frame in sorted(frames[:12], key=lambda f: f.mode != 'day'):
            try:
                image = self._analysis_image(frame, drift)
            except (FileNotFoundError, cv2.error):
                continue
            if image is not None:
                break
        else:
            return []
        seeds = []
        for roi in rois:
            found = detect_seedlings_in_roi(image, roi['rect'], frame.mode)
            seeds.extend(dict(cx=s['cx'], cy=s['cy'], diameter_px=s['diameter_px'], roi_id=roi['id'])
                         for s in found if self._roi_contains(roi, (s['cx'], s['cy'])))
        for sid, seed in enumerate(seeds, 1):
            seed['id'] = sid
        return seeds

    def _change_assign_groups(self, pid):
        """Assign each seedling to the ROI containing it and number it within its group."""
        rois = self._change_rois(pid)
        seeds = self._change_seeds.get(pid, [])
        for seed in seeds:
            point = (float(seed['cx']), float(seed['cy']))
            hits = [roi for roi in rois if self._roi_contains(roi, point)]
            roi = next((r for r in hits if r['id'] == seed.get('roi_id')), hits[0] if hits else None)
            if roi is None or roi['id'] != seed.get('roi_id'):
                seed.pop('group_num', None)
            seed['roi_id'] = roi['id'] if roi else None
            seed['genotype'] = roi['name'] if roi else 'Unassigned'
            seed['color'] = roi['color'] if roi else FG
        for roi_id in {seed['roi_id'] for seed in seeds}:
            members = [seed for seed in seeds if seed['roi_id'] == roi_id]
            used = set()
            for seed in members:
                number = seed.get('group_num')
                if isinstance(number, int) and number > 0 and number not in used:
                    used.add(number)
                else:
                    seed.pop('group_num', None)
            number = 1
            for seed in sorted((s for s in members if 'group_num' not in s),
                               key=lambda s: (round(s['cy'] / 15), s['cx'])):
                while number in used:
                    number += 1
                seed['group_num'] = number
                used.add(number)

    def _change_inside(self, pid):
        """Seedlings inside the test-group ROIs: these are tracked."""
        return [seed for seed in self._change_seeds.get(pid, []) if seed.get('roi_id') is not None]

    def _change_redetect(self):
        pid = self._change_plate_var.get()
        if not pid or not self.experiment:
            return
        if not self._change_rois(pid):
            messagebox.showinfo('Test groups needed', 'Draw test groups for this plate in Tab 3 first.')
            return
        if self._change_seeds.get(pid) and not messagebox.askyesno(
                'Redetect seedlings', f'Replace the seedling positions on {pid}?'):
            return
        self._change_seeds[pid] = self._change_detect_seeds(pid)
        self._change_seeds_changed(pid, f'Detected {len(self._change_seeds[pid])} seedlings on {pid}.')

    def _change_seeds_changed(self, pid, message):
        self._change_assign_groups(pid)
        self._change_chart_cache.clear()
        self._refresh_change_group_tree()
        self._refresh_change_progress()
        self._change_render()
        self._autosave_session()
        self._change_status.set(message)

    # ── Treatment start ──────────────────────────────────────────────
    def _change_treatment_frame(self, pid):
        """Treatment frame for a plate; it must lie within the selected frame range."""
        if not self.experiment or pid not in self.experiment.plates:
            return None
        try:
            frames = self._frames_in_range(pid, self._change_ranges)
        except ValueError:
            return None
        if not frames:
            return None
        number = self._change_treatment.get(pid, frames[0].frame_idx + 1)
        return next((f for f in frames if f.frame_idx + 1 == number), None)

    def _show_change_treatment(self):
        pid = self._change_plate_var.get()
        self._change_treat_plate = None
        try:
            window = self._frames_in_range(pid, self._change_ranges) if pid and self.experiment else []
        except ValueError:
            window = []
        default = window[0].frame_idx + 1 if window else 1
        self._change_treat_var.set(str(self._change_treatment.get(pid, default)))
        self._change_treat_field.configure(from_=1, to=max(1, len(self._change_plate_frames())))
        self._change_treat_plate = pid or None
        self._update_change_treat_info()

    def _update_change_treat_info(self):
        pid = self._change_plate_var.get()
        treat = self._change_treatment_frame(pid) if pid else None
        if treat is None:
            self._change_treat_info.set('Choose a frame inside the selected frame range.' if pid else '')
        else:
            self._change_treat_info.set(f'{treat.datetime:%Y-%m-%d %H:%M} [{treat.mode}] becomes 0 h. '
                                        'Earlier frames get negative times.')

    def _change_treatment_edited(self, *_):
        pid = self._change_treat_plate
        if not pid:
            return
        try:
            number = int(self._change_treat_var.get())
        except ValueError:
            return
        if self._change_treatment.get(pid) == number:
            return
        self._change_treatment[pid] = number
        self._change_chart_cache.clear()
        self._update_change_treat_info()
        self._change_render()
        self._schedule_change_resave()

    def _schedule_change_resave(self):
        """Save the session (and complete results) shortly after the last Tab 6 setting change."""
        if self._change_resave_job is not None:
            self.after_cancel(self._change_resave_job)
        self._change_resave_job = self.after(2500, self._resave_change)

    def _resave_change(self):
        self._change_resave_job = None
        if self.experiment:
            self._autosave_session()
            if self._change_job is None:
                self._autosave_change()

    def _change_use_current_frame(self):
        if self._change_plate_frames():
            self._change_treat_var.set(str(self._change_idx + 1))

    # ── Results state ────────────────────────────────────────────────
    def _change_results_current(self, pid):
        rows, signature = self._change_rows.get(pid), self._change_signature.get(pid)
        if rows is None or signature is None or not self.experiment:
            return False
        try:
            frames = self._frames_in_range(pid, self._change_ranges)
        except ValueError:
            return False
        if not frames or signature['range'] != (frames[0].frame_idx, frames[-1].frame_idx):
            return False
        tracked = signature['seeds']
        return all(tracked.get(s['id']) == (round(float(s['cx']), 3), round(float(s['cy']), 3))
                   for s in self._change_inside(pid))

    def _change_current_rows(self, pid):
        """Tracked rows of seedlings still inside the ROIs, labelled with their current group."""
        seeds = {seed['id']: seed for seed in self._change_inside(pid)}
        return [replace(row, group=seeds[row.seed_id]['genotype'], group_num=seeds[row.seed_id]['group_num'])
                for row in self._change_rows.get(pid, []) if row.seed_id in seeds]

    def _change_values(self, plates):
        key = ('values', tuple(plates))
        if key not in self._change_chart_cache:
            treatment, rows = {}, []
            for pid in plates:
                treat = self._change_treatment_frame(pid)
                if treat is None or not self._change_results_current(pid):
                    continue
                treatment[pid] = treat.elapsed_h
                rows.extend(self._change_current_rows(pid))
            self._change_chart_cache[key] = growth_changes(rows, treatment)
        return self._change_chart_cache[key]

    def _invalidate_change(self, plates=None):
        for pid in list(self._change_rows) if plates is None else plates:
            self._change_rows.pop(pid, None)
            self._change_masks.pop(pid, None)
            self._change_signature.pop(pid, None)
        self._change_chart_cache.clear()
        if self._change_job is not None:
            self._change_job = None
            self._drift_set_running(self._drift_job is not None)
            self._assay_controls_changed()
        self._refresh_change_progress()
        if self.nb.index(self.nb.select()) == 5:
            self._change_render()

    def _refresh_change_progress(self):
        if self._change_job is not None:
            return
        required = self._change_plates()
        complete = sum(self._change_results_current(pid) for pid in required)
        self._change_progress['value'] = 100 * complete / len(required) if required else 0
        summary = f'{complete} out of {len(required)} plates processed' if required else ''
        selected = self._change_plate_var.get()
        if selected in self._change_rows and not self._change_results_current(selected):
            summary += ' · settings changed, track again'
        self._change_progress_text.set(summary)

    # ── Viewer ───────────────────────────────────────────────────────
    def _change_view_changed(self):
        view = self._change_view.get()
        chart = view in CHANGE_CHART_VIEWS
        if chart:
            self._change_image_controls.pack_forget()
            self._change_playing = False
            self._change_play_btn.configure(text='▶')
            if not self._change_means_btn.winfo_manager():
                self._change_means_btn.pack(side='left', padx=(10, 0))
            self._change_hint.set('Click the chart to open the corresponding frame')
        else:
            self._change_means_btn.pack_forget()
            if not self._change_image_controls.winfo_manager():
                self._change_image_controls.pack(before=self._change_show_label, side='left')
        preview = view == 'Plate preview'
        for widget in (self._change_interior_btn, self._change_mask_btn):
            widget.configure(state='normal' if preview else 'disabled')
        if view == SEEDLING_TABLE_VIEW:
            tk.Misc.tkraise(self._change_table_frame)
            self._change_hint.set('Values at the frame shown, and their change since the treatment frame')
        else:
            tk.Misc.tkraise(self._change_viewer)
        self._change_render()

    def _change_editing(self):
        return (self._change_adjust_var.get()
                and self._change_view.get() == 'Plate preview' and self._change_geometry is not None)

    def _change_render(self):
        canvas = self._change_viewer
        self._change_geometry = None
        canvas.delete('all')
        pid = self._change_plate_var.get()
        frames = self._change_plate_frames()
        self._change_finfo.set('')
        view = self._change_view.get()
        if view == 'Plate preview':
            self._change_hint.set(
                'Drag an ROI edge or corner to resize it, inside to move it, or on empty space to add a group'
                if self._change_adjust_var.get()
                else 'Left-click a seedling to remove it · Right-click to add one')
        if not frames:
            self._change_frame_number.set('—')
            self._change_table.delete(*self._change_table.get_children())
            return
        idx = min(self._change_idx, len(frames) - 1)
        frame = frames[idx]
        treat = self._change_treatment_frame(pid)
        self._change_frame_number.set(str(idx + 1))
        relative = f'  ·  {frame.elapsed_h - treat.elapsed_h:+.1f} h from treatment' if treat else ''
        self._change_finfo.set(f'Frame {idx + 1}/{len(frames)}  {frame.datetime:%Y-%m-%d %H:%M}  '
                               f'[{frame.mode}]  ·  {frame.elapsed_h:.1f} h{relative}')
        current = self._change_results_current(pid)
        if view == SEEDLING_TABLE_VIEW:
            self._change_fill_table(pid, frame, current)
            return
        if view in CHANGE_CHART_VIEWS:
            metric = CHANGE_CHART_VIEWS[view]
            means = self._change_means.get()
            key = ('chart', None if means else pid, metric)
            if key not in self._change_chart_cache:
                changes = self._change_values(self._change_plates() if means else [pid])
                self._change_chart_cache[key] = (self._raster_chart(change_figure(changes, metric,
                                                                                  None if means else pid))
                                                 if changes else None)
            self._draw_chart_canvas(canvas, self._change_chart_cache[key], 'Track growth change to see curves')
            self._change_chart_cursor(frame, treat)
            return
        try:
            image = self._analysis_image(frame, self._analysis_drift(pid))
        except (FileNotFoundError, cv2.error):
            image = None
        if image is None:
            canvas.create_text(16, 16, anchor='nw', fill=FG, text='Frame unavailable for analysis')
            return
        pil, scale, pad, crop, self._change_pan, (rows, cols) = _preview_geometry(
            image, canvas, self._change_zoom, self._change_pan, self._change_interior.get())
        self._change_geometry = (scale, pad, crop, pil.size)
        self._change_image_size = image.shape[1], image.shape[0]
        offset = (-cols.start * scale - crop[0], -rows.start * scale - crop[1])
        self._change_origin = (pad[0] + offset[0], pad[1] + offset[1])
        draw = ImageDraw.Draw(pil)

        def display_points(points):
            return [tuple(point) for point in (np.asarray(points) * scale + offset)]

        inside = {seed['id'] for seed in self._change_inside(pid)}
        overlays = self._change_masks.get(pid, {}).get(frame.frame_idx, {}) if current else {}
        overlays = {sid: overlay for sid, overlay in overlays.items() if sid in inside}
        if self._change_show_masks.get():
            self._draw_growth_masks(draw, overlays, display_points)
        editing = self._change_editing()
        for roi in self._change_rois(pid):
            x, y, w, h = roi['rect']
            outline = display_points(roi.get('corners', [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]))
            draw.line([*outline, outline[0]], fill=roi['color'], width=1)
            if editing:
                for cx, cy in display_points([(x, y) for _, x, y in self._growth_roi_handles(roi['rect'])]):
                    draw.rectangle((cx-3, cy-3, cx+3, cy+3), fill=roi['color'])
        labels = []
        for seed in self._change_seeds.get(pid, []):
            (cx, cy), = display_points([(seed['cx'], seed['cy'])])
            color = seed.get('color') or FG
            if seed['id'] not in overlays:
                draw.ellipse((cx-3, cy-3, cx+3, cy+3), outline=color)
            if seed['id'] in inside:
                labels.append((cx, cy, seed['group_num'], color))
        canvas._photo = piltk(pil)
        canvas.create_image(*pad, anchor='nw', image=canvas._photo)
        self._draw_seed_numbers(canvas, labels, pad, pil.size, scale)
        self._draw_change_roi_drag()

    def _change_fill_table(self, pid, frame, current):
        table = self._change_table
        table.delete(*table.get_children())
        values = ({item['seed_id']: item for item in self._change_values([pid])
                   if item['frame_idx'] == frame.frame_idx} if current else {})

        def text(value, pattern):
            return '—' if value is None else format(value, pattern)

        for seed in sorted(self._change_inside(pid), key=lambda s: (s['genotype'], s['group_num'])):
            item = values.get(seed['id'], {})
            table.insert('', 'end', values=(
                seed['genotype'], seed['group_num'],
                text(item.get('root_length_cm'), '.3f'), text(item.get('root_length_cm_change'), '+.3f'),
                text(item.get('lateral_root_length_cm'), '.3f'),
                text(item.get('lateral_root_length_cm_change'), '+.3f'),
                text(item.get('shoot_area_um2'), ',.0f'), text(item.get('shoot_area_um2_change'), '+,.0f')))

    def _change_chart_cursor(self, frame, treat):
        canvas = self._change_viewer
        canvas.delete('frame_cursor')
        fit = getattr(canvas, '_chart_fit', None)
        if not fit or treat is None:
            return
        x0, y0, x1, y1, (lo, hi) = fit
        time = frame.elapsed_h - treat.elapsed_h
        if lo <= time <= hi:
            x = x0 + (time - lo) / (hi - lo) * (x1 - x0)
            canvas.create_line(x, y0, x, y1, fill='#dedede', dash=(3, 4), tags='frame_cursor')

    def _change_chart_click(self, event):
        fit = getattr(self._change_viewer, '_chart_fit', None)
        frames = self._change_plate_frames()
        treat = self._change_treatment_frame(self._change_plate_var.get())
        if not fit or not frames or treat is None:
            return
        x0, y0, x1, y1, (lo, hi) = fit
        if x0 <= event.x <= x1 and y0 <= event.y <= y1:
            time = treat.elapsed_h + lo + (event.x - x0) / (x1 - x0) * (hi - lo)
            self._change_idx = min(range(len(frames)), key=lambda i: abs(frames[i].elapsed_h - time))
            self._change_slider.set(self._change_idx)
            self._change_view.set('Plate preview')
            self._change_view_changed()

    def _change_reset_zoom(self):
        self._change_zoom, self._change_pan = 1.0, (0.0, 0.0)
        self._change_render()

    def _change_slide(self, value):
        self._change_idx = int(float(value))
        self._change_render()

    def _change_toggle_play(self):
        self._change_playing = not self._change_playing
        self._change_play_btn.configure(text='⏸' if self._change_playing else '▶')
        if self._change_playing:
            self._change_tick()

    def _change_tick(self):
        frames = self._change_plate_frames()
        if not self._change_playing or not frames:
            return
        self._change_idx = (self._change_idx + 1) % len(frames)
        self._change_slider.set(self._change_idx)
        self._change_render()
        self.after(max(50, 1100 - self._change_speed.get() * 100), self._change_tick)

    def _change_scroll(self, event):
        if self._change_geometry is not None and self._change_roi_drag is None:
            updated = _preview_zoom(event, self._change_viewer, self._change_zoom, *self._change_geometry)
            if updated:
                self._change_zoom, self._change_pan = updated
                self._change_render()

    # ── Mouse: ROI editing and seedling corrections ──────────────────
    def _change_point(self, event, clamp=False):
        scale, pad, _, size = self._change_geometry
        ox, oy = self._change_origin
        if not clamp and not (pad[0] <= event.x < pad[0] + size[0] and pad[1] <= event.y < pad[1] + size[1]):
            return None
        x = (np.clip(event.x, pad[0], pad[0] + size[0]) - ox) / scale
        y = (np.clip(event.y, pad[1], pad[1] + size[1]) - oy) / scale
        return float(x), float(y)

    def _change_press(self, event):
        if self._change_view.get() in CHANGE_CHART_VIEWS:
            self._change_chart_click(event)
            return
        if self._change_geometry is None:
            return
        point = self._change_point(event)
        if point is None:
            return
        pid = self._change_plate_var.get()
        if self._change_editing():
            roi, handle = self._roi_hit(self._change_rois(pid), point, 7 / self._change_geometry[0])
            self._change_roi_drag = (pid, roi, handle, point, roi['rect'] if roi else (*point, 0, 0))
            return
        seeds = self._change_seeds.get(pid, [])
        radius = max(10, 4 / self._change_geometry[0])
        hits = [s for s in seeds if (s['cx'] - point[0]) ** 2 + (s['cy'] - point[1]) ** 2 <= radius ** 2]
        if hits:
            target = min(hits, key=lambda s: (s['cx'] - point[0]) ** 2 + (s['cy'] - point[1]) ** 2)
            self._change_seeds[pid] = [s for s in seeds if s is not target]
            label = f'{target["genotype"]} #{target.get("group_num", target["id"])}'
            self._change_seeds_changed(pid, f'Removed seedling {label} from {pid}.')

    def _change_rclick(self, event):
        if (self._change_view.get() != 'Plate preview' or self._change_geometry is None
                or self._change_editing()):
            return
        point = self._change_point(event)
        pid = self._change_plate_var.get()
        if point is None or not pid:
            return
        seeds = self._change_seeds.setdefault(pid, [])
        diameter = float(np.median([s.get('diameter_px', 5.0) for s in seeds])) if seeds else 5.0
        seeds.append(dict(id=max((s['id'] for s in seeds), default=0) + 1, cx=point[0], cy=point[1],
                          diameter_px=diameter))
        self._change_seeds_changed(pid, f'Added a seedling to {pid}. Track growth change again to include it.')

    def _change_drag(self, event):
        if not self._change_editing() or self._change_roi_drag is None:
            return
        pid, roi, handle, start, _ = self._change_roi_drag
        rect = self._dragged_rect(roi, handle, start, self._change_point(event, clamp=True),
                                  self._change_image_size)
        self._change_roi_drag = (pid, roi, handle, start, rect)
        self._draw_change_roi_drag()

    def _change_release(self, event):
        if not self._change_editing() or self._change_roi_drag is None:
            return
        self._change_drag(event)
        pid, roi, _, start, rect = self._change_roi_drag
        self._change_roi_drag = None
        self._change_viewer.delete('change_roi_drag')
        rois = self._dropped_rois(self._change_rois(pid), roi, start, self._change_point(event, clamp=True),
                                  rect, self._change_geometry[0], 'Test group')
        if rois is not None:
            self._save_change_rois(pid, rois)

    def _draw_change_roi_drag(self):
        canvas = self._change_viewer
        canvas.delete('change_roi_drag')
        if self._change_roi_drag is not None and self._change_geometry is not None:
            x, y, w, h = self._change_roi_drag[-1]
            scale = self._change_geometry[0]
            ox, oy = self._change_origin
            canvas.create_rectangle(ox+x*scale, oy+y*scale, ox+(x+w)*scale, oy+(y+h)*scale,
                                    outline=FG, dash=(4, 3), tags='change_roi_drag')

    # ── Tracking and saving ──────────────────────────────────────────
    def _run_change(self):
        if not self.experiment or self._assay_inputs_locked() or self._drift_job:
            return
        if not np.isfinite(self.px_per_cm) or self.px_per_cm <= 0:
            messagebox.showwarning('Scale required', 'Set the scale in Tab 1 before measuring growth.')
            return
        pid = self._change_plate_var.get()
        if not pid:
            return
        if not self._change_rois(pid):
            messagebox.showinfo('Test groups needed',
                                'Draw test groups for this plate in Tab 3, or adjust ROIs in step III.')
            return
        try:
            frames = self._frames_in_range(pid, self._change_ranges)
        except ValueError as exc:
            messagebox.showwarning('Frame range', str(exc))
            return
        if len(frames) < 2:
            messagebox.showwarning('Frame range', 'Select at least two frames.')
            return
        if self._change_treatment_frame(pid) is None:
            messagebox.showwarning('Treatment start', 'Choose a treatment frame inside the selected frame range.')
            return
        self._change_ensure_seeds(pid)
        self._change_assign_groups(pid)
        seeds = [dict(seed) for seed in self._change_inside(pid)]
        if not seeds:
            messagebox.showinfo('No seedlings',
                                'No seedlings were found inside the test groups. Use "Redetect seedlings" '
                                'or right-click the preview to add them.')
            return
        onset = frames[0]
        # Every seedling is followed from the first selected frame; there is no germination step.
        germ = {s['id']: GerminationResult(s['id'], s['genotype'], t_confirmed_h=onset.elapsed_h,
                                           frame_confirmed=onset.frame_idx, germinated=True) for s in seeds}
        signature = {'range': (frames[0].frame_idx, frames[-1].frame_idx),
                     'seeds': {s['id']: (round(float(s['cx']), 3), round(float(s['cy']), 3)) for s in seeds}}
        all_frames = self.experiment.plates[pid].frames
        drift = self._analysis_drift(pid)
        reference = all_frames[drift.reference_idx] if drift is not None else frames[0]
        scale = self.px_per_cm
        job = self._change_job = object()
        self._drift_set_running(False)
        self._assay_controls_changed()
        self._change_status.set('')
        self._show_assay_plate(self._change_progress, self._change_progress_text, pid)

        def progress(value):
            if self._change_job is job:
                self._change_progress['value'] = value

        def images():
            for frame in frames:
                if self._change_job is not job:
                    return
                try:
                    yield self._analysis_image(frame, drift, full=True)
                except (FileNotFoundError, cv2.error):
                    yield None

        def worker():
            try:
                shape = self._analysis_image(reference, drift).shape
                rows, overlays = track_growth(pid, seeds, germ, {}, frames, images(), shape, scale,
                                              lambda i, n: self.after(0, progress, 100 * (i - 1) / n))
            except Exception as exc:
                self.after(0, lambda error=str(exc): finish(error=error))
            else:
                self.after(0, finish, rows, overlays)

        def finish(rows=None, overlays=None, error=None):
            if self._change_job is not job:
                return
            self._change_job = None
            self._drift_set_running(False)
            self._assay_controls_changed()
            if error is not None:
                self._refresh_change_progress()
                messagebox.showwarning('Growth change tracking', f'{pid}: {error}')
                return
            self._change_rows[pid] = rows
            self._change_masks[pid] = overlays
            self._change_signature[pid] = signature
            self._change_chart_cache.clear()
            self._refresh_change_progress()
            self._change_status.set(f'Tracked {len(seeds)} seedlings on {pid}.')
            self._change_render()
            self._autosave_session()
            self._autosave_change()

        threading.Thread(target=worker, daemon=True).start()

    def _autosave_change(self):
        required = self._change_plates()
        done = [pid for pid in required
                if self._change_results_current(pid) and self._change_treatment_frame(pid) is not None]
        if required and len(done) == len(required):
            self._export_change()

    def _export_change(self):
        if not self.experiment or self._change_job:
            return
        plates = [pid for pid in self._change_plates()
                  if self._change_results_current(pid) and self._change_treatment_frame(pid) is not None]
        changes = self._change_values(plates)
        if not changes:
            return
        # Skip a save that would repeat the last one (same runs, treatment frames and groups).
        key = repr([(pid, id(self._change_rows[pid]), self._change_treatment_frame(pid).frame_idx,
                     [(s['id'], s['genotype'], s['group_num']) for s in self._change_inside(pid)])
                    for pid in plates])
        if key == getattr(self, '_change_saved_key', None):
            return
        self._change_saved_key = key
        treatments = []
        for pid in plates:
            treat = self._change_treatment_frame(pid)
            frames = self._frames_in_range(pid, self._change_ranges)
            treatments.append(dict(plate_id=pid, treatment_frame=treat.frame_idx + 1,
                                   treatment_datetime=f'{treat.datetime:%Y-%m-%d %H:%M:%S}',
                                   treatment_elapsed_h=treat.elapsed_h, first_frame=frames[0].frame_idx + 1,
                                   last_frame=frames[-1].frame_idx + 1,
                                   seedlings=len(self._change_inside(pid))))
        session = self._collect_session_data()

        @white_chart_exports()
        def write_files(folder):
            self._write_rows(folder / 'growth_change_measurements.csv', changes)
            self._write_rows(folder / 'treatment_frames.csv', treatments)
            curve_stats = list(change_curve_statistics(changes))
            if curve_stats:
                self._write_rows(folder / 'growth_change_curve_statistics.csv', curve_stats)
            stats = change_endpoint_statistics(changes)
            if stats:
                self._write_rows(folder / 'growth_change_endpoint_statistics.csv', stats)
            for pid in plates:
                for metric in GROWTH_METRICS:
                    change_figure(changes, metric, pid).savefig(folder / f'{pid}_{metric}_change.png')
            for metric in GROWTH_METRICS:
                change_figure(changes, metric).savefig(folder / f'all_groups_{metric}_change.png')
                endpoint_figure(stats, metric, 'hours_since_treatment', CHANGE_LABELS,
                                'Hours after treatment start').savefig(folder / f'endpoints_{metric}_change.png')
            self._write_session(folder / 'session.json', session)

        self._save_assay_snapshot('Growth change assay', write_files)

    def _restore_change_session(self, saved, plates):
        if not isinstance(saved, dict):
            return
        rois = saved.get('rois')
        if isinstance(rois, dict):
            for pid, items in rois.items():
                if pid in plates and isinstance(items, list) and all(
                        isinstance(roi, dict) and 'id' in roi and isinstance(roi.get('rect'), (list, tuple))
                        and len(roi['rect']) == 4 for roi in items):
                    self._change_roi_overrides[pid] = self._copy_rois(items)
        adjust = saved.get('adjust_rois')
        if isinstance(adjust, dict):
            # Sessions saved before adjusted ROIs became permanent could hold switched-off ROIs.
            for pid, value in adjust.items():
                if value is not True:
                    self._change_roi_overrides.pop(pid, None)
        self._change_ranges.update(self._saved_frame_ranges(saved.get('frame_ranges'), plates))
        treatment = saved.get('treatment_frames')
        if isinstance(treatment, dict):
            self._change_treatment.update(
                (pid, value) for pid, value in treatment.items() if pid in plates and isinstance(value, int))
        seedlings = saved.get('seedlings')
        if isinstance(seedlings, dict):
            for pid, seeds in seedlings.items():
                if pid in plates and isinstance(seeds, list) and all(
                        isinstance(s, dict) and isinstance(s.get('id'), int)
                        and all(isinstance(s.get(k), (int, float)) for k in ('cx', 'cy')) for s in seeds):
                    self._change_seeds[pid] = [dict(s) for s in seeds]
                    self._change_assign_groups(pid)

    @staticmethod
    def _write_rows(path, rows):
        with path.open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def _on_tab_change(self, event):
        idx=self.nb.index(self.nb.select())
        if not self.experiment: return
        plates=sorted(self.experiment.plates.keys())
        if idx==1:   # Drift
            self._drift_plate_combo.set_plates(plates)
            if self._drift_plate_var.get() not in plates and plates:
                self._drift_plate_var.set(plates[0])
                self._drift_load_plate()
        elif idx==2: # ROIs
            self._roi_plate_combo.set_plates(plates)
            if not self._roi_plate_var.get() and plates:
                self._roi_plate_var.set(plates[0])
                self._roi_switch_plate()
            elif self._roi_plate_var.get():
                self._roi_load_frame()
        elif idx==3: # Seeds
            pids=plates
            self._seed_plate_combo.set_plates(pids)
            if not self._seed_plate_var.get() and pids:
                self._seed_plate_var.set(pids[0])
            if self._track_range_plate != self._seed_plate_var.get():
                self._show_track_range()
            self._seed_slider.configure(to=max(0, len(self._seed_frames()) - 1))
            self._seed_render()
            self._refresh_germ_table()
            self._draw_germ_chart()
        elif idx == 4:
            self._growth_combo.set_plates(plates)
            for pid in self._growth_rows:
                self._relabel_growth_groups(pid)
            if self._growth_plate_var.get() not in plates and plates:
                preferred = self._seed_plate_var.get()
                self._growth_plate_var.set(preferred if preferred in plates else plates[0])
                self._growth_switch_plate()
            else:
                self._refresh_growth_group_tree()
                self._growth_render()
        elif idx == 5:
            self._change_combo.set_plates(plates)
            if self._change_plate_var.get() not in plates and plates:
                preferred = self._growth_plate_var.get() or self._roi_plate_var.get()
                self._change_plate_var.set(preferred if preferred in plates else plates[0])
            self._change_switch_plate(reset_frame=False)


    def _session_dir(self):
        """Return ExperimentFolder/SPIRO_sessions, creating it when possible."""
        if not self.experiment:
            return None

        folder = Path(self.experiment.folder)
        session_dir = folder / 'SPIRO_sessions'
        session_dir.mkdir(parents=True, exist_ok=True)
        return session_dir

    def _collect_session_data(self):
        """Collect the current GUI state into one JSON-serializable session dict."""
        if not self.experiment:
            return None
        perim_thresh, persist_n = self._track_parameters() or (DEFAULT_PERIM_THRESH, DEFAULT_PERSIST_N)

        # Make sure the currently edited ROI list is reflected in plate_rois.
        if getattr(self, '_roi_plate', None):
            self.plate_rois[self._roi_plate] = self._copy_rois(self._roi_list)

        drift_payload = {}
        for pid, result in self.drift_results.items():
            drift_payload[pid] = {
                'frames': [Path(f.path).name for f in self.experiment.plates[pid].frames],
                'tx_full': list(result.tx_full),
                'ty_full': list(result.ty_full),
                'warps': [w.tolist() for w in result.warps],
                'frame_status': list(result.frame_status),
                'frame_model': list(result.frame_model),
                'reference_idx': result.reference_idx,
                'cc': list(result.cc),
            }

        return {
            'format': 'SPIRO_session_v1',
            'folder': self.experiment.folder,
            'experiment': {
                'folder': self.experiment.folder,
                'name': self.experiment.name,
                'px_per_cm': self.px_per_cm,
                'scale_p1': list(self._scale_p1) if self._scale_p1 else None,
                'scale_p2': list(self._scale_p2) if self._scale_p2 else None,
            },
            'px_per_cm': self.px_per_cm,
            'scale_p1': list(self._scale_p1) if self._scale_p1 else None,
            'scale_p2': list(self._scale_p2) if self._scale_p2 else None,
            'plate_rois': {
                pid: [
                    {
                        'id': r['id'],
                        'name': r['name'],
                        'rect': list(r['rect']),
                        'color': r['color'],
                        **({'corners': r['corners']} if 'corners' in r else {}),
                    }
                    for r in rois
                ]
                for pid, rois in self.plate_rois.items()
            },
            'plate_seeds': {
                pid: [
                    {
                        'id': s.get('id'),
                        'cx': s.get('cx'),
                        'cy': s.get('cy'),
                        'genotype': s.get('genotype', ''),
                        'label': s.get('label', ''),
                        'group_num': s.get('group_num', 0),
                        'color': s.get('color', ''),
                        'roi_id': s.get('roi_id', 0),
                        'diameter_px': s.get('diameter_px', 22.0),
                        'area_px': s.get('area_px', 380.0),
                    }
                    for s in seeds
                ]
                for pid, seeds in self.plate_seeds.items()
            },
            'growth_rois': {pid: self._copy_rois(rois) for pid, rois in self._growth_roi_overrides.items()},
            'growth_frame_ranges': self._growth_ranges.copy(),
            'growth_change': {
                'rois': {pid: self._copy_rois(rois) for pid, rois in self._change_roi_overrides.items()},
                'adjust_rois': {pid: True for pid in self._change_roi_overrides},
                'frame_ranges': self._change_ranges.copy(),
                'treatment_frames': self._change_treatment.copy(),
                'seedlings': {pid: [{key: seed[key] for key in ('id', 'cx', 'cy', 'diameter_px', 'roi_id',
                                                               'group_num', 'genotype', 'color') if key in seed}
                                    for seed in seeds]
                              for pid, seeds in self._change_seeds.items()},
            },
            'drift_results': drift_payload,
            'use_drift_corrected_by_plate': {
                pid: self._use_drift_by_plate.get(pid, True) for pid in self.experiment.plates
            },
            'drift_references': self._drift_references.copy(),
            'germination_params': {
                'method': 'attached_growth',
                'persist_n': persist_n,
                'perim_thresh': perim_thresh,
                'frame_ranges': self._track_ranges.copy(),
            },
            'germination_results': self._collect_germination_results(),
            'saved_at': datetime.now().isoformat(),
        }

    def _collect_germination_results(self):
        return {
            pid: {
                'frames': [Path(frame.path).name for frame in self._tracking_frames(pid)],
                'settings': self._track_settings.get(pid, {}).copy(),
                'seeds': {sid: vars(result).copy() for sid, result in self.plate_germ[pid].items()},
                'measurements': {sid: [vars(m).copy() for m in series]
                                 for sid, series in self.plate_meas[pid].items()},
            }
            for pid in self.plate_germ if self._tracking_is_current(pid)
        }

    def _restore_germination_results(self, saved):
        if not isinstance(saved, dict):
            return
        measurement_fields = SeedMeasurement.__dataclass_fields__
        for pid, result in saved.items():
            if pid not in self.experiment.plates or not self.plate_seeds.get(pid):
                continue
            try:
                frames = self._tracking_frames(pid)
                if result['frames'] != [Path(frame.path).name for frame in frames]:
                    continue
                germ = {int(sid): GerminationResult(**row) for sid, row in result['seeds'].items()}
                seeds = {s['id'] for s in self.plate_seeds[pid]}
                if germ.keys() != seeds or {int(sid) for sid in result['measurements']} != seeds:
                    continue
                series = {}
                for sid, rows in result['measurements'].items():
                    if [row['frame_idx'] for row in rows] != [frame.frame_idx for frame in frames]:
                        break
                    series[int(sid)] = []
                    for row in rows:
                        m = SeedMeasurement(**{key: value for key, value in row.items()
                                               if key in measurement_fields})
                        if m.extent_px is not None:
                            m.extent_px = np.asarray(m.extent_px)
                        for attribute in ('contour_disp', 'area_cm2', 'perim_cm', 'measurement_source'):
                            if attribute in row:
                                setattr(m, attribute, row[attribute])
                        series[int(sid)].append(m)
                else:
                    self.plate_germ[pid] = germ
                    self.plate_meas[pid] = series
                    settings = result.get('settings')
                    if isinstance(settings, dict):
                        self._track_settings[pid] = settings
            except (AttributeError, TypeError, ValueError, KeyError) as exc:
                print(f'[Session germination] {pid}: {exc}')

    @staticmethod
    def _write_session(path, session):
        temp = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
                temp = Path(file.name)
                json.dump(session, file, default=lambda value: value.tolist())
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def _autosave_session(self, make_snapshot=False):
        """Save latest_session.json continuously and optional timestamped snapshots."""
        try:
            session_dir = self._session_dir()
            if session_dir is None:
                return
            session = self._collect_session_data()
            latest_path = session_dir / 'latest_session.json'
            self._write_session(latest_path, session)
            self._session_latest_path = latest_path

            if make_snapshot:
                stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
                self._write_session(session_dir / f'session_{stamp}.json', session)

        except Exception as e:
            print(f'[Session autosave] {e}')

    def _on_window_close(self):
        """Save latest session and timestamped snapshot before closing the GUI."""
        if self._assay_inputs_locked() or self._assay_save_jobs:
            if not self._closing:
                self._closing = True
                self.after(200, self._finish_close)
            return
        self._finish_close()

    def _finish_close(self):
        if self._assay_inputs_locked() or self._assay_save_jobs:
            self.after(200, self._finish_close)
            return
        self._autosave_session(make_snapshot=True)
        self.destroy()

    # ══════════════════════════════════════════════════════════════════
    # SESSION SAVE / LOAD
    # ══════════════════════════════════════════════════════════════════
    def _restore_drift_session(self, session):
        settings = session.get('use_drift_corrected_by_plate')
        legacy = session.get('use_drift_corrected', True)
        self._use_drift_by_plate = {
            pid: (settings.get(pid, True) if isinstance(settings, dict) else legacy) is not False
            for pid in self.experiment.plates
        }
        completed = set()
        for pid, saved in session.get('drift_results', {}).items():
            plate = self.experiment.plates.get(pid)
            saved_frames = saved.get('frames')
            if not plate or not saved_frames:
                continue
            try:
                indices = {Path(f.path).name: f.frame_idx for f in plate.frames}
                frame_map = [indices[name] for name in saved_frames]
                n = len(frame_map)
                warps = [np.asarray(w, dtype=np.float64) for w in saved['warps']]
                if len(warps) != n or any(w.shape not in ((2, 3), (3, 3))
                                          or not np.isfinite(w).all() for w in warps):
                    continue
                result = DriftResult(len(plate.frames))
                for idx, warp in zip(frame_map, warps):
                    result.warps[idx] = warp
                for key in ('frame_status', 'frame_model', 'cc', 'tx_full', 'ty_full'):
                    values = list(saved[key])
                    if len(values) != n:
                        raise ValueError(f'Invalid registration data for {pid}')
                    series = getattr(result, key)
                    for idx, value in zip(frame_map, values):
                        series[idx] = value
                ref = saved['reference_idx']
                if ref is not None and (not isinstance(ref, int) or not 0 <= ref < n
                                        or result.frame_status[frame_map[ref]] != 'Reference'):
                    continue
                result.reference_idx = frame_map[ref] if ref is not None else None
            except (TypeError, ValueError, KeyError):
                continue
            self.drift_results[pid] = result
            plate.warps = result.warps
            plate.drift_ok = 'Registered' in result.frame_status
            if len(set(frame_map)) == len(plate.frames):
                completed.add(pid)
            chosen = session.get('drift_references', {}).get(pid)
            if isinstance(chosen, int) and 0 <= chosen < n:
                self._drift_references[pid] = frame_map[chosen]
        if completed and completed == {pid for pid, plate in self.experiment.plates.items()
                                       if plate.frames}:
            self._drift_progress['value'] = 100
            self._drift_progress_text.set('Drift-correction is complete')
        self._drift_load_plate()

    def _load_session(self):
        if self._loading_experiment or self._assay_inputs_locked():
            return
        path = filedialog.askopenfilename(
            title='Load session',
            filetypes=[('JSON', '*.json')]
        )
        if not path:
            return
        self._load_session_file(Path(path))

    def _load_session_file(self, path):
        path = Path(path)
        self._session_loaded_path = path

        try:
            with open(path) as f:
                session = json.load(f)
        except Exception as e:
            messagebox.showerror('Session load error', str(e))
            return

        # Support both older sessions:
        #   {'folder': ...}
        # and exported/newer sessions:
        #   {'experiment': {'folder': ...}}
        exp_info = session.get('experiment', {}) if isinstance(session.get('experiment', {}), dict) else {}
        folder = session.get('folder') or exp_info.get('folder') or ''

        folder_path = Path(folder) if folder else None

        # If a session was saved inside ExperimentFolder/SPIRO_sessions,
        # recover the experiment folder from the session file location.
        if (not folder_path or not folder_path.exists()) and path.parent.name in ('SPIRO_sessions', 'SPIRO_sessions_v2'):
            candidate = path.parent.parent
            if candidate.exists():
                folder_path = candidate

        if not folder_path or not folder_path.exists():
            selected = filedialog.askdirectory(
                title='Experiment folder moved — select the original experiment folder'
            )
            if not selected:
                return
            folder_path = Path(selected)

        self._begin_experiment_load()

        def worker():
            try:
                exp = load_experiment(str(folder_path))
            except Exception as e:
                self.after(0, self._load_failed, str(e))
                return

            self.experiment = exp

            # Restore scale
            self.px_per_cm = session.get('px_per_cm', exp_info.get('px_per_cm', 0.0))
            p1 = session.get('scale_p1', exp_info.get('scale_p1'))
            p2 = session.get('scale_p2', exp_info.get('scale_p2'))
            self._scale_p1 = tuple(p1) if p1 else None
            self._scale_p2 = tuple(p2) if p2 else None

            # Restore ROIs
            self.plate_rois = {}
            for pid, rois in session.get('plate_rois', {}).items():
                self.plate_rois[pid] = [
                    {
                        'id': r['id'],
                        'name': r['name'],
                        'rect': tuple(r['rect']),
                        'color': r['color'],
                        **({'corners': r['corners']} if 'corners' in r else {}),
                    }
                    for r in rois
                ]

            # Restore seeds if present
            self.plate_seeds = {}
            for pid, seeds in session.get('plate_seeds', {}).items():
                self.plate_seeds[pid] = [
                    {
                        'id': s.get('id'),
                        'cx': s.get('cx'),
                        'cy': s.get('cy'),
                        'genotype': s.get('genotype', ''),
                        'label': s.get('label', ''),
                        'group_num': s.get('group_num', 0),
                        'color': s.get('color', ''),
                        'plate_id': pid,
                        'roi_id': s.get('roi_id', 0),
                        'diameter_px': s.get('diameter_px', 22.0),
                        'area_px': s.get('area_px', 380.0),
                    }
                    for s in seeds
                ]

            def finish_load():
                self._on_exp_loaded()
                self._restore_drift_session(session)
                self._growth_ranges.update(self._saved_frame_ranges(session.get('growth_frame_ranges'), exp.plates))
                growth_rois = session.get('growth_rois')
                if isinstance(growth_rois, dict):
                    for pid, rois in growth_rois.items():
                        if pid in exp.plates and isinstance(rois, list) and all(
                                isinstance(roi, dict) and 'id' in roi and isinstance(roi.get('rect'), (list, tuple))
                                and len(roi['rect']) == 4 for roi in rois):
                            self._growth_roi_overrides[pid] = self._copy_rois(rois)
                self._restore_change_session(session.get('growth_change'), exp.plates)
                germination_params = session.get('germination_params', {})
                if not isinstance(germination_params, dict):
                    germination_params = {}
                if germination_params.get('method') == 'attached_growth':
                    self._persist_var.set(germination_params.get('persist_n', DEFAULT_PERSIST_N))
                    self._perim_var.set(germination_params.get('perim_thresh', DEFAULT_PERIM_THRESH))
                    if self._track_parameters() is None:
                        self._persist_var.set(DEFAULT_PERSIST_N)
                        self._perim_var.set(DEFAULT_PERIM_THRESH)
                self._track_ranges.update(self._saved_frame_ranges(germination_params.get('frame_ranges'), exp.plates))
                self._restore_germination_results(session.get('germination_results'))
                self._refresh_track_progress()

                plates = sorted(exp.plates.keys())

                self._drift_plate_combo.set_plates(plates)
                self._roi_plate_combo.set_plates(plates)

                roi_pids = [pid for pid in plates if self.plate_rois.get(pid)]
                if roi_pids:
                    self._roi_plate_var.set(roi_pids[0])
                    self._roi_switch_plate()

                self._seed_plate_combo.set_plates(plates)
                if plates:
                    self._seed_plate_var.set(next((pid for pid in plates if self.plate_seeds.get(pid)), plates[0]))
                self._show_track_range()

                self._autosave_session()

            self.after(0, finish_load)
            self._preload_experiment(exp)

        threading.Thread(target=worker, daemon=True).start()

    # ══════════════════════════════════════════════════════════════════
    # ZOOM CANVAS HANDLE INTERACTION (Tab1 zoom panel)
    # ══════════════════════════════════════════════════════════════════



    def _seed_image_point(self, x, y):
        _, (left_pad, top_pad), _, (width, height) = self._seed_zoom_geometry
        if not (left_pad <= x < left_pad + width and top_pad <= y < top_pad + height):
            return None
        scale = self._seed_display_scale
        ox, oy = self._seed_crop_offset
        ix, iy = (x + ox) / scale, (y + oy) / scale
        left, top, right, bottom = self._seed_image_bounds
        return (ix, iy) if left <= ix < right and top <= iy < bottom else None

    def _seed_toggle_interior(self):
        if self._germ_view.get() != 'Plate preview':
            return
        self._seed_zoom = 1.0
        self._seed_pan = (0.0, 0.0)
        self._seed_render()

    def _seed_scroll(self, event):
        if not self._seed_frame_available:
            return
        updated = _preview_zoom(event, self._seed_viewer, self._seed_zoom, *self._seed_zoom_geometry)
        if updated:
            self._seed_zoom, self._seed_pan = updated
            self._seed_render()

    def _refresh_germ_table(self):
        """Populate germ tree with seeds from the currently displayed plate only."""
        for i in self._germ_tree.get_children(): self._germ_tree.delete(i)
        pid = self._seed_plate_var.get()
        if not pid: return
        seeds = self.plate_seeds.get(pid, [])
        germ  = self.plate_germ.get(pid, {})
        for seed in seeds:
            g = germ.get(seed['id'])
            frame = g.frame_reported if g else None
            elapsed_h = g.t_reported_h if g else None
            status = '—' if g is None else ('Yes' if g.germinated else 'No')
            frame_txt = str(frame + 1) if frame is not None else '—'
            time_txt = f"{elapsed_h:.1f}" if elapsed_h is not None else '—'
            iid= f'{pid}_{seed["id"]}'
            self._germ_tree.insert('','end',iid=iid,
                values=(seed.get('genotype') or 'Unassigned',
                        seed.get('group_num', seed['id']), status, frame_txt, time_txt))


if __name__ == '__main__':
    app = SpiroApp()
    app.mainloop()
