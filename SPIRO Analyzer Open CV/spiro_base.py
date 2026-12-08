"""
spiro_base.py  —  foundation of SPIRO Analyzer
==============================================
The window, theme and shared controls, plus experiment loading, scale calibration,
drift correction, seed detection and germination. spiro_analyzer_openCV_v1.py builds
the SPIRO Analyzer interface on top of SpiroBase.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import tkinter.font as tkfont
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from pathlib import Path
import threading
import json
import csv
import shutil
from contextlib import contextmanager
from datetime import datetime
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_agg import FigureCanvasAgg

from spiro_data    import load_experiment, load_display, load_full, DISPLAY_SCALE, DisplayCache
from spiro_scale   import detect_scale_bar, px_per_cm_from_points
from spiro_drift   import DriftResult, compute_drift_async, apply_warp, scale_warp
from spiro_seeds   import (detect_seeds_in_roi, number_in_groups, track_seeds_fullres, GerminationResult, SeedMeasurement,
                            detect_all_germinations, DEFAULT_PERIM_THRESH, DEFAULT_PERSIST_N)
from spiro_charts  import (condition_panels, file_name, germination_events, germination_figure,
                           germination_t50_table, group_colors, seeds_in_condition, white_chart_exports)
from spiro_combine import ANALYSIS, GERMINATION_PER_SEED, LEGACY_SESSION_FOLDERS, PARAMETERS, SESSION_FOLDER


def cv2pil(bgr):
    """An OpenCV BGR image as a Pillow RGB image."""
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def piltk(image):
    """A Pillow image as a Tk photo."""
    return ImageTk.PhotoImage(image)


# Corner radius of plate previews and charts, in screen pixels, as on the SPIRO imager.
PREVIEW_RADIUS = 14


def _corner(radius):
    """Anti-aliased mask of a top-left rounded corner, radius × radius."""
    big = Image.new('L', (radius * 8, radius * 8), 0)
    ImageDraw.Draw(big).ellipse((0, 0, radius * 8 - 1, radius * 8 - 1), fill=255)
    return big.resize((radius * 2, radius * 2), Image.LANCZOS).crop((0, 0, radius, radius))


def rounded_piltk(image, canvas, radius=PREVIEW_RADIUS):
    """A Pillow image as a Tk photo with rounded corners on the canvas background."""
    return ImageTk.PhotoImage(rounded_image(image, canvas, radius))


def rounded_image(image, canvas, radius=PREVIEW_RADIUS):
    """A copy of a Pillow image with its corners rounded off onto the canvas background."""
    image = image.convert('RGB')
    w, h = image.size
    radius = min(radius, w // 2, h // 2)
    if radius >= 2:
        background = Image.new('RGB', (radius, radius), tuple(v // 257 for v in canvas.winfo_rgb(canvas.cget('bg'))))
        corner = _corner(radius)
        for flip, x, y in ((None, 0, 0), (Image.FLIP_LEFT_RIGHT, w - radius, 0),
                           (Image.FLIP_TOP_BOTTOM, 0, h - radius), (Image.ROTATE_180, w - radius, h - radius)):
            mask = corner if flip is None else corner.transpose(flip)
            patch = Image.composite(image.crop((x, y, x + radius, y + radius)), background, mask)
            image.paste(patch, (x, y))
    return image


# Frames drawn as rounded boxes (see spiro_style): their style background shows only in the corners, so
# widgets on them sit on the box's fill, given here by style name.
ROUNDED_FRAME_FILL = {}


def visible_background(widget):
    """The colour a widget shows behind its children."""
    try:
        if isinstance(widget, ttk.Widget):
            name = str(widget.cget('style')) or widget.winfo_class()
            return ROUNDED_FRAME_FILL.get(name) or ttk.Style(widget).lookup(name, 'background') or BG
        return widget.cget('bg')
    except tk.TclError:
        return BG


def crisp_text():
    """Let Windows draw text at the screen's full resolution on scaled displays.

    Without this, Windows paints the window at 100 % and stretches it, which blurs text.
    GDI scaling keeps every size the same, so the layout does not change. Call before the first window.
    """
    try:
        import ctypes
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-5))   # UNAWARE_GDISCALED
    except (AttributeError, OSError):
        pass    # not Windows, or Windows older than 10 (1809)


def playback_delay(speed):
    """Milliseconds between frames for a playback speed from 1 (slow) to 10 (fast)."""
    return max(50, 1100 - int(speed) * 100)

# SPIRO design tokens, after the SPIRO imager's web interface: neutral greys and a bright green.
BG       = '#383838'     # page
BG2      = '#383838'     # toolbars
BG3      = '#4a4a4a'     # widgets / buttons
BG4      = '#575757'     # hover
PRESSED  = '#2f4a24'     # a button held down: dark green
# Green (primary) buttons: the duller front face of the SPIRO icon (75 % along the progress gradient),
# with white text; lighter on hover, darker when held down.
BUTTON_GREEN = '#6d9932'
BUTTON_GREEN_HOVER = '#7aa83c'
PRESSED_PRIMARY = '#4f7628'
BORDER   = '#4f4f4f'     # borders/separators
PANEL    = '#2a2a2a'     # sidebar cards and tables, like the imager's control card
PANEL_BORDER = '#2a2a2a'
SPIRO_G  = '#99d100'     # SPIRO green: all green text and borders (the lit face of the SPIRO icon)
SPIRO_GD = '#81c50e'     # its shaded face, for hover
# Progress bars run from black at 0 % to SPIRO green at 100 %, through the faces of the SPIRO icon.
PROGRESS_GRADIENT = ((0, '#000000'), (.4, '#1d3b17'), (.75, '#6d9932'), (.88, '#81c50e'), (1, SPIRO_G))
FG       = '#d4d4d4'     # body text
DISABLED_FG = '#7d7d7d'  # inactive text, as in the imager's menu
SELECTED = '#2f4a24'     # selected table rows and text
ACCENT   = SPIRO_G
GREEN    = SPIRO_G
YELLOW   = SPIRO_G      # scale bar / active values now green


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


class RoundedButton(tk.Canvas):
    """Small dependency-free rounded button for the SPIRO dark theme."""
    def __init__(self, parent, text='', command=None, width=None, height=40,
                 primary=False, radius=PREVIEW_RADIUS, **kwargs):
        self.command = command
        self.text = text
        self.primary = primary
        self.radius = radius
        self._hover = False
        self._held = False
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
        self.bind('<Map>', self._match_background, add='+')
        self._draw()

    def _match_background(self, _event=None):
        """Corners in the colour of what the button sits on, whatever bg it was given."""
        background = visible_background(self.master)
        if background != str(self.cget('bg')):
            tk.Canvas.configure(self, bg=background)
            self._draw()

    def _round_rect(self, x1, y1, x2, y2, r, fill, outline, width=1):
        """An anti-aliased rounded rectangle (Tk's own canvas shapes have jagged edges)."""
        s = 4
        w, h = int(self.winfo_width()), int(self.winfo_height())
        if x2 <= x1 or y2 <= y1:
            return None     # not laid out yet: drawn again on <Configure>
        key = (w, h, x1, y1, x2, y2, r, fill, outline, self.cget('bg'))
        if getattr(self, '_shape_key', None) != key:
            background = tuple(v // 257 for v in self.winfo_rgb(self.cget('bg')))
            big = Image.new('RGB', (w * s, h * s), background)
            ImageDraw.Draw(big).rounded_rectangle((x1 * s, y1 * s, (x2 + 1) * s - 1, (y2 + 1) * s - 1), r * s,
                                                  fill=fill, outline=outline, width=width * s)
            self._shape_key, self._shape = key, ImageTk.PhotoImage(big.resize((w, h), Image.LANCZOS))
        return self.create_image(0, 0, anchor='nw', image=self._shape)

    def _draw(self):
        self.delete('all')
        w = max(1, self.winfo_width()); h = max(1, self.winfo_height())
        pressed = self._held and self._hover and self.command is not None
        if self.command is None:
            fill, fg, outline = BG3, DISABLED_FG, BORDER
        elif self.primary:
            fill = PRESSED_PRIMARY if pressed else BUTTON_GREEN_HOVER if self._hover else BUTTON_GREEN
            fg = '#ffffff'
            outline = fill
        elif pressed:
            fill, fg, outline = PRESSED, SPIRO_G, SPIRO_G
        else:
            fill = BG4 if self._hover else BG3
            fg = FG
            outline = BORDER if not self._hover else SPIRO_GD
        self._round_rect(1, 1, w-2, h-2, max(0, min(self.radius, h // 2 - 1)), fill=fill, outline=outline, width=1)
        self.create_text(w//2, h//2 + pressed, text=self.text, fill=fg, font=self._font)

    def _on_enter(self, event=None):
        self._hover = True; self._draw()

    def _on_leave(self, event=None):
        self._hover = False; self._draw()

    def _on_press(self, event=None):
        self._held = self._hover = True; self._draw()

    def _on_release(self, event=None):
        # Like a standard button: releasing the mouse away from it cancels the click.
        inside = event is None or (0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height())
        clicked = self._held and inside
        self._held = False
        self._draw()
        if clicked and self.command:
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


def gradient_strip(width, height, stops=None):
    """A left-to-right RGB gradient through (position 0-1, '#rrggbb') stops: by default PROGRESS_GRADIENT."""
    stops = stops or PROGRESS_GRADIENT
    positions = [p for p, _ in stops]
    colours = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in stops], float)
    t = np.linspace(0, 1, max(1, width))
    line = np.stack([np.interp(t, positions, colours[:, k]) for k in range(3)], axis=-1)
    strip = np.repeat(line[None].round().astype(np.uint8), max(1, height), axis=0)
    return Image.fromarray(strip)


class GradientBar(tk.Canvas):
    """A rounded progress bar that reveals PROGRESS_GRADIENT, black at 0 % to SPIRO green at 100 %.

    Takes the same calls as ttk.Progressbar here: bar['value'], configure(mode=, value=), start() and stop().
    Indeterminate mode sweeps a short gradient segment back and forth.
    """
    SAMPLES = 4

    def __init__(self, parent, length=192, thickness=10, mode='determinate', **kwargs):
        kwargs.pop('style', None)
        super().__init__(parent, width=length, height=thickness, bg=kwargs.pop('bg', BG),
                         highlightthickness=0, bd=0, **kwargs)
        self._value, self._mode, self._job, self._phase, self._interval = 0.0, mode, None, 0.0, 50
        self._cache = None
        self.bind('<Configure>', lambda _e: self._draw())

    def __getitem__(self, key):
        return self.cget(key)

    def __setitem__(self, key, value):
        self.configure(**{key: value})

    def cget(self, key):
        if key == 'value':
            return self._value
        if key == 'mode':
            return self._mode
        return super().cget(key)

    def configure(self, cnf=None, **kw):
        if cnf:
            kw.update(cnf)
        if 'value' in kw:
            self._value = max(0.0, min(100.0, float(kw.pop('value'))))
        if 'mode' in kw:
            self._mode = str(kw.pop('mode'))
        kw.pop('style', None)
        if kw:
            super().configure(**kw)
        self._draw()

    config = configure

    def start(self, interval=50):
        self.stop()
        self._interval = max(10, int(interval))
        self._tick()

    def _tick(self):
        self._phase = (self._phase + .02) % 2
        self._draw()
        self._job = self.after(self._interval, self._tick)

    def stop(self):
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None

    def destroy(self):
        self.stop()
        super().destroy()

    def _layers(self, w, h):
        key = (w, h, self.cget('bg'))
        if self._cache is None or self._cache[0] != key:
            s = self.SAMPLES
            background = tuple(v // 257 for v in self.winfo_rgb(self.cget('bg')))
            trough = Image.new('RGB', (w * s, h * s), background)
            ImageDraw.Draw(trough).rounded_rectangle((0, 0, w * s - 1, h * s - 1), h * s / 2, fill=PANEL)
            # The gradient across the whole bar; the value decides how much of it shows.
            self._cache = key, trough.resize((w, h), Image.LANCZOS), gradient_strip(w, h)
        return self._cache[1:]

    def _draw(self):
        w = max(2, self.winfo_width() if self.winfo_ismapped() else int(super().cget('width')))
        h = max(2, self.winfo_height() if self.winfo_ismapped() else int(super().cget('height')))
        trough, gradient = self._layers(w, h)
        if self._mode == 'indeterminate':
            span = w * .3
            position = self._phase if self._phase <= 1 else 2 - self._phase
            x0, x1 = position * (w - span), position * (w - span) + span
        else:
            x0, x1 = 0, w * self._value / 100
        image = trough.copy()
        if x1 - x0 >= 1:
            s = self.SAMPLES
            mask = Image.new('L', (w * s, h * s), 0)
            ImageDraw.Draw(mask).rounded_rectangle((x0 * s, 0, max(x0 * s + h * s, x1 * s) - 1, h * s - 1),
                                                   h * s / 2, fill=255)
            image.paste(gradient, (0, 0), mask.resize((w, h), Image.LANCZOS))
        self._photo = ImageTk.PhotoImage(image)
        self.delete('all')
        self.create_image(0, 0, anchor='nw', image=self._photo)


def apply_spiro_theme(root):
    """The SPIRO dark ttk theme; spiro_style.py refines it."""
    s = ttk.Style(root)
    try:
        s.theme_use('clam')
    except tk.TclError:
        pass
    global FONT_NAME, UI_FONT, UI_FONT_BOLD, UI_FONT_SM
    FONT_NAME = _pick_font(root)
    UI_FONT = (FONT_NAME, UI_FONT_SIZE)
    UI_FONT_BOLD = (FONT_NAME, HEADER_FONT_SIZE)   # intentionally not bold
    UI_FONT_SM = (FONT_NAME, SMALL_FONT_SIZE)
    root.configure(bg=BG)
    root.option_add('*TCombobox*Listbox.background', BG)
    root.option_add('*TCombobox*Listbox.foreground', FG)
    root.option_add('*TCombobox*Listbox.font', UI_FONT)
    root.option_add('*TCombobox*Listbox.selectBackground', BG3)
    root.option_add('*TCombobox*Listbox.selectForeground', FG)
    s.configure('TFrame', background=BG)
    s.configure('Panel.TFrame', background=PANEL)
    s.configure('Toolbar.TFrame', background=BG2)
    s.configure('TLabel', background=BG, foreground=FG, font=UI_FONT)
    s.configure('Panel.TLabel', background=PANEL, foreground=FG, font=UI_FONT)
    s.configure('Sidebar.TLabel', background=PANEL, foreground=FG, font=UI_FONT_SM)
    s.configure('SidebarHeading.TLabel', background=PANEL, foreground='#ffffff',
                font=UI_FONT_BOLD)
    s.configure('Active.TLabel', background=BG, foreground=SPIRO_G, font=UI_FONT_BOLD)
    # Button shapes and their hover and pressed fills are rounded images (spiro_style); this sets the text.
    s.configure('TButton', foreground=FG, focusthickness=0, focuscolor=BG3, padding=(14, 8), font=UI_FONT)
    s.map('TButton', foreground=[('disabled', DISABLED_FG), ('pressed', SPIRO_G), ('', FG)])
    outline = [('!disabled', 'active', SPIRO_G), ('!disabled', 'focus', SPIRO_G), ('', BORDER)]
    s.configure('TLabelframe', background=BG, foreground=SPIRO_G, borderwidth=1, relief='solid', bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    s.configure('TLabelframe.Label', background=BG, foreground=SPIRO_G, font=UI_FONT)
    s.configure('Grey.TLabelframe', background=BG, foreground=FG, borderwidth=1, relief='solid', bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    s.configure('Grey.TLabelframe.Label', background=BG, foreground=FG, font=UI_FONT)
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
    s.configure('TScale', background=BG, troughcolor=BG3)

    # Dark, low-contrast structural lines across the whole GUI (the pane divider: see spiro_style)
    s.configure('TSeparator', background=BORDER, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    s.configure('TPanedwindow', background=BG, borderwidth=0, relief='flat')

    # Notebook/tab borders. In the clam theme these must be set explicitly,
    # otherwise bright system highlight lines can remain around tabs.
    s.configure('TNotebook', background=BG, borderwidth=0, tabmargins=[0, 0, 0, 0], bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    root._notebook_font = tkfont.Font(root, family=FONT_NAME, size=HEADER_FONT_SIZE)
    # Tab shapes are rounded images (spiro_style); this sets the text: SPIRO green on the current tab.
    s.configure('TNotebook.Tab', foreground=FG, font=root._notebook_font)
    s.map('TNotebook.Tab', foreground=[('selected', SPIRO_G)])

    s.configure('Treeview', background=BG2, foreground=FG, fieldbackground=BG2, rowheight=34,
                borderwidth=1, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, font=UI_FONT_SM)
    s.configure('Treeview.Heading', background=BG3, foreground=SPIRO_G, borderwidth=1,
                bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, font=UI_FONT_SM)

    # Some Tk/ttk widgets use the option database rather than ttk styles.
    root.option_add('*borderWidth', 0)
    root.option_add('*highlightThickness', 0)
    root.option_add('*insertBackground', SPIRO_G)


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


# Group outlines on plate previews: white, so the coloured masks stand out.
ROI_OUTLINE = '#ffffff'
ROI_PALETTE = ['#e74c3c','#3498db','#2ecc71','#f39c12',
               '#9b59b6','#1abc9c','#e67e22','#34495e',
               '#e91e63','#00bcd4']
# Names of the view menu entries, shared by the three assays.
PLATE_VIEW = 'Plate view'
SAMPLE_LIST_VIEW = 'Sample list'
CURVE_CHART_VIEW = 'Curve chart'
BAR_CHART_VIEW = 'Bar chart'
LIVE_CHART_SUFFIXES = ('.gif', '.mp4')


def label_key(label):
    """Names that differ only in case or spaces ('1.25uM ES7', '1.25uMES7', '1.25 um es7') are one name."""
    return ''.join(str(label).split()).casefold()


def respell(rois, field, text):
    """Give every group in rois whose name (field 'name') or condition (field 'condition') is text but for
    case or spacing exactly that spelling, so one corrected row corrects them all. Returns how many changed."""
    changed = 0
    for roi in rois:
        old = roi.get(field, '')
        if old and old != text and label_key(old) == label_key(text):
            roi[field] = text
            changed += 1
    return changed


def unique_labels(labels):
    """Group names or conditions for a dropdown: one entry per name, so 'Col-0', 'col-0' and 'Col-0 ' are
    offered once. The spelling used most wins, so a one-off typo gives way to the name used elsewhere."""
    counts = {}
    for label in labels:
        label = ' '.join(str(label).split())
        if label:
            spellings = counts.setdefault(label_key(label), {})
            spellings[label] = spellings.get(label, 0) + 1
    return sorted((max(spellings, key=spellings.get) for spellings in counts.values()), key=str.casefold)


def tidy_label(text, known=None):
    """A typed name with stray spaces removed. Given known names, one that differs from a known name only in
    case or spacing takes the known spelling (used where a name must match an existing one to merge)."""
    text = ' '.join(text.split())
    return next((k for k in unique_labels(known or ()) if label_key(k) == label_key(text)), text)


def ask_label(parent, title, prompt, initial='', choices=(), *, snap=False):
    """Ask for a name with a dropdown of the names already used; None when cancelled or left empty.
    The typed spelling is kept unless snap, which turns it into the matching name from choices."""
    choices = unique_labels(choices)
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.transient(parent)
    dialog.resizable(False, False)
    body = ttk.Frame(dialog, padding=14)
    body.pack(fill='both', expand=True)
    ttk.Label(body, text=prompt).pack(anchor='w')
    value = tk.StringVar(value=initial)
    box = ttk.Combobox(body, textvariable=value, values=choices, width=32)
    box.pack(fill='x', pady=(6, 12))
    result = []

    def close(keep):
        if keep:
            result.append(tidy_label(value.get(), choices if snap else None))
        dialog.destroy()

    buttons = ttk.Frame(body)
    buttons.pack(anchor='e')
    ttk.Button(buttons, text='Cancel', command=lambda: close(False)).pack(side='right')
    ttk.Button(buttons, text='OK', command=lambda: close(True)).pack(side='right', padx=(0, 6))
    dialog.bind('<Return>', lambda _e: close(True))
    dialog.bind('<Escape>', lambda _e: close(False))
    dialog.protocol('WM_DELETE_WINDOW', lambda: close(False))
    dialog.update_idletasks()
    x = parent.winfo_rootx() + (parent.winfo_width() - dialog.winfo_width()) // 2
    y = parent.winfo_rooty() + (parent.winfo_height() - dialog.winfo_height()) // 3
    dialog.geometry(f'+{max(0, x)}+{max(0, y)}')
    box.focus_set()
    box.select_range(0, 'end')
    dialog.grab_set()
    parent.wait_window(dialog)
    return result[0] if result and result[0] else None


# ══════════════════════════════════════════════════════════════════════
class SpiroBase(tk.Tk):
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
        pil = rounded_image(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), c)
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
        self._scale_img_tk = piltk(pil)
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
        _, iy = self._canvas_to_full(event.x, event.y)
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
            self.px_per_cm = px
            self._px_var.set(f'{px:.1f}')
            self._manual_px.set(f'{px:.1f}')
            if self.experiment:
                self.experiment.px_per_cm = px
                self.experiment.scale_p1  = self._scale_p1
                self.experiment.scale_p2  = self._scale_p2
                self._autosave_session()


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
        self.px_per_cm = px
        self._scale_request = None
        self._px_var.set(f'{px:.1f}')
        self._scale_status.set('Manual scale applied')
        self._scale_redraw()
        if self.experiment:
            self.experiment.px_per_cm = px
            self._autosave_session()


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


    def _drift_load_plate(self):
        pid = self._drift_plate_var.get()
        self._drift_frames = self._plate_frames(pid)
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
        extra_rois, extra_seeds = self._analysis_extras(pid)
        rois = [*self.plate_rois.get(pid, []), *extra_rois]
        seeds = [*self.plate_seeds.get(pid, []), *extra_seeds]
        if not (rois or seeds):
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
        for roi in rois:
            x, y, w, h = roi['rect']
            corners = roi.get('corners', ((x, y), (x+w, y), (x+w, y+h), (x, y+h)))
            points = cv2.perspectiveTransform(np.float64([corners]), mapping)[0]
            roi['corners'] = points.tolist()
            lo = np.floor(points.min(axis=0) + 1e-6).astype(int)
            hi = np.ceil(points.max(axis=0) - 1e-6).astype(int)
            roi['rect'] = (*map(int, lo), *map(int, hi - lo))
        for seed in seeds:
            p = np.float64([[[seed['cx'], seed['cy']]]])
            seed['cx'], seed['cy'] = map(float, cv2.perspectiveTransform(p, mapping)[0, 0])
        return True

    def _analysis_extras(self, pid):
        """ROIs and seeds, besides the germination ones, that move with the plate's coordinates."""
        return (), ()

    def _refresh_analysis(self, plates):
        self._invalidate_growth(plates)
        for pid in plates:
            self.plate_meas.pop(pid, None)
            self.plate_germ.pop(pid, None)
            self._track_settings.pop(pid, None)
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

        job = self._drift_job = object()
        self._drift_set_running(True)
        self._drift_progress['value'] = 0
        self._drift_notice.set('')
        total_frames = sum(len(plate.frames) for _, plate in plates)
        references = self._drift_references.copy()
        errors, review, retrack = [], [], []
        unavailable = 0

        def active():
            return self.experiment is exp and self._drift_job is job

        def update_progress(done_frames):
            if active():
                self._drift_progress['value'] = done_frames * 100 / total_frames

        def finish_batch():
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
            self._drift_notice.set(' '.join(notes))
            self._autosave_session()
            if errors:
                messagebox.showwarning('Drift correction', '\n'.join(errors))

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
            if self._drift_plate_var.get() == pid:
                self._drift_render()

        def run_plate(index, done_frames):
            if not active():
                return
            if index == len(plates):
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
        self.after(playback_delay(self._drift_speed.get()), self._drift_tick)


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

    def _detect_all_seeds(self):
        if self._drift_job is not None or self._assay_inputs_locked():
            return
        if not self.experiment:
            messagebox.showinfo('Not ready','Load experiment first.'); return
        if not self.plate_rois:
            messagebox.showinfo('No ROIs',
                'Draw the groups first.'); return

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
            # Inside the outline, and not deeper inside an overlapping group (which then takes the seed).
            seeds = [s for s in seeds if self._roi_for(rois, (s['cx'], s['cy'])) is roi]

            for s in seeds:
                s['genotype']=roi['name']
                s['roi_id']=roi['id']
                s['color']=roi['color']
                s['id']=gid
                s['plate_id']=pid
                s['label']=f'{roi["name"]} ({pid})'
                gid+=1

            seeds_plate.extend(seeds)

        if existing and not seeds_plate:
            self._seed_action_status.set(f'No seeds found on {pid}. Existing seeds kept.')
            return
        self.plate_seeds[pid]=number_in_groups(seeds_plate)
        self._refresh_analysis([pid])

        pids=sorted(self.experiment.plates.keys()) if self.experiment else sorted(self.plate_seeds.keys())
        self._seed_plate_combo.set_plates(pids)

        self._germ_view.set(PLATE_VIEW)
        self._seed_idx = day0.frame_idx

        self._seed_slider.configure(from_=0, to=max(0, len(frames)-1))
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

    def _plate_frames(self, pid):
        """The frames of plate pid, or [] without an experiment or such a plate."""
        plate = self.experiment.plates.get(pid) if self.experiment and pid else None
        return plate.frames if plate else []

    def _seed_frames(self):
        return self._plate_frames(self._seed_plate_var.get())

    def _seed_switch_plate(self):
        """Switch the germination viewer to another plate, even before seeds were detected there."""
        self._show_track_range()
        self._seed_idx = 0
        self._seed_zoom = 1.0
        self._seed_pan = (0.0, 0.0)
        self._seed_slider.configure(from_=0, to=max(0, len(self._seed_frames()) - 1))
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
        if self._germ_view.get() != PLATE_VIEW:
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
            return seed.get('color') or SPIRO_G, 1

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

        t = rounded_piltk(pil, canvas)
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
            canvas.create_rectangle(x0, y0, x1, y1, outline=ROI_OUTLINE, width=1)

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
        # Loop within the slider's range, which the live chart can limit to the analysed frames.
        first, last = int(self._seed_slider.from_), min(n - 1, int(self._seed_slider.to))
        self._seed_idx = self._seed_idx + 1 if first <= self._seed_idx < last else first
        self._seed_slider.set(self._seed_idx)
        self._seed_render()
        self.after(playback_delay(self._seed_speed.get()), self._seed_tick)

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
        self.plate_seeds[pid]=number_in_groups([s for s in seeds if s['id']!=sid])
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
        new_seed={'id':new_id,'cx':ix,'cy':iy,
                  'diameter_px':22.0,'area_px':380.0,
                  'genotype':geno,'roi_id':roi_id,'color':color,
                  'plate_id':pid,
                  'label':f'{geno} ({pid})'}
        existing.append(new_seed)
        self.plate_seeds[pid]=number_in_groups(existing)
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
            frames = self._frames_in_range(pid, self._track_ranges, keep=True)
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
        if self._germ_view.get() != PLATE_VIEW:
            self._draw_germ_chart()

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

    def _germ_view_changed(self):
        preview = self._germ_view.get() == PLATE_VIEW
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
            if self._germ_view.get() == SAMPLE_LIST_VIEW:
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
        if view in (PLATE_VIEW, SAMPLE_LIST_VIEW):
            return
        pid = None
        if pid not in self._germ_chart_cache:
            figure = self._germination_chart(self.plate_seeds, self.plate_rois, self.plate_germ, self.plate_meas,
                                             self.separate_conditions.get(), plate_id=pid)
            self._germ_chart_cache[pid] = self._raster_chart(figure) if figure is not None else None
        self._draw_chart_canvas(self._germ_chart, self._germ_chart_cache[pid],
                                'Run germination tracking to see curves')
        self._germ_chart_cursor()

    def _germ_chart_cursor(self):
        chart = self._germ_chart
        chart.delete('frame_cursor')
        frames = self._seed_frames()
        if not frames:
            return
        time = frames[min(self._seed_idx, len(frames) - 1)].elapsed_h
        # One cursor in each panel of a chart split by condition.
        for x0, y0, x1, y1, (lo, hi) in getattr(chart, '_chart_fit', None) or ():
            if lo <= time <= hi:
                x = x0 + (time - lo) / (hi - lo) * (x1 - x0)
                chart.create_line(x, y0, x, y1, fill='#dedede', dash=(3, 4), tags='frame_cursor')

    @staticmethod
    def _with_conditions(seeds_by_plate, rois_by_plate):
        """The seeds, each with its group's condition as 'condition'."""
        conditions = {pid: {r['id']: str(r.get('condition') or '') for r in rois}
                      for pid, rois in rois_by_plate.items()}
        return {pid: [dict(seed, condition=conditions.get(pid, {}).get(seed.get('roi_id'), '')) for seed in seeds]
                for pid, seeds in seeds_by_plate.items()}

    @classmethod
    def _germination_chart(cls, seeds_by_plate, rois_by_plate, germination, measurements, conditions, *,
                           plate_id=None, group=None):
        """The germination chart; with conditions, one panel per condition and the group colours alike in each."""
        if not conditions:
            return germination_figure(seeds_by_plate, germination, measurements, plate_id, group)
        if not germination_events(seeds_by_plate, germination, measurements, plate_id):
            return None
        seeds_by_plate = cls._with_conditions(seeds_by_plate, rois_by_plate)
        colors = group_colors(seed.get('genotype') or 'Unassigned'
                              for seeds in seeds_by_plate.values() for seed in seeds)
        shown = sorted({seed['condition'] for pid, seeds in seeds_by_plate.items() if plate_id in (None, pid)
                        for seed in seeds if group in (None, seed.get('genotype') or 'Unassigned')})
        return condition_panels(shown, lambda condition: germination_figure(
            seeds_in_condition(seeds_by_plate, condition), germination, measurements, plate_id, group, colors))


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
            self._germ_view.set(PLATE_VIEW)

    # ══════════════════════════════════════════════════════════════════
    # ASSAY EXPORTS
    # ══════════════════════════════════════════════════════════════════
    def _analysis_dir(self):
        return Path(self.experiment.folder) / ANALYSIS

    @contextmanager
    def _assay_output(self, results, replacement=None, coverage=''):
        """Write a save into a new timestamped folder in results; replacement=(folder, identity) swaps an older save
        for it."""
        results = results.resolve()
        name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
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
                # Live charts exported into the older save move along; the save itself never writes them.
                for path in backup.iterdir():
                    if path.is_file() and path.suffix.lower() in LIVE_CHART_SUFFIXES and not (out / path.name).exists():
                        path.replace(out / path.name)
                shutil.rmtree(backup, ignore_errors=True)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


    @staticmethod
    def _germination_groups(session, germination):
        return sorted({seed.get('genotype') or 'Unassigned' for pid in germination
                       for seed in session['plate_seeds'][pid]})

    @classmethod
    def _export_steps(cls, session, germination):
        """Number of tick() calls _export_worker makes for these plates."""
        return 5 + len(cls._germination_groups(session, germination))

    @white_chart_exports()
    def _export_worker(self, out, session, measurements, germination, tick=None):
        import pandas as pd
        tick = tick or (lambda: None)
        seeds_by_plate = {pid: session['plate_seeds'][pid] for pid in germination}
        # With conditions kept apart from the group names, the files gain a condition column and the groups
        # are compared within each condition.
        conditions = session.get('separate_conditions') is True
        rois = session.get('plate_rois', {})
        if conditions:
            seeds_by_plate = self._with_conditions(seeds_by_plate, rois)

        def condition(seed):
            return {'condition': seed['condition']} if conditions else {}

        # 1. Germination of each seed
        rows=[]
        for pid,seeds in seeds_by_plate.items():
            germ = germination.get(pid, {})
            for s in seeds:
                g=germ.get(s['id'])
                rows.append({
                    'plate_id':     pid,
                    'seed_id':      s['id'],
                    'group_num':    s.get('group_num',''),
                    'group_name':   s.get('genotype',''),
                    **condition(s),
                    'label':        s.get('label',''),
                    't_earliest_h': g.t_earliest_h  if g else None,
                    't_confirmed_h':g.t_confirmed_h if g else None,
                    'germinated':   g.germinated    if g else None,
                    'frame_earliest': g.frame_earliest if g else None,
                    'frame_confirmed':g.frame_confirmed if g else None,
                    'excluded':     bool(s.get('excluded')),     # left out of the curves and T50
                })
        pd.DataFrame(rows).to_csv(out/GERMINATION_PER_SEED,index=False)
        tick()

        # 2. T50 of each group and its comparison between groups
        tables = []
        for part in (sorted({s['condition'] for seeds in seeds_by_plate.values() for s in seeds})
                     if conditions else [None]):
            subset = seeds_by_plate if part is None else seeds_in_condition(seeds_by_plate, part)
            events = germination_events(subset, germination, measurements)
            if events:
                tables.extend(({'condition': part} if conditions else {}) | row
                              for row in germination_t50_table(events))
        if tables:
            pd.DataFrame(tables).to_csv(out/'germination_T50_per_group.csv', index=False)
        tick()

        # 3. Measurements CSV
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
                        'group_name': s.get('genotype',''),
                        **condition(s),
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

        # 4. Charts across every plate: all groups together, then each group.
        for group in (None, *self._germination_groups(session, germination)):
            figure = self._germination_chart(seeds_by_plate, rois, germination, measurements, conditions, group=group)
            if figure is not None:
                name = 'all groups' if group is None else f'group {file_name(group)}'
                figure.savefig(out / f'Germination for {name}.png')
            tick()

        # 5. Session JSON, beside the settings and debug files
        session['exported_at'] = datetime.now().isoformat()
        (out / PARAMETERS).mkdir(exist_ok=True)
        self._write_session(out / PARAMETERS / 'session.json', session)
        tick()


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


    @staticmethod
    def _write_rows(path, rows):
        with path.open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


    def _collect_session_data(self):
        """Collect the current GUI state into one JSON-serializable session dict."""
        if not self.experiment:
            return None
        perim_thresh, persist_n = self._track_parameters() or (DEFAULT_PERIM_THRESH, DEFAULT_PERSIST_N)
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
                        'condition': r.get('condition', ''),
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
                        'excluded': bool(s.get('excluded')),
                    }
                    for s in seeds
                ]
                for pid, seeds in self.plate_seeds.items()
            },
            # The root and shoot assays keep their setup here; the key predates them.
            'growth_change': {},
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
            'separate_conditions': self.separate_conditions.get(),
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

            if make_snapshot:
                stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
                self._write_session(session_dir / f'session_{stamp}.json', session)

        except Exception as e:
            print(f'[Session autosave] {e}')

    def _unsaved_assays(self):
        """Assays whose charts and tables changed since they were last saved; the subclass knows them."""
        return {}

    def _on_window_close(self):
        """Save latest session and timestamped snapshot before closing the GUI."""
        unsaved = self._unsaved_assays()
        if unsaved and not self._closing:
            answer = messagebox.askyesnocancel(
                'Unsaved results', f'{", ".join(unsaved)} changed since the last save.\n\n'
                'Save results before closing?', parent=self)
            if answer is None:
                return
            if answer:
                for save in unsaved.values():
                    save()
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

        # If the experiment folder moved, recover it from where the session file sits in it.
        if not folder_path or not folder_path.exists():
            if path.parent.name == SESSION_FOLDER and path.parent.parent.name == ANALYSIS:
                candidate = path.parent.parent.parent
            elif path.parent.name in LEGACY_SESSION_FOLDERS:
                candidate = path.parent.parent
            else:
                candidate = None
            if candidate is not None and candidate.exists():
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
                        'condition': str(r.get('condition') or ''),
                        **({'corners': r['corners']} if 'corners' in r else {}),
                    }
                    for r in rois
                ]

            # Restore seeds if present
            self.plate_seeds = {}
            for pid, seeds in session.get('plate_seeds', {}).items():
                # Renumbered on load: sessions from earlier versions may hold another order.
                self.plate_seeds[pid] = number_in_groups([
                    {
                        'id': s.get('id'),
                        'cx': s.get('cx'),
                        'cy': s.get('cy'),
                        'genotype': s.get('genotype', ''),
                        'label': s.get('label', ''),
                        'color': s.get('color', ''),
                        'plate_id': pid,
                        'roi_id': s.get('roi_id', 0),
                        'diameter_px': s.get('diameter_px', 22.0),
                        'area_px': s.get('area_px', 380.0),
                        'excluded': s.get('excluded') is True,
                    }
                    for s in seeds
                ])

            def finish_load():
                self.separate_conditions.set(session.get('separate_conditions') is True)
                self._on_exp_loaded()
                self._restore_drift_session(session)
                self._restore_growth_session(session.get('growth_change'), exp.plates)
                germination_params = session.get('germination_params', {})
                if not isinstance(germination_params, dict):
                    germination_params = {}
                if germination_params.get('method') == 'attached_growth':
                    self._persist_var.set(germination_params.get('persist_n', DEFAULT_PERSIST_N))
                    self._perim_var.set(germination_params.get('perim_thresh', DEFAULT_PERIM_THRESH))
                    if self._track_parameters() is None:
                        self._persist_var.set(DEFAULT_PERSIST_N)
                        self._perim_var.set(DEFAULT_PERIM_THRESH)
                saved_results = session.get('germination_results')
                self._restore_frame_ranges(self._track_ranges, germination_params.get('frame_ranges'), exp.plates,
                                           saved_results if isinstance(saved_results, dict) else ())
                self._restore_germination_results(saved_results)
                self._refresh_track_progress()

                plates = sorted(exp.plates.keys())

                self._drift_plate_combo.set_plates(plates)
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
        if self._germ_view.get() != PLATE_VIEW:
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
        self._germ_tree.configure(displaycolumns=[c for c in self._germ_tree['columns']
                                                  if c != 'Condition' or self.separate_conditions.get()])
        seeds = self.plate_seeds.get(pid, [])
        germ  = self.plate_germ.get(pid, {})
        conditions = {r['id']: r.get('condition') or '—' for r in self.plate_rois.get(pid, [])}
        for seed in seeds:
            g = germ.get(seed['id'])
            frame = g.frame_reported if g else None
            elapsed_h = g.t_reported_h if g else None
            status = '—' if g is None else ('Yes' if g.germinated else 'No')
            frame_txt = str(frame + 1) if frame is not None else '—'
            time_txt = f"{elapsed_h:.1f}" if elapsed_h is not None else '—'
            iid= f'{pid}_{seed["id"]}'
            self._germ_tree.insert('','end',iid=iid,
                values=('☐' if seed.get('excluded') else '☑', seed.get('genotype') or 'Unassigned',
                        conditions.get(seed.get('roi_id'), '—'),
                        seed.get('group_num', seed['id']), status, frame_txt, time_txt),
                tags=('excluded',) if seed.get('excluded') else ())

    def _germ_tree_click(self, event):
        """Include toggles a seed in or out of the germination analysis: its curves, T50 and saved summaries."""
        tree = self._germ_tree
        if (tree.identify_region(event.x, event.y) != 'cell'
                or tree.column(tree.identify_column(event.x), 'id') != 'Include'):
            return None
        iid = tree.identify_row(event.y)
        if iid:
            tree.focus(iid)
            tree.selection_set(iid)
            self._germ_set_excluded(iid)
        return 'break'

    def _germ_tree_toggle(self, _event=None):
        selected = self._germ_tree.selection()
        if selected:
            self._germ_set_excluded(selected[0])
        return 'break'

    def _germ_set_excluded(self, iid):
        if self.inputs_locked():
            return
        pid, sid = iid.rsplit('_', 1)
        seed = next((s for s in self.plate_seeds.get(pid, []) if str(s['id']) == sid), None)
        if seed is None:
            return
        seed['excluded'] = not seed.get('excluded')
        self._clear_germ_charts()
        live = getattr(self, '_live', None)
        if live is not None:
            live.invalidate()
        self._refresh_germ_table()
        self._germ_tree.selection_set(iid)
        self._autosave_session()
