"""
spiro_base.py  —  foundation of SPIRO Analyzer
==============================================
The window, theme and shared controls, plus experiment loading, scale calibration,
drift correction, seed detection and germination. spiro_analyzer_openCV.py builds
the SPIRO Analyzer interface on top of SpiroBase.
"""

import tkinter as tk
from tkinter import ttk
import tkinter.font as tkfont
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

import matplotlib
matplotlib.use('Agg')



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


def plate_labels(plates):
    """(plate id, 'Plate N') in plate order, numbered as the plate selectors number them."""
    plates = list(plates)
    numbers = [int(pid[5:]) for pid in plates if pid.startswith('plate') and pid[5:].isdecimal()]
    if len(set(numbers)) == len(plates):
        return [(pid, f'Plate {number}') for number, pid in sorted(zip(numbers, plates))]
    return [(pid, f'Plate {i}') for i, pid in enumerate(sorted(plates), 1)]


SCOPE_INDENT = '      '


class ScopeChooser(ttk.Combobox):
    """What a sample list or chart covers: the experiment, one plate, or one group on a plate.

    The list shows Experiment, each plate indented under it and each plate's groups indented under the
    plate. plates() gives [(plate id, [group names])]. chosen() is (plate id or None, group or None).
    """

    def __init__(self, parent, plates, on_change, width=16):
        super().__init__(parent, state='readonly', width=width, font=UI_FONT, postcommand=self._fill)
        self.plates = plates
        self.on_change = on_change
        self.scope = (None, None)
        self._items = []
        self.bind('<<ComboboxSelected>>', self._chosen)
        self.show()

    def _entries(self):
        plates = dict(self.plates())
        items = [('Experiment', (None, None))]
        for i, (pid, label) in enumerate(plate_labels(plates), 1):
            items.append((SCOPE_INDENT + label, (pid, None)))
            for name in plates[pid]:
                # Zero-width spaces keep a group name that recurs on several plates a separate entry.
                items.append((2 * SCOPE_INDENT + name + '​' * i, (pid, name)))
        return items

    def _fill(self):
        self._items = self._entries()
        self['values'] = [text for text, _ in self._items]

    def _chosen(self, _event=None):
        index = self.current()
        if 0 <= index < len(self._items):
            self.scope = self._items[index][1]
        self.show()
        self.on_change()

    def chosen(self):
        """The scope; back at the experiment once its plate or group is gone."""
        pid, group = self.scope
        plates = dict(self.plates())
        if pid is not None and (pid not in plates or (group is not None and group not in plates[pid])):
            self.scope = (None, None)
        return self.scope

    def plate_name(self, pid):
        return dict(plate_labels(dict(self.plates()))).get(pid, pid)

    def show(self):
        pid, group = self.chosen()
        self.set('Experiment' if pid is None else self.plate_name(pid) if group is None
                 else f'{group} · {self.plate_name(pid)}')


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


PLATE_INTERIOR = (0.17, 0.085, 0.80, 0.86)     # x0, y0, x1, y1 as fractions of the frame


def _plate_interior(shape, roi=None):
    """The plate inset in pixels of an image of this shape: the experiment's crop (x0, y0, x1, y1 as
    fractions of the frame) when one is given, otherwise a fixed inset, independent of frame and warp."""
    h, w = shape[:2]
    x0, y0, x1, y1 = roi or PLATE_INTERIOR
    return slice(round(h * y0), round(h * y1)), slice(round(w * x0), round(w * x1))

def _preview_geometry(image, canvas, zoom, pan, interior):
    """interior: False for the whole frame, True for the fixed plate inset, or a crop (x0, y0, x1, y1)."""
    h, w = image.shape[:2]
    roi = interior if isinstance(interior, tuple) else None
    rows, cols = _plate_interior(image.shape, roi) if interior else (slice(0, h), slice(0, w))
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


    # ══════════════════════════════════════════════════════════════════
    # ZOOM CANVAS HANDLE INTERACTION (Tab1 zoom panel)
    # ══════════════════════════════════════════════════════════════════


