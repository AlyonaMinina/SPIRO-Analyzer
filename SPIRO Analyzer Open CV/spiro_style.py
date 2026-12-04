"""Rounded, anti-aliased sliders, scrollbars and control groups for the SPIRO v2 dark theme.

Tk draws canvas shapes without anti-aliasing, so the rounded parts are rendered with
Pillow at four times their size and scaled down.
"""

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from PIL import Image, ImageDraw, ImageFilter, ImageTk

import spiro_gui
from spiro_gui import BG, BG3, FG, PANEL, PANEL_BORDER, RoundedButton, SpiroSlider
from spiro_gui import SPIRO_G as SPIRO_GREEN

SUPERSAMPLE = 4

# Two background levels (page, and panels/tables), one level for controls, and softer text.
PALETTE = dict(
    BG='#111312',            # page
    BG2='#111312',           # toolbars sit on the page level
    PANEL='#1a1d1b',         # sidebar sections, cards and tables
    PANEL_BORDER='#2b302c',
    BG3='#242824',           # controls
    BG4='#2f342f',           # control hover
    BORDER='#2a2e2b',
    FG='#a4aaa2',            # body text
)
# Agency FB is a condensed display face: below 15 pt Windows runs letter pairs such as "ft" together.
FONT_SIZES = dict(UI_FONT_SIZE=16, SMALL_FONT_SIZE=15, HEADER_FONT_SIZE=17)
# Green is kept for actions and the current state; other text uses these inks.
HEADING = '#cfd4cc'
HINT = '#8b9288'
WARNING = '#e2b04a'
STRIPE = '#1e221f'
MASK_CASING = '#101214'

# Background of the rounded groups that hold playback controls.
PILL = '#171a18'

# Knob gradients from top to bottom.
# Flat slider knobs and tracks: single colours, no gloss or shadow.
KNOB = '#6fbe44'
KNOB_HOVER = '#8ad262'
KNOB_DISABLED = '#5d635b'
KNOB_RING = '#111312'
FILL = ('#5aa936', '#5aa936')
TRACK = ('#2a2e2a', '#2a2e2a')
TRACK_OUTLINE = '#343a31'


def _rgba(color, alpha=255):
    color = color.lstrip('#')
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4)) + (alpha,)


def _gradient(size, top, bottom, *, horizontal=False):
    """A linear gradient; horizontal gradients run from the edges to a lit centre."""
    width, height = size
    if horizontal:
        line = Image.new('RGBA', (width, 1))
        for x in range(width):
            # Brightest a third of the way across, like light from the upper left.
            t = min(1.0, abs(x / max(1, width - 1) - .35) / .65)
            line.putpixel((x, 0), _mix(top, bottom, t))
        return line.resize((width, height))
    column = Image.new('RGBA', (1, height))
    for y in range(height):
        column.putpixel((0, y), _mix(top, bottom, y / max(1, height - 1)))
    return column.resize((width, height))


def _mix(a, b, t):
    a, b = _rgba(a), _rgba(b)
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def _render(size, draw, background=None):
    """Draw at SUPERSAMPLE scale and shrink, optionally onto a solid background."""
    width, height = size
    big = Image.new('RGBA', (width * SUPERSAMPLE, height * SUPERSAMPLE), (0, 0, 0, 0))
    draw(big, SUPERSAMPLE)
    image = big.resize(size, Image.LANCZOS)
    if background is None:
        return image
    base = Image.new('RGBA', size, _rgba(background))
    base.alpha_composite(image)
    return base


def _rounded(image, box, radius, fill=None, outline=None, width=1, gradient=None, horizontal=False):
    x0, y0, x1, y1 = (round(v) for v in box)
    mask = Image.new('L', image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((x0, y0, x1, y1), radius, fill=255)
    if gradient is not None:
        layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
        layer.paste(_gradient((x1 - x0 + 1, y1 - y0 + 1), *gradient, horizontal=horizontal), (x0, y0))
        image.paste(layer, (0, 0), mask)
    elif fill is not None:
        image.paste(Image.new('RGBA', image.size, _rgba(fill)), (0, 0), mask)
    if outline is not None:
        ImageDraw.Draw(image).rounded_rectangle((x0, y0, x1, y1), radius, outline=_rgba(outline), width=width)


def knob_image(diameter, colors=KNOB, background=None):
    """A glossy green knob with a soft shadow, in a square of side diameter + 4."""
    side = diameter + 4

    def draw(image, s):
        d, pad = diameter * s, 2 * s
        # Flat: one solid colour, with a dark ring that separates it from the green part of the track.
        ImageDraw.Draw(image).ellipse((pad, pad, pad + d, pad + d), fill=_rgba(colors),
                                      outline=_rgba(KNOB_RING), width=round(2 * s))

    return _render((side, side), draw, background)


def track_image(width, height, thickness, *, filled=False, background=None):
    """A rounded slider track, recessed when empty and green when filled."""
    def draw(image, s):
        top = (height * s - thickness * s) / 2
        box = (0, top, width * s - 1, top + thickness * s - 1)
        _rounded(image, box, thickness * s / 2, gradient=FILL if filled else TRACK,
                 outline='#3d7a22' if filled else TRACK_OUTLINE, width=s)

    return _render((width, height), draw, background)


def pill_image(size, radius, fill, outline, background):
    def draw(image, s):
        _rounded(image, (0, 0, size[0] * s - 1, size[1] * s - 1), radius * s, fill=fill,
                 outline=outline, width=s)

    return _render(size, draw, background)


def thumb_image(length, thickness, colors, background, *, vertical=True):
    """A rounded scrollbar thumb, shaded across its width like a cylinder."""
    size = (thickness, length) if vertical else (length, thickness)

    def draw(image, s):
        box = (s, s, size[0] * s - 1 - s, size[1] * s - 1 - s)
        # Vertical thumbs are lit across their width; horizontal ones from top to bottom.
        _rounded(image, box, (thickness - 2) * s / 2, gradient=colors, horizontal=vertical)

    return _render(size, draw, background)


class SleekSlider(SpiroSlider):
    """SpiroSlider drawn as a rounded track that fills with green up to a glossy knob."""

    def __init__(self, parent, *args, bg=None, **kwargs):
        bg = self._bg = bg or BG
        self._hover = False
        self._cache = {}
        self._photo = None
        super().__init__(parent, *args, **kwargs)
        tk.Canvas.configure(self, bg=bg)
        self.bind('<Enter>', lambda _e: self._set_hover(True), add='+')
        self.bind('<Leave>', lambda _e: self._set_hover(False), add='+')

    def _set_hover(self, hover):
        self._hover = hover
        self._draw()

    def _on_release(self, event):
        super()._on_release(event)
        self._draw()

    def _parts(self, width, height):
        key = (width, height)
        if key not in self._cache:
            r = self.knob_radius
            track = dict(thickness=6, background=self._bg)
            self._cache = {key: (
                track_image(width - 2 * r + 12, height, filled=False, **track),
                track_image(width - 2 * r + 12, height, filled=True, **track),
                knob_image(2 * r - 4, KNOB), knob_image(2 * r - 4, KNOB_HOVER))}
        return self._cache[key]

    def _draw(self):
        if not hasattr(self, '_cache'):
            return
        self.delete('all')
        width = max(self.winfo_width(), 2) if self.winfo_ismapped() else self.length
        height = max(self.winfo_height(), 2) if self.winfo_ismapped() else self.height
        empty, filled, knob, hover = self._parts(width, height)
        r = self.knob_radius
        x = self._value_to_x(self._value())
        image = Image.new('RGBA', (width, height), _rgba(self._bg))
        image.alpha_composite(empty, (r - 6, 0))
        cut = max(0, round(x) - (r - 6))
        if cut:
            image.alpha_composite(filled.crop((0, 0, min(cut, filled.width), height)), (r - 6, 0))
        knob = hover if self._hover or self._dragging else knob
        image.alpha_composite(knob, (max(0, round(x - knob.width / 2)), max(0, round(height / 2 - knob.height / 2))))
        self._photo = ImageTk.PhotoImage(image)
        self.create_image(0, 0, anchor='nw', image=self._photo)


class SleekButton(RoundedButton):
    """RoundedButton at a lighter 32 px height."""

    def __init__(self, parent, text='', command=None, width=None, height=32, primary=False, radius=8, **kwargs):
        super().__init__(parent, text=text, command=command, width=width, height=height, primary=primary,
                         radius=radius, **kwargs)


def use_palette(*modules):
    """Swap in the lighter palette, fonts and buttons before any widget is built.

    The base theme reads these module constants when it styles widgets, so they are
    replaced in spiro_gui and in every module that imported them by name.
    """
    for module in (spiro_gui, *modules):
        for name, value in {**PALETTE, **FONT_SIZES}.items():
            if hasattr(module, name):
                setattr(module, name, value)
        if hasattr(module, 'RoundedButton'):
            module.RoundedButton = SleekButton


def share_fonts(*modules):
    """Copy the font tuples the base theme just built into modules that imported them by name."""
    for module in modules:
        for name in ('UI_FONT', 'UI_FONT_BOLD', 'UI_FONT_SM', 'UI_FONT_SM_BOLD'):
            if hasattr(module, name):
                setattr(module, name, getattr(spiro_gui, name))


def indicator_image(kind, state, background, size=16, gap=7):
    """A checkbox (rounded square) or radio button (circle), with room for the label after it."""
    on = 'on' in state

    def draw(image, s):
        d, top = size * s, s
        box = (s, top, d - s, top + d - 2 * s)
        shape = ImageDraw.Draw(image)
        if 'disabled' in state:
            fill, edge = ('#4b504a' if on else '#1d201e'), '#4b504a'
        elif on:
            fill, edge = None, '#3d7a22'
        else:
            fill, edge = '#161917', SPIRO_GREEN if 'hover' in state else '#7f877c'
        if kind == 'check':
            if on and 'disabled' not in state:
                _rounded(image, box, 3.5 * s, gradient=FILL)
            else:
                _rounded(image, box, 3.5 * s, fill=fill)
            ImageDraw.Draw(image).rounded_rectangle(box, 3.5 * s, outline=_rgba(edge), width=round(1.5 * s))
            if on:
                mark = [(.27 * d, .52 * d + top), (.44 * d, .68 * d + top), (.74 * d, .33 * d + top)]
                shape.line(mark, fill=_rgba('#0f1a0a'), width=round(2.2 * s), joint='curve')
        else:
            shape.ellipse(box, fill=_rgba(fill or '#161917'), outline=_rgba(edge), width=round(1.5 * s))
            if on:
                inset = .27 * d
                dot = (box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset)
                shape.ellipse(dot, fill=_rgba('#7f877c' if 'disabled' in state else KNOB))

    return _render((size + gap, size), draw, background)


def mask_swatch(color, background, length=18, height=12):
    """A short line in a mask colour, for legends beside neutral text."""
    def draw(image, s):
        y = height * s / 2
        line = ImageDraw.Draw(image)
        line.line([(2 * s, y), ((length - 2) * s, y)], fill=_rgba(color), width=3 * s)

    return _render((length, height), draw, background)


def stripe_tables():
    """Shade every other row of every table, re-counting when rows are added at the end."""
    if getattr(ttk.Treeview, '_spiro_striped', False):
        return
    insert = ttk.Treeview.insert

    def striped(tree, parent, index, iid=None, **options):
        if parent == '' and index == 'end' and len(tree.get_children()) % 2:
            tags = options.get('tags', ())
            options['tags'] = ((tags,) if isinstance(tags, str) else tuple(tags)) + ('spiro_stripe',)
            tree.tag_configure('spiro_stripe', background=STRIPE)
        return insert(tree, parent, index, iid, **options)

    ttk.Treeview.insert = striped
    ttk.Treeview._spiro_striped = True


def apply_sleek_theme(root):
    """Rounded ttk scales, scrollbars, indicators and control groups. Call after the base SPIRO theme."""
    style = ttk.Style(root)
    images = root.__dict__.setdefault('_sleek_images', [])

    def photo(image):
        images.append(ImageTk.PhotoImage(image))
        return images[-1]

    # Checkboxes and radio buttons: no box around the label, but a clearly drawn indicator.
    for kind, widget in (('check', 'Checkbutton'), ('radio', 'Radiobutton')):
        for prefix, background in (('', BG), ('Panel.', PANEL)):
            element = f'Sleek.{prefix}{widget}.indicator'
            states = {name: photo(indicator_image(kind, name, background)) for name in (
                'off', 'off hover', 'on', 'disabled off', 'disabled on')}
            style.element_create(element, 'image', states['off'],
                                 ('disabled selected', states['disabled on']), ('disabled', states['disabled off']),
                                 ('selected', states['on']), ('active', states['off hover']))
            style.layout(f'{prefix}T{widget}', [(f'{widget}.padding', {'sticky': 'nswe', 'children': [
                (element, {'side': 'left', 'sticky': ''}),
                (f'{widget}.focus', {'side': 'left', 'sticky': 'w', 'children': [
                    (f'{widget}.label', {'sticky': 'nswe'})]})]})])
            style.configure(f'{prefix}T{widget}', padding=(2, 2, 6, 2), focuscolor=background,
                            background=background)
            style.map(f'{prefix}T{widget}', background=[('', background)],
                      foreground=[('disabled', '#5d635b'), ('active', HEADING), ('', FG)])

    # Text: headings and table headers in a light neutral ink rather than green.
    style.configure('TLabelframe.Label', foreground=HEADING)
    style.configure('TLabelframe', foreground=HEADING)
    # Rows fit the table font with a little air, whatever the display scaling.
    linespace = tkfont.Font(root, font=spiro_gui.UI_FONT_SM).metrics('linespace')
    style.configure('Treeview', background=PANEL, fieldbackground=PANEL, rowheight=linespace + 6,
                    bordercolor=PANEL_BORDER,
                    lightcolor=PANEL_BORDER, darkcolor=PANEL_BORDER)
    style.map('Treeview', background=[('selected', '#2c3a26')], foreground=[('selected', HEADING)])
    style.configure('Treeview.Heading', foreground=HEADING, background=BG3, padding=(6, 3))
    style.configure('TCombobox', arrowcolor=FG)
    style.configure('TSpinbox', arrowcolor=FG)
    # Number boxes, such as the frame number, keep a quiet border when hovered or typed in.
    quiet = [('', spiro_gui.BORDER)]
    style.map('TSpinbox', bordercolor=quiet, lightcolor=quiet, darkcolor=quiet,
              selectbackground=[('', spiro_gui.BG3)], selectforeground=[('', HEADING)])
    style.configure('TButton', padding=(12, 4))
    style.configure('Hint.TLabel', foreground=HINT)
    style.configure('Heading.TLabel', foreground=HEADING)
    style.configure('Warning.TLabel', foreground=WARNING)
    stripe_tables()

    # Rounded groups for related controls, such as the frame and speed sliders.
    style.element_create('Pill.border', 'image', photo(pill_image((32, 32), 11, PILL, PANEL_BORDER, BG)),
                         border=12, sticky='nsew')
    style.layout('Pill.TFrame', [('Pill.border', {'sticky': 'nswe'})])
    style.configure('Pill.TFrame', padding=(12, 3, 10, 3))
    style.configure('Pill.TLabel', background=PILL)

    # Setting sliders sit on the sidebar panels.
    knob = 18
    style.element_create('Sleek.Horizontal.Scale.trough', 'image',
                         photo(track_image(knob + 8, knob + 4, 6, background=PANEL)),
                         border=(knob // 2 + 2, 0), sticky='ew')
    style.element_create('Sleek.Horizontal.Scale.slider', 'image', photo(knob_image(knob, KNOB, PANEL)),
                         ('disabled', photo(knob_image(knob, KNOB_DISABLED, PANEL))),
                         ('pressed', photo(knob_image(knob, KNOB_HOVER, PANEL))),
                         ('active', photo(knob_image(knob, KNOB_HOVER, PANEL))))
    style.layout('Horizontal.TScale', [('Sleek.Horizontal.Scale.trough', {'sticky': 'nswe', 'children': [
        ('Sleek.Horizontal.Scale.slider', {'side': 'left', 'sticky': ''})]})])
    style.configure('Horizontal.TScale', background=PANEL)

    # Scrollbars: a slim trough without arrows and a rounded green thumb that brightens on hover.
    rest, lit = ('#5ea63a', '#2f5a1d'), ('#8fd463', '#4a9628')
    for orient, vertical in (('Vertical', True), ('Horizontal', False)):
        element = f'Sleek.{orient}.Scrollbar.thumb'
        style.element_create(element, 'image', photo(thumb_image(30, 12, rest, BG, vertical=vertical)),
                             ('pressed', photo(thumb_image(30, 12, lit, BG, vertical=vertical))),
                             ('active', photo(thumb_image(30, 12, lit, BG, vertical=vertical))),
                             border=(0, 7) if vertical else (7, 0), sticky='nswe')
        style.layout(f'{orient}.TScrollbar', [(f'{orient}.Scrollbar.trough', {
            'sticky': 'ns' if vertical else 'ew',
            'children': [(element, {'expand': '1', 'sticky': 'nswe'})]})])
        style.configure(f'{orient}.TScrollbar', troughcolor=BG, background=BG, bordercolor=BG,
                        lightcolor=BG, darkcolor=BG, gripcount=0, arrowsize=12)
