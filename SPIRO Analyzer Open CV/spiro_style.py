"""Rounded, anti-aliased sliders, scrollbars and control groups for the SPIRO v2 dark theme.

Tk draws canvas shapes without anti-aliasing, so the rounded parts are rendered with
Pillow at four times their size and scaled down.
"""

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

import spiro_base
from spiro_base import BG, BG3, DISABLED_FG, FG, PANEL, PANEL_BORDER, RoundedButton, SpiroSlider
from spiro_base import SPIRO_G as SPIRO_GREEN

SUPERSAMPLE = 4

# The colours are spiro_base's (after the SPIRO imager's web interface).
# Agency FB is a condensed display face: below 15 pt Windows runs letter pairs such as "ft" together.
FONT_SIZES = dict(UI_FONT_SIZE=16, SMALL_FONT_SIZE=15, HEADER_FONT_SIZE=17)
# Green is kept for actions and the current state; other text uses these inks.
HEADING = '#ffffff'
HINT = '#a0a0a0'
WARNING = '#f0be55'
STRIPE = '#313131'
MASK_CASING = '#101214'

# Background of the rounded groups that hold playback controls.
PILL = '#2a2a2a'

# Flat slider knobs and tracks, as on the imager, in SPIRO green. The frame and speed sliders fill with the
# progress gradient (black to SPIRO green).
KNOB = SPIRO_GREEN
KNOB_HOVER = '#b6ea2e'
KNOB_DISABLED = '#6a6a6a'
KNOB_RING = '#1e1e1e'
TRACK = '#5f5f5f'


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


def _rounded(image, box, radius, fill=None, outline=None, width=1, gradient=None, horizontal=False, stops=None):
    """Fill a rounded box with a colour, a two-colour gradient, or a left-to-right gradient through stops."""
    x0, y0, x1, y1 = (round(v) for v in box)
    mask = Image.new('L', image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((x0, y0, x1, y1), radius, fill=255)
    if stops is not None:
        layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
        layer.paste(spiro_base.gradient_strip(x1 - x0 + 1, y1 - y0 + 1, stops).convert('RGBA'), (x0, y0))
        image.paste(layer, (0, 0), mask)
    elif gradient is not None:
        layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
        layer.paste(_gradient((x1 - x0 + 1, y1 - y0 + 1), *gradient, horizontal=horizontal), (x0, y0))
        image.paste(layer, (0, 0), mask)
    elif fill is not None:
        image.paste(Image.new('RGBA', image.size, _rgba(fill)), (0, 0), mask)
    if outline is not None:
        ImageDraw.Draw(image).rounded_rectangle((x0, y0, x1, y1), radius, outline=_rgba(outline), width=width)


def knob_image(diameter, colors=KNOB, background=None):
    """A flat round knob with a dark ring that sets it off from the track, in a square of side diameter + 4."""
    side = diameter + 4

    def draw(image, s):
        d, pad = diameter * s, 2 * s
        ImageDraw.Draw(image).ellipse((pad, pad, pad + d, pad + d), fill=_rgba(colors),
                                      outline=_rgba(KNOB_RING), width=round(2 * s))

    return _render((side, side), draw, background)


def track_image(width, height, thickness, *, filled=False, background=None):
    """A rounded slider track: grey when empty; filled, the progress gradient from black to SPIRO green."""
    def draw(image, s):
        top = (height * s - thickness * s) / 2
        box = (0, top, width * s - 1, top + thickness * s - 1)
        if filled:
            _rounded(image, box, thickness * s / 2, stops=spiro_base.PROGRESS_GRADIENT)
        else:
            _rounded(image, box, thickness * s / 2, fill=TRACK)

    return _render((width, height), draw, background)


def round_box(radius, fill, outline=None, *, top_only=False, open_bottom=False, background=None):
    """A rounded box for 9-slice ttk image elements, its corners in the background colour (transparent
    without one). top_only rounds the top corners alone; open_bottom also leaves out the bottom edge
    (a selected tab that runs into its page).

    The middle is large: Tk fills a stretched element by repeating the middle of its image, and a
    middle only a few pixels wide meant thousands of copies per widget and a slow start. Elements made
    from these need width=1, height=1, or the image size becomes their minimum size.
    """
    width, height = 2 * radius + 256, 2 * radius + 64

    def draw(image, s):
        box = (0, 0, width * s - 1, height * s - 1 + (radius * s if open_bottom else 0))
        corners = (True, True, False, False) if top_only or open_bottom else None
        ImageDraw.Draw(image).rounded_rectangle(box, radius * s, fill=_rgba(fill),
                                                outline=_rgba(outline) if outline else None, width=s,
                                                corners=corners)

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
    """SpiroSlider drawn as a rounded track that fills with the progress gradient up to a flat knob."""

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

    def __init__(self, parent, text='', command=None, width=None, height=32, primary=False, radius=spiro_base.PREVIEW_RADIUS, **kwargs):
        super().__init__(parent, text=text, command=command, width=width, height=height, primary=primary,
                         radius=radius, **kwargs)


def use_sleek_style(*modules):
    """Swap in the font sizes and buttons before any widget is built.

    The base theme reads these module constants when it styles widgets, so they are
    replaced in spiro_base and in every module that imported them by name.
    """
    for module in (spiro_base, *modules):
        for name, value in FONT_SIZES.items():
            if hasattr(module, name):
                setattr(module, name, value)
        if hasattr(module, 'RoundedButton'):
            module.RoundedButton = SleekButton


def share_fonts(*modules):
    """Copy the font tuples the base theme just built into modules that imported them by name."""
    for module in modules:
        for name in ('UI_FONT', 'UI_FONT_BOLD', 'UI_FONT_SM'):
            if hasattr(module, name):
                setattr(module, name, getattr(spiro_base, name))


def indicator_image(kind, state, background, size=16, gap=7):
    """A checkbox (rounded square) or radio button (circle), with room for the label after it."""
    on = 'on' in state

    def draw(image, s):
        d, top = size * s, s
        box = (s, top, d - s, top + d - 2 * s)
        shape = ImageDraw.Draw(image)
        if 'disabled' in state:
            fill, edge = ('#5a5a5a' if on else '#333333'), '#5a5a5a'
        elif on:
            # A ticked box is filled green; a selected radio button keeps a dark centre around its dot.
            fill, edge = (SPIRO_GREEN if kind == 'check' else None), SPIRO_GREEN
        else:
            fill, edge = '#262626', SPIRO_GREEN if 'hover' in state else '#8c8c8c'
        if kind == 'check':
            _rounded(image, box, 3.5 * s, fill=fill)
            ImageDraw.Draw(image).rounded_rectangle(box, 3.5 * s, outline=_rgba(edge), width=round(1.5 * s))
            if on:
                mark = [(.27 * d, .52 * d + top), (.44 * d, .68 * d + top), (.74 * d, .33 * d + top)]
                shape.line(mark, fill=_rgba('#0f1a0a'), width=round(2.2 * s), joint='curve')
        else:
            shape.ellipse(box, fill=_rgba(fill or '#262626'), outline=_rgba(edge), width=round(1.5 * s))
            if on:
                inset = .27 * d
                dot = (box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset)
                shape.ellipse(dot, fill=_rgba('#8c8c8c' if 'disabled' in state else KNOB))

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


_BUTTON_CHILDREN = [('Button.focus', {'sticky': 'nswe', 'children': [
    ('Button.padding', {'sticky': 'nswe', 'children': [('Button.label', {'sticky': 'nswe'})]})]})]
_made_elements = set()


def _button_element(style, photo, background, top_only=False):
    """The rounded button element for buttons on one background colour, made once.

    The corners are painted in that colour rather than left transparent: Tk on Windows draws images
    with transparency very slowly, which made the window take seconds longer to appear.
    """
    b = spiro_base
    name = f'Round{"Top" if top_only else ""}{background.lstrip("#")}.Button.border'
    if name not in _made_elements:
        def box(fill, outline):
            return photo(round_box(b.PREVIEW_RADIUS, fill, outline, top_only=top_only, background=background))

        style.element_create(name, 'image', box(b.BG3, b.BORDER),
                             ('disabled', box(b.BG3, b.BORDER)),
                             ('pressed', box(b.PRESSED, SPIRO_GREEN)),
                             ('active', box(b.BG4, SPIRO_GREEN)),
                             border=b.PREVIEW_RADIUS + 2, padding=2, width=1, height=1, sticky='nsew')
        _made_elements.add(name)
    return name


def _round_corners(root, style, photo):
    """Buttons, tabs and cards with the rounded corners of the plate previews."""
    radius = spiro_base.PREVIEW_RADIUS
    border = radius + 2
    b = spiro_base

    def box(fill, outline=None, **kind):
        return photo(round_box(radius, fill, outline, background=b.BG, **kind))

    for top_only, layout in ((False, 'TButton'), (True, 'Open.SidebarStep.TButton')):
        element = _button_element(style, photo, b.BG, top_only)
        style.layout(layout, [(element, {'sticky': 'nswe', 'children': _BUTTON_CHILDREN})])
    style.configure('Open.SidebarStep.TButton', anchor='w', font=b.UI_FONT_BOLD)

    # Tabs: rounded on top; the selected one runs into its page.
    style.element_create('Round.tab', 'image', box(b.PANEL, b.BORDER, top_only=True),
                         ('selected', box(b.BG, b.BORDER, open_bottom=True)),
                         ('active', box('#323232', b.BORDER, top_only=True)),
                         border=border, padding=2, width=1, height=1, sticky='nsew')
    style.layout('TNotebook.Tab', [('Round.tab', {'sticky': 'nswe', 'children': [
        ('Notebook.padding', {'side': 'top', 'sticky': 'nswe', 'children': [
            ('Notebook.label', {'side': 'top', 'sticky': ''})]})]})])
    style.configure('TNotebook.Tab', background=b.BG, padding=(16, 3))
    style.map('TNotebook.Tab', background=[('', b.BG)])

    # Cards (sidebar steps): a rounded box, or one rounded only at the bottom below an open step's header.
    style.element_create('Round.card', 'image', box(b.PANEL), border=border, padding=0, width=1, height=1, sticky='nsew')
    flat_top = round_box(radius, b.PANEL, background=b.BG).transpose(Image.FLIP_TOP_BOTTOM)
    ImageDraw.Draw(flat_top).rectangle((0, 0, flat_top.width - 1, radius + 2), fill=_rgba(b.PANEL))
    style.element_create('RoundBottom.card', 'image', photo(flat_top), border=border, padding=0, width=1, height=1, sticky='nsew')
    for name, element in (('Card.TFrame', 'Round.card'), ('CardBody.TFrame', 'RoundBottom.card')):
        style.layout(name, [(element, {'sticky': 'nswe', 'children': [('Frame.padding', {'sticky': 'nswe'})]})])
        style.configure(name, background=b.BG)
    # Widgets inside these sit on the box's fill. A step card holds only its header, which lies against
    # the card's rounded edge and so keeps the page colour in its corners.
    b.ROUNDED_FRAME_FILL.update({'CardBody.TFrame': b.PANEL, 'Pill.TFrame': PILL})

    # The divider between the sidebar and the preview: a hairline in a wider grab area, no grip.
    grab = 9
    # Side-by-side panes are split by a Vertical.Sash (a vertical line), stacked ones by a Horizontal.Sash.
    long = 64     # a long middle, so Tk repeats it few times along the divider
    for orient, size, line in (('Vertical', (grab, long), (grab // 2, 0, grab // 2, long - 1)),
                               ('Horizontal', (long, grab), (0, grab // 2, long - 1, grab // 2))):
        sash = Image.new('RGB', size, b.BG)
        ImageDraw.Draw(sash).line(line, fill=b.BORDER, width=1)
        style.element_create(f'Thin.{orient}.sash', 'image', photo(sash), border=grab // 2, sticky='nsew')
        style.layout(f'{orient}.Sash', [(f'Thin.{orient}.sash', {'sticky': 'nswe'})])
    style.configure('Sash', sashthickness=grab, gripcount=0)

    root.bind_class('TButton', '<Map>', lambda event: fit_corners(event.widget, style, photo), add='+')


def fit_corners(button, style, photo):
    """Give a rounded button the colour of what it sits on in its corners."""
    if not isinstance(button, ttk.Button):
        return
    background = spiro_base.visible_background(button.master)
    base = str(button.cget('style')) or 'TButton'
    if background.lower() == spiro_base.BG.lower() or base.startswith('On'):
        return
    name = f'On{background.lstrip("#")}.{base}'
    element = _button_element(style, photo, background, top_only=base.startswith('Open.'))
    style.layout(name, [(element, {'sticky': 'nswe', 'children': _BUTTON_CHILDREN})])
    button.configure(style=name)


def apply_sleek_theme(root):
    """Rounded ttk scales, scrollbars, indicators and control groups. Call after the base SPIRO theme."""
    style = ttk.Style(root)
    images = root.__dict__.setdefault('_sleek_images', [])

    def photo(image):
        # Fully opaque images go to Tk without an alpha channel: Tk draws those much faster.
        if image.mode == 'RGBA' and image.getchannel('A').getextrema()[0] == 255:
            image = image.convert('RGB')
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
                      foreground=[('disabled', DISABLED_FG), ('active', HEADING), ('', FG)])

    # Text: headings and table headers in a light neutral ink rather than green.
    style.configure('TLabelframe.Label', foreground=HEADING)
    style.configure('TLabelframe', foreground=HEADING)
    # Rows fit the table font with a little air, whatever the display scaling.
    linespace = tkfont.Font(root, font=spiro_base.UI_FONT_SM).metrics('linespace')
    style.configure('Treeview', background=PANEL, fieldbackground=PANEL, rowheight=linespace + 6,
                    bordercolor=PANEL_BORDER,
                    lightcolor=PANEL_BORDER, darkcolor=PANEL_BORDER)
    style.map('Treeview', background=[('selected', spiro_base.SELECTED)], foreground=[('selected', HEADING)])
    style.configure('Treeview.Heading', foreground=HEADING, background=BG3, padding=(6, 3))
    style.configure('TCombobox', arrowcolor=FG)
    style.configure('TSpinbox', arrowcolor=FG)
    # Number boxes, such as the frame number, keep a quiet border when hovered or typed in.
    quiet = [('', spiro_base.BORDER)]
    style.map('TSpinbox', bordercolor=quiet, lightcolor=quiet, darkcolor=quiet,
              selectbackground=[('', spiro_base.BG3)], selectforeground=[('', HEADING)])
    style.configure('TButton', padding=(12, 4))
    style.configure('Hint.TLabel', foreground=HINT)
    style.configure('Heading.TLabel', foreground=HEADING)
    style.configure('Warning.TLabel', foreground=WARNING)
    stripe_tables()

    _round_corners(root, style, photo)

    # Rounded groups for related controls, such as the frame and speed sliders.
    radius = spiro_base.PREVIEW_RADIUS
    style.element_create('Pill.border', 'image',
                         photo(pill_image((2 * radius + 256, 2 * radius + 64), radius, PILL, PANEL_BORDER, BG)),
                         border=radius + 1, width=1, height=1, sticky='nsew')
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

    # Scrollbars: a slim trough without arrows and a rounded grey thumb that turns green on hover.
    rest, lit = ('#7a7a7a', '#626262'), (SPIRO_GREEN, '#6d9932')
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
