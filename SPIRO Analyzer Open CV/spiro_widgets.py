"""Controls shared by the assay tabs: the step sidebar, the group table, the save indicator,
segmentation settings and chart hover labels."""

import numpy as np
import tkinter as tk
import tkinter.font as tkfont
from spiro_base import (BG, BUTTON_GREEN, FG, GREEN, GradientBar, PANEL, ROI_OUTLINE, RoundedButton, UI_FONT_BOLD,
                        UI_FONT_SM, YELLOW, respell, tidy_label)
from spiro_growth import LOCAL_MEDIAN, ROLLING_BALL, THIN_LINES_AUTOMATIC, THIN_LINES_OFF, THIN_LINES_ON
from spiro_style import HINT
from tkinter import messagebox, ttk

ROI_SELECTED = BUTTON_GREEN   # the selected group's frame and name box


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


# Settings chosen from a list: title, choices, and a hint below the list.
CHOICE_SETTINGS = {'thin_lines': ('Ignore thin slanted background lines',
                                  (THIN_LINES_AUTOMATIC, THIN_LINES_ON, THIN_LINES_OFF),
                                  'Lid ridges or scratches seen through the plate. Automatic ignores them on '
                                  'plates where they are common. On also removes lateral roots thinner than '
                                  'the lines.')}


GROUP_ROWS = 8      # the group list grows to this many rows before it scrolls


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
        """Mark the group selected in the list, or being dragged, on the plate preview: its frame in green
        and its name, so it is clear which group a resize or rename changes. Pointing at any group shows its
        name too (see _hover)."""
        canvas = self.canvas()
        if not getattr(canvas, '_group_hover_bound', False):
            canvas.bind('<Motion>', self._hover, add='+')
            canvas.bind('<Leave>', lambda _event: canvas.delete('group_hover'), add='+')
            canvas._group_hover_bound = True
        bounds = (pad[0], pad[1], min(pad[0] + size[0], canvas.winfo_width()),
                  min(pad[1] + size[1], canvas.winfo_height()))
        canvas._group_bounds = bounds
        chosen = self.list.selection() if self.active() else ()
        dragged = self.drag[0] if self.drag is not None else None
        target = str(dragged['id']) if dragged else (chosen[0] if chosen else None)
        for roi in self.get_rois():
            x, y, w, h = roi['rect']
            (x0, y0), (x1, y1) = to_canvas(x, y), to_canvas(x + w, y + h)
            x0, y0, x1, y1 = max(bounds[0], x0), max(bounds[1], y0), min(bounds[2], x1), min(bounds[3], y1)
            if x1 <= x0 or y1 <= y0:
                continue
            # An invisible copy of the outline that the pointer is checked against; it goes with the preview.
            canvas.create_rectangle(x0, y0, x1, y1, outline='', fill='', state='disabled',
                                    tags=('group_highlight', 'group_area', f'group_area:{roi["id"]}'))
            if str(roi['id']) == target:
                # The thin white outline turns the green of the buttons.
                canvas.create_rectangle(x0, y0, x1, y1, outline=ROI_SELECTED, width=2, tags='group_highlight')
                self._name_label(canvas, roi, (x0, y0, x1, y1), bounds, 'group_highlight', ROI_SELECTED)

    def _name_label(self, canvas, roi, box, bounds, tags, edge=ROI_OUTLINE):
        """The group's name just above its top-left corner, outside the group and clear of its seeds; below
        the group where the preview has no room above, and inside its bottom edge where neither fits."""
        name = roi['name'] + (f' · {roi["condition"]}' if self.app.separate_conditions.get()
                              and roi.get('condition') else '')
        x0, y0, x1, y1 = box
        left, top, right, bottom = bounds
        label = canvas.create_text(0, 0, anchor='nw', text=name, fill='#ffffff', font=UI_FONT_SM, tags=tags)
        lx0, ly0, lx1, ly1 = canvas.bbox(label)
        width, height = lx1 - lx0 + 8, ly1 - ly0 + 4
        if y0 - height - 3 >= top:
            ty = y0 - height - 3
        elif y1 + height + 3 <= bottom:
            ty = y1 + 3
        else:
            ty = y1 - height - 4
        tx = max(left + 2, min(x0, right - width - 2))
        canvas.coords(label, tx + 4, ty + 2)
        backing = canvas.create_rectangle(tx, ty, tx + width, ty + height, fill='#1b1b1b', outline=edge,
                                          tags=tags)
        canvas.tag_lower(backing, label)

    def _hover(self, event):
        """Name the group under the pointer; the selected group is named already."""
        canvas = event.widget
        canvas.delete('group_hover')
        if self.drag is not None:
            return
        best = None
        for item in canvas.find_withtag('group_area'):
            x0, y0, x1, y1 = canvas.coords(item)
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                # Where groups overlap, the one the pointer is deepest inside, as for seedlings.
                depth = min(event.x - x0, x1 - event.x, event.y - y0, y1 - event.y)
                if best is None or depth > best[0]:
                    best = depth, item, (x0, y0, x1, y1)
        if best is None:
            return
        roi_id = next(tag.split(':', 1)[1] for tag in canvas.gettags(best[1]) if tag.startswith('group_area:'))
        chosen = self.list.selection() if self.active() else ()
        roi = next((r for r in self.get_rois() if str(r['id']) == roi_id), None)
        if roi is None or (chosen and chosen[0] == roi_id):
            return
        self._name_label(canvas, roi, best[2], getattr(canvas, '_group_bounds', best[2]),
                         ('group_hover', 'group_highlight'))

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
        # A name taken twice on one plate is usually a slip, and its seedlings would be pooled silently.
        for same in self.app._same_name_groups(rois):
            if roi in same:
                messagebox.showwarning(
                    'Same name twice', f'Another group on this plate is also called “{roi["name"]}”'
                    + (f' with condition “{roi["condition"]}”' if self.app.separate_conditions.get()
                       and roi.get('condition') else '')
                    + '. Their seedlings are pooled into one group in every chart and saved file.\n\n'
                    'If they are different groups, double-click one of the names to rename it.',
                    parent=self.app)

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
    """Saving status and progress, centred in the room the tab footer's other texts leave, so it never covers
    them. Made after the footer's left-hand texts. A text too long for that room loses its beginning, so the
    end of a folder path, which tells saves apart, stays readable."""

    def __init__(self, footer):
        self.box = ttk.Frame(footer)
        self.box.pack(side='left', expand=True, fill='x')
        inner = ttk.Frame(self.box)
        inner.pack(anchor='center')
        self.text = tk.StringVar()
        self.label = ttk.Label(inner, font=UI_FONT_SM, foreground=GREEN)
        self.label.pack(side='left')
        self.bar = GradientBar(inner, mode='indeterminate', length=140)
        self.text.trace_add('write', lambda *_: self._fit())
        self.box.bind('<Configure>', lambda _e: self._fit())

    def _fit(self):
        text = self.text.get()
        room = self.box.winfo_width() - (self.bar.winfo_reqwidth() + 8 if self.bar.winfo_manager() else 0) - 8
        if room > 1:
            font = tkfont.Font(font=self.label.cget('font'))
            if font.measure(text) > room:
                start = 0
                while start < len(text) and font.measure('…' + text[start:]) > room:
                    start += 1
                text = '…' + text[start:]
        self.label.configure(text=text)

    def start(self, text):
        self.text.set(text)
        self.bar.stop()
        self.bar.configure(mode='indeterminate', value=0)
        self.bar.pack(side='left', padx=(8, 0))
        self.bar.start(15)
        self._fit()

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
        self.choices, self.choice_pickers = {}, {}
        for key, (title, options, hint) in CHOICE_SETTINGS.items():
            if key not in defaults:
                continue
            box = holder(key)
            ttk.Label(box, text=title, style='Sidebar.TLabel').pack(anchor='w', pady=(6, 0))
            self.choices[key] = tk.StringVar(value=self.current[key])
            picker = ttk.Combobox(box, textvariable=self.choices[key], values=options, state='readonly')
            picker.pack(fill='x')
            picker.bind('<<ComboboxSelected>>', lambda _event, key=key: self._chosen(key))
            self.choice_pickers[key] = picker
            ttk.Label(box, text=hint, style='Small.Sidebar.TLabel', foreground=HINT,
                      wraplength=265).pack(anchor='w', pady=(0, 4))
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

    def _chosen(self, key):
        value = self.choices[key].get()
        if value != self.current[key]:
            self.current[key] = value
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
        for key, variable in self.choices.items():
            value = values[key]
            self.current[key] = value if value in CHOICE_SETTINGS[key][1] else self.defaults[key]
            variable.set(self.current[key])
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
        for picker in self.choice_pickers.values():
            picker.configure(state='readonly' if enabled else 'disabled')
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
