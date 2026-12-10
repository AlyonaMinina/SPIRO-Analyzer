"""SPIRO Analyzer (OpenCV). Start it with `python spiro_analyzer_openCV.py`."""

import re
import sys
import threading
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from spiro_assays_v2 import ROOT_LAYERS, ROOT_METRICS, SHOOT_LAYERS, SHOOT_METRICS
from spiro_combine import ASSAYS, SETTINGS_FORMAT, latest_session, saved_settings
from spiro_data import count_frames, load_full
from spiro_drift import night_grayscale_bgr
from PIL import Image, ImageFilter

from spiro_base import (ACCENT, BG, FG, GREEN, PANEL, PLATE_VIEW, SAMPLE_LIST_VIEW, SELECTED, UI_FONT,
                        UI_FONT_SM, RoundedButton, cv2pil, piltk, respell, unique_labels)
from spiro_info import INFO_TOPICS
import spiro_live
from spiro_seeds import DEFAULT_PERIM_THRESH, DEFAULT_PERSIST_N, SEED_SEGMENTATION_DEFAULTS
import spiro_style
from spiro_style import HEADING, PILL, SleekSlider, apply_sleek_theme, share_fonts, use_sleek_style
import spiro_combined_tab
import spiro_core
import spiro_germination_tab
import spiro_growth_tab
import spiro_preparation_tab
import spiro_storage
import spiro_widgets
from spiro_combined_tab import CombinedTab
from spiro_core import SpiroBase
from spiro_germination_tab import GerminationTab
from spiro_growth_tab import SystemAssay, _full_resolution_view
from spiro_preparation_tab import PreparationTab
from spiro_storage import Storage
from spiro_widgets import _HoverChart, _chart_hover, _show_chart_hover

# Every module that takes fonts or buttons from spiro_base by name, for the sleek style to update.
STYLED_MODULES = (spiro_style, spiro_live, spiro_widgets, spiro_core, spiro_storage, spiro_preparation_tab,
                  spiro_germination_tab, spiro_growth_tab, spiro_combined_tab)


class SpiroApp(PreparationTab, GerminationTab, Storage, SpiroBase):
    """The SPIRO Analyzer window: each tab's code is in its own module, mixed in here."""

    def __init__(self):
        # The base window reads the fonts and button class while it builds, so swap them first.
        use_sleek_style(sys.modules[__name__], *STYLED_MODULES)
        super().__init__()

    def _build_ui(self):
        share_fonts(sys.modules[__name__], *STYLED_MODULES)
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
        # Per plate, the growth tab whose groups were drawn or edited last: tabs without their own groups use them.
        self._groups_last_drawn = {}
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


    def _conditions_changed(self):
        """Conditions only label the groups: charts are drawn again, results stay."""
        self._clear_germ_charts()
        for system in self.systems.values():
            system._data_changed()
            if system.view.get() == SAMPLE_LIST_VIEW:
                system._refresh_measurements()
            elif system.view.get() != PLATE_VIEW:
                system.render()
        if self._germ_view.get() == SAMPLE_LIST_VIEW:
            self._refresh_germ_table()
        self._autosave_session()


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


    def _assay_inputs_locked(self):
        return (self._system_job is not None or self._track_job is not None
                or self._setup_save_job is not None)

    def inputs_locked(self):
        return self._assay_inputs_locked() or self._drift_job is not None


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
                # Centred over the preview, like its controls, not over the whole window with the sidebar.
                try:
                    sidebar = pane.sashpos(0) if len(pane.panes()) > 1 else 0
                except tk.TclError:
                    sidebar = 0
                if banner.winfo_manager():
                    banner.pack_configure(padx=(sidebar, 0))
                else:
                    banner.pack(side='top', fill='x', pady=(4, 0), padx=(sidebar, 0), before=pane)
            else:
                banner.pack_forget()

    def _drawn_growth_groups(self, pid, exclude=None):
        """The groups drawn for a plate in a growth tab (the one edited last first), or None."""
        last = self.systems.get(self._groups_last_drawn.get(pid))
        for system in (last, *self.systems.values()):
            if system is not None and system is not exclude and pid in system.groups:
                return system.groups[pid]
        return None

    def _carry_groups_to_germination(self):
        """A plate without germination groups takes over the groups drawn in a growth tab."""
        pid = self._seed_plate_var.get()
        if not pid or self.plate_rois.get(pid) or self.plate_seeds.get(pid) or self.inputs_locked():
            return False
        drawn = self._drawn_growth_groups(pid)
        if not drawn:
            return False
        self._save_germ_groups(drawn)
        self.germ_groups.refresh()
        return True

    def _invalidate_growth(self, plates=None):
        for system in self.systems.values():
            system.invalidate(plates)
            system.update_state()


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
                      self._assay_save_queue, self._groups_last_drawn):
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
        self._germ_view.set(PLATE_VIEW)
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
            self._carry_groups_to_germination()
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


if __name__ == '__main__':
    if sys.platform == 'win32':
        # Its own app ID makes the taskbar show the SPIRO icon rather than python.exe's.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('SPIRO.Analyzer')
        except (AttributeError, OSError):
            pass
    SpiroApp().mainloop()
