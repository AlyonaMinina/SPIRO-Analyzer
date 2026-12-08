"""The Combined analysis tab: groups from several experiments in one chart."""

import json
import pandas as pd
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from spiro_assays_v2 import ROOT_METRICS, SHOOT_METRICS
from spiro_base import (BAR_CHART_VIEW, BG, CURVE_CHART_VIEW, PANEL, RoundedButton, UI_FONT, UI_FONT_BOLD,
                        UI_FONT_SM, ask_label)
from spiro_combine import (ASSAYS, NORMALIZATIONS, RECIPE_FORMAT, SINCE_GERMINATION, Selection, _save_assay,
                           combined_rows, default_colors, duration_message, duration_spans, durations_differ,
                           endpoint_chart, experiment_folder, find_saves, germination_chart,
                           germination_group_chart, germination_statistics, germination_time_chart,
                           growth_chart, growth_endpoints, growth_group_chart, growth_metrics, growth_tracks,
                           limit_to, load_source, saved_at, summary_text, unique_names,
                           warnings as combine_warnings, write_combined)
from spiro_style import HINT, WARNING
from spiro_widgets import SaveIndicator, StepSidebar
from tkinter import colorchooser, filedialog, messagebox, ttk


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
            views = (CURVE_CHART_VIEW, 'Each group by experiment', 'Germination time')
            built['metrics'] = {}
        else:
            built['metrics'] = growth_metrics(rows, ROOT_METRICS if assay == 'root' else SHOOT_METRICS)
            built['experiment_of'] = dict(zip(rows['plate_id'], rows['experiment']))
            views = (CURVE_CHART_VIEW, 'Each group by experiment', BAR_CHART_VIEW)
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
        if view == BAR_CHART_VIEW:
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
