"""The Seed germination tab: seed detection, germination tracking, its sample list and charts,
and its saved results.

GerminationBase holds the original tools; GerminationTab is the current tab built on them
(its methods win where both define one)."""

import cv2
import numpy as np
import threading
import tkinter as tk
from PIL import Image, ImageDraw
from datetime import datetime
from spiro_base import (BG, CURVE_CHART_VIEW, FG, GREEN, PANEL, PLATE_VIEW, ROI_OUTLINE, RoundedButton,
                        SAMPLE_LIST_VIEW, SPIRO_G, UI_FONT, UI_FONT_SM, _preview_geometry, _preview_zoom,
                        playback_delay, rounded_piltk)
from spiro_charts import (condition_panels, file_name, germination_events, germination_figure,
                          germination_t50_table, group_colors, seeds_in_condition, white_chart_exports)
from spiro_combine import ASSAYS, GERMINATION_PER_SEED, PARAMETERS
from spiro_drift import night_grayscale_bgr
from spiro_growth import GrowthMeasurement, GrowthOverlay
from spiro_growth_debug import growth_debug_steps
from spiro_growth_tab import _write_debug_bundle
from spiro_live import LIVE_CHART_VIEW, LivePanel
from spiro_seeds import (DEFAULT_PERIM_THRESH, DEFAULT_PERSIST_N, SEED_SEGMENTATION_DEFAULTS,
                         SEED_SEGMENTATION_LEGACY, detect_all_germinations, detect_seeds_in_roi,
                         measure_seed_full, number_in_groups, track_seeds_fullres)
from spiro_style import HINT
from spiro_widgets import GroupEditor, SEED_SETTINGS, SaveIndicator, SegmentationSettings, StepSidebar
from tkinter import messagebox, ttk


class GerminationBase:
    """The original germination tools, mixed into SpiroBase."""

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
            'Review them in the Plate view before tracking. '
            'Left-click an incorrectly detected seed to remove it. '
            'Right-click a missed seed to add it.'
        )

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
            base, canvas, self._seed_zoom, self._seed_pan, self._seed_interior.get() and self._view_crop())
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
        if not self._groups_look_right(pid, self.plate_rois.get(pid, []), seeds):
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
        # The footer keeps to frame and save information: the charts show how many seeds germinated. Only
        # what was skipped, which no chart shows, is noted here.
        series = tuple(self.plate_meas[pid].values())
        skipped = sum(m.measurement_source == 'unregistered' for m in (series[0] if series else []))
        unreliable = sum(m.measurement_source == 'unreliable_seed_mask' for track in series for m in track)
        notes = ([f'{skipped} unregistered frames skipped'] if skipped else []) + (
            [f'{unreliable} unreliable seed masks skipped'] if unreliable else [])
        self._seed_action_status.set(f'{pid}: {" · ".join(notes)}' if notes else '')
        self._clear_germ_charts()

    def _clear_germ_charts(self):
        self._germ_chart_cache.clear()
        if self._germ_view.get() != PLATE_VIEW:
            self._draw_germ_chart()

    def _show_seed_player(self):
        """The frame player, first in its row (the live chart's options follow it)."""
        if not self._seed_image_controls.winfo_manager():
            beside = self._live_options.winfo_manager()
            self._seed_image_controls.pack(side='left', **({'before': self._live_options} if beside else {}))

    def _germ_view_changed(self):
        preview = self._germ_view.get() == PLATE_VIEW
        if preview:
            self._show_seed_player()
            tk.Misc.tkraise(self._seed_viewer)
            self._seed_preview_hint.set('Click: remove seed · Right-click: add')
        else:
            self._seed_image_controls.pack_forget()
            self._seed_playing = False
            self._seed_play_btn.configure(text='▶')
            if self._germ_view.get() == SAMPLE_LIST_VIEW:
                tk.Misc.tkraise(self._germ_table)
                self._seed_preview_hint.set('Double-click a seed: open its germination frame')
                self._refresh_germ_table()
            else:
                tk.Misc.tkraise(self._germ_chart)
                self._seed_preview_hint.set('Click the chart: open that frame')
                self._draw_germ_chart()
        self._seed_render()

    def _draw_germ_chart(self):
        if self._germ_view.get() in (PLATE_VIEW, SAMPLE_LIST_VIEW):
            return
        if 'chart' not in self._germ_chart_cache:
            figure = self._germination_chart(self.plate_seeds, self.plate_rois, self.plate_germ, self.plate_meas,
                                             self.separate_conditions.get())
            self._germ_chart_cache['chart'] = self._raster_chart(figure) if figure is not None else None
        self._draw_chart_canvas(self._germ_chart, self._germ_chart_cache['chart'],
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
                           group=None):
        """The germination chart; with conditions, one panel per condition and the group colours alike in each."""
        if not conditions:
            return germination_figure(seeds_by_plate, germination, measurements, group=group)
        if not germination_events(seeds_by_plate, germination, measurements):
            return None
        seeds_by_plate = cls._with_conditions(seeds_by_plate, rois_by_plate)
        colors = group_colors(seed.get('genotype') or 'Unassigned'
                              for seeds in seeds_by_plate.values() for seed in seeds)
        shown = sorted({seed['condition'] for seeds in seeds_by_plate.values()
                        for seed in seeds if group in (None, seed.get('genotype') or 'Unassigned')})
        return condition_panels(shown, lambda condition: germination_figure(
            seeds_in_condition(seeds_by_plate, condition), germination, measurements, group=group, colors=colors))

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
                figure.savefig(out / f'{CURVE_CHART_VIEW} for {name}.png')
            tick()

        # 5. Session JSON, beside the settings and debug files
        session['exported_at'] = datetime.now().isoformat()
        (out / PARAMETERS).mkdir(exist_ok=True)
        self._write_session(out / PARAMETERS / 'session.json', session)
        tick()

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


class GerminationTab:
    """The Seed germination tab of SpiroApp."""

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
        ttk.Label(detection, text='Review the detected seeds in the Plate view.',
                  style='Sidebar.TLabel', wraplength=265).pack(anchor='w', pady=(8, 0))

        step =sidebar.step('Germination tracking')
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
        # Last: the defaults suit most plates, so these are for when a result looks wrong.
        self._germ_segmentation = SegmentationSettings(
            sidebar.step('Segmentation settings (optional)'), SEED_SETTINGS, SEED_SEGMENTATION_DEFAULTS,
            self._germ_segmentation_changed, self._preview_germ_segmentation,
            on_load=self._load_germ_settings)
        self._build_germination_preview(pane)

    def _build_germination_preview(self, pane):
        viewer = ttk.Frame(pane, padding=(8, 4))
        pane.add(viewer, weight=1)
        self._seed_preview_hint = tk.StringVar()
        # Below the image, so the controls above it stay uncluttered.
        ttk.Label(viewer, textvariable=self._seed_preview_hint, foreground=HINT,
                  font=UI_FONT_SM, anchor='center').pack(side='bottom', fill='x', pady=(4, 0))
        # Two centred rows: what is shown (and the live chart's choices), then the frame player.
        bar = ttk.Frame(viewer)
        bar.pack(anchor='center', pady=(0, 4))
        top = ttk.Frame(bar)
        top.pack(anchor='center')
        self._seed_player_row = player = ttk.Frame(bar)
        player.pack(anchor='center', pady=(4, 0))
        self._seed_image_controls = controls = ttk.Frame(player)
        controls.pack(side='left')
        self._seed_frame_number = tk.StringVar(value='—')
        self._seed_play_btn, self._seed_slider, self._seed_speed = self._build_playback(
            controls, self._seed_toggle_play, self._on_seed_slide, frame_number=self._seed_frame_number)
        self._seed_show_label = ttk.Label(top, text='Show')
        self._seed_show_label.pack(side='left', padx=(0, 4))
        self._germ_view = tk.StringVar(value=PLATE_VIEW)
        ttk.Combobox(top, values=(PLATE_VIEW, SAMPLE_LIST_VIEW, CURVE_CHART_VIEW, LIVE_CHART_VIEW),
                     textvariable=self._germ_view, state='readonly', width=14, font=UI_FONT).pack(side='left')
        # Filled by the live chart; shown with it.
        self._live_top, self._live_options = ttk.Frame(top), ttk.Frame(player)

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
        self._seed_interior = tk.BooleanVar(value=False)
        self._seed_interior_btn = ttk.Checkbutton(self._germ_mask_bar, text='Cropped view',
                                                variable=self._seed_interior, command=self._seed_toggle_interior)
        self._seed_interior_btn.pack(side='left', padx=4)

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
        self._live = LivePanel(body, self, top=self._live_top, options=self._live_options)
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
        return (not self.inputs_locked() and self._germ_view.get() == PLATE_VIEW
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
        if self._germ_view.get() != PLATE_VIEW:
            return
        if self._germ_preview_editable():
            _, pad, _, size = self._seed_zoom_geometry
            self.germ_groups.highlight(self._germ_to_canvas, pad, size)
            self.germ_groups.handles(self._germ_to_canvas, pad, size)
            self._seed_preview_hint.set('Drag: draw or resize a group · Click: remove seed · Right-click: add · '
                                        'Scroll: zoom')
        elif self.inputs_locked():
            self._seed_preview_hint.set('Editing paused while processing')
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

    def _germ_view_changed(self):
        if self._germ_view.get() == PLATE_VIEW:
            self._germ_mask_bar.pack(before=self._germ_preview_body, anchor='center', pady=(0, 4))
        else:
            self._germ_mask_bar.pack_forget()
        if self._germ_view.get() == LIVE_CHART_VIEW:
            # The frame player drives the live chart, so its controls stay; the live chart has its own framing.
            self._show_seed_player()
            self._live_top.pack(side='left')
            self._live_options.pack(side='left')
            tk.Misc.tkraise(self._live)
            self._seed_preview_hint.set('')
            # Seeds, groups or germination may have changed in another view.
            self._live.invalidate()
            self._seed_render()
            return
        self._live.leave()
        self._live_top.pack_forget()
        self._live_options.pack_forget()
        super()._germ_view_changed()
        if self._germ_view.get() not in (PLATE_VIEW, SAMPLE_LIST_VIEW):
            self._seed_preview_hint.set('Point at a step: which seeds germinated')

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
        if self._germ_view.get() != PLATE_VIEW:
            self._germ_view.set(PLATE_VIEW)
        self._seed_switch_plate()
        pid = self._seed_plate_var.get()
        if (not pid or self.plate_rois.get(pid) or self.plate_seeds.get(pid) or self.inputs_locked()
                or self._carry_groups_to_germination()):
            return
        source = next((other for other, rois in self.plate_rois.items() if rois and other != pid), None)
        rois = source and self._ask_copied_groups(pid, source, self.plate_rois[source])
        if rois and self._seed_plate_var.get() == pid:
            self._save_germ_groups(rois)
            self.germ_groups.refresh()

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
        if self._germ_view.get() != PLATE_VIEW:
            self._germ_view.set(PLATE_VIEW)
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

    def _on_track_done(self, pid):
        super()._on_track_done(pid)
        self._show_germ_segmentation_note()

    def _detect_all_seeds(self):
        if not self.plate_rois.get(self._seed_plate_var.get()):
            messagebox.showinfo('Select groups', 'Draw at least one group on the selected plate first.',
                                parent=self)
            return
        super()._detect_all_seeds()

    def _seed_preview_detail(self, pil, frame, drift, display_shape, interior, scale, crop):
        if not self._germ_full_resolution.get():
            return pil
        greyscale = frame.mode == 'night' and self._germ_night_greyscale.get()
        return self._full_resolution_pic(pil, frame, drift, display_shape, interior, scale, crop, greyscale,
                                         self._seed_render, lambda text: setattr(self, '_germ_full_note', text))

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
