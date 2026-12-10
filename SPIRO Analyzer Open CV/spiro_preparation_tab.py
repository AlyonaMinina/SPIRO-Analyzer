"""The Image preparation tab: scale bar, drift correction, crop, corrected stacks and
experiment start time.

PreparationBase holds the original tools; PreparationTab is the current tab built on them
(its methods win where both define one)."""

import cv2
import json
import numpy as np
import threading
import tkinter as tk
from PIL import Image, ImageDraw
from datetime import datetime
from pathlib import Path
from spiro_base import (ACCENT, BG, BORDER, FG, PANEL, PLATE_INTERIOR, RoundedButton, UI_FONT, UI_FONT_BOLD, UI_FONT_SM,
                        YELLOW, _preview_geometry, _preview_zoom, piltk, playback_delay, rounded_image,
                        rounded_piltk)
from spiro_combine import STACKS_FOLDER, growth_plate_coverage, latest_session
from spiro_data import DISPLAY_SCALE, load_display, load_full
from spiro_drift import (MOVIE_FPS, MOVIE_MAX_SIDE, STACK_FORMATS, apply_warp, compute_drift_async,
                         export_drift_stacks, night_grayscale_bgr, scale_warp)
from spiro_scale import detect_scale_bar, px_per_cm_from_points
from spiro_style import HEADING, HINT
from spiro_timeshift import apply_shift, describe_offset, plan_shift, update_saved_names
from spiro_widgets import SaveIndicator, StepSidebar
from tkinter import messagebox, ttk


class PreparationBase:
    """The original image preparation tools, mixed into SpiroBase."""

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


class PreparationTab:
    """The Image preparation tab of SpiroApp."""

    def _build_setup(self):
        page = ttk.Frame(self.nb)
        self.nb.add(page, text='  Image preparation  ')
        self._load_var = tk.StringVar()
        footer, self._load_prog = self._progress_footer(page, self._load_var)
        self._load_footer = footer
        self._px_var = tk.StringVar(value='—')
        ttk.Label(footer, text='Scale', font=UI_FONT_SM).pack(side='left', padx=(0, 10))
        ttk.Label(footer, textvariable=self._px_var, foreground=HEADING).pack(side='left')
        ttk.Label(footer, text='px/cm', font=UI_FONT_SM).pack(side='left', padx=5)
        self._drift_progress_text = tk.StringVar()
        self._drift_footer, self._drift_progress = self._progress_footer(page, self._drift_progress_text)
        self._drift_info, self._drift_notice = tk.StringVar(), tk.StringVar()
        ttk.Label(self._drift_footer, textvariable=self._drift_info, font=UI_FONT_SM).pack(side='left')
        self._setup_save = SaveIndicator(self._drift_footer)
        self._drift_footer.pack_forget()

        self._setup_split = pane = ttk.PanedWindow(page, orient='horizontal')
        pane.pack(fill='both', expand=True, padx=4, pady=4)
        self._setup_tab = page
        self._busy_banner(page, pane)
        self._setup_sidebar = sidebar = StepSidebar(pane)
        opening = sidebar.step('Open data')
        RoundedButton(opening, text='Open experiment', primary=True, bg=PANEL,
                      command=self._open_folder).pack(fill='x', pady=(0, 7))
        RoundedButton(opening, text='Load session', bg=PANEL, command=self._load_session).pack(fill='x')

        information = sidebar.step('Experiment information')
        self._exp_var = tk.StringVar(value='No experiment loaded')
        ttk.Label(information, textvariable=self._exp_var, style='Sidebar.TLabel',
                  foreground=HEADING, wraplength=265).pack(fill='x', pady=(0, 8))
        columns = ('Plate', 'Total', 'Day', 'Night')
        self._plate_tree = ttk.Treeview(information, columns=columns, show='headings', height=5)
        for column, width in zip(columns, (70, 50, 50, 55)):
            self._plate_tree.heading(column, text=column)
            self._plate_tree.column(column, width=width, anchor='center')
        self._plate_tree.pack(fill='x')
        self._exp_start_var = tk.StringVar()
        ttk.Label(information, textvariable=self._exp_start_var, style='Sidebar.TLabel',
                  foreground=HINT).pack(anchor='w', pady=(8, 6))
        self._exp_start_btn = RoundedButton(information, text='Edit experiment start…', bg=PANEL,
                                            command=self._edit_experiment_start)
        self._exp_start_btn.pack(fill='x')

        scale_card = sidebar.step('Scale calibration', on_open=lambda: self._setup_preview(False))
        RoundedButton(scale_card, text='Autodetect scale bar', bg=PANEL,
                      command=self._auto_scale).pack(fill='x', pady=(0, 10))
        ttk.Label(scale_card, text='Override (px/cm)', style='Sidebar.TLabel').pack(anchor='w')
        manual = ttk.Frame(scale_card, style='Panel.TFrame')
        manual.pack(fill='x')
        self._manual_px = tk.StringVar()
        entry = ttk.Entry(manual, textvariable=self._manual_px, width=12)
        entry.pack(side='left', fill='x', expand=True, padx=(0, 8), ipady=5)
        entry.bind('<Return>', lambda _event: self._apply_manual_px())
        RoundedButton(manual, text='Apply', bg=PANEL, command=self._apply_manual_px).pack(side='left')
        self._scale_status = tk.StringVar()
        ttk.Label(scale_card, textvariable=self._scale_status, wraplength=265,
                  style='Sidebar.TLabel').pack(anchor='w', pady=(8, 0))
        self._build_scale_preview(pane)

        self._drift_step = section = sidebar.step('Drift correction', on_open=lambda: self._setup_preview(True))
        row = ttk.Frame(section, style='Panel.TFrame')
        row.pack(fill='x', pady=4)
        ttk.Label(row, text='Reference', style='Panel.TLabel').pack(side='left')
        self._drift_ref_combo = ttk.Combobox(row, state='readonly', width=16, font=UI_FONT)
        self._drift_ref_combo.pack(side='right')
        self._drift_ref_combo.bind('<<ComboboxSelected>>', self._drift_select_reference)
        self._drift_run_btn = RoundedButton(section, text='Run drift correction', primary=True, bg=PANEL,
                                            command=self._run_drift)
        self._drift_run_btn.pack(fill='x')
        self._use_drift = tk.BooleanVar(value=True)
        self._use_drift_btn = ttk.Checkbutton(section, text='Use corrected data for analysis',
                                               variable=self._use_drift, command=self._change_analysis_source,
                                               style='Panel.TCheckbutton')
        self._use_drift_btn.pack(anchor='w')

        # One crop for the experiment: the assay previews, live charts and saved stacks show only this area.
        self._crop_step = crop = sidebar.step('Crop the image', on_open=lambda: self._setup_preview(True))
        self._crop_enabled = tk.BooleanVar(value=False)
        self._crop_toggle = ttk.Checkbutton(crop, text='Crop the image', variable=self._crop_enabled,
                                            command=self._toggle_crop, style='Panel.TCheckbutton')
        self._crop_toggle.pack(anchor='w')
        ttk.Label(crop, text='Drag the frame on the corrected image.', style='Small.Sidebar.TLabel',
                  wraplength=243).pack(anchor='w', padx=(22, 0), pady=(2, 4))
        # Apply shows the previews cropped; Edit crop shows the whole frame again to change it.
        self._crop_applied = False
        self._crop_apply_btn = RoundedButton(crop, text='Apply', bg=PANEL, command=self._apply_crop)
        self._crop_apply_btn.pack(fill='x')
        self._stack_crop_info = tk.StringVar()
        self._stack_crop_label = ttk.Label(crop, textvariable=self._stack_crop_info, style='Small.Sidebar.TLabel',
                                           wraplength=243)

        self._save_edits_step = save = sidebar.step('Save')
        self._export_corrected_stacks = tk.BooleanVar(value=False)
        self._save_drift_tiff_btn = ttk.Checkbutton(save, text='Save drift-corrected image stacks',
                                                    variable=self._export_corrected_stacks,
                                                    style='Panel.TCheckbutton')
        self._save_drift_tiff_btn.pack(anchor='w')
        row = ttk.Frame(save, style='Panel.TFrame')
        row.pack(fill='x', pady=(2, 0), padx=(22, 0))
        ttk.Label(row, text='Format', style='Panel.TLabel').pack(side='left')
        self._stack_format = tk.StringVar(value='TIFF')
        self._stack_format_combo = ttk.Combobox(row, textvariable=self._stack_format, values=tuple(STACK_FORMATS),
                                                state='readonly', width=7, font=UI_FONT)
        self._stack_format_combo.pack(side='right')
        self._stack_format_hint = tk.StringVar()
        ttk.Label(save, textvariable=self._stack_format_hint, style='Small.Sidebar.TLabel',
                  wraplength=243).pack(anchor='w', padx=(22, 0), pady=(2, 4))

        def describe(*_):
            chosen = self._stack_format.get()
            self._stack_format_hint.set(
                'Full resolution, calibrated in cm: for measuring in ImageJ/Fiji.' if chosen == 'TIFF' else
                f'At most {MOVIE_MAX_SIDE[STACK_FORMATS[chosen]]} px wide or high, {MOVIE_FPS} frames per second: '
                + ('for slides and talks.' if chosen == 'MP4' else
                   'for web pages and e-mail. For slides, MP4 is sharper and several times smaller.'))
        self._stack_format.trace_add('write', describe)
        describe()
        self._night_grayscale = tk.BooleanVar(value=False)
        self._night_grayscale_btn = ttk.Checkbutton(save, text='Convert night images to greyscale',
                                                    variable=self._night_grayscale, style='Panel.TCheckbutton',
                                                    command=lambda: self._setup_preview(True))
        self._night_grayscale_btn.pack(anchor='w')
        self._save_edits_btn = RoundedButton(save, text='Save', primary=True, bg=PANEL, command=self._save_setup_edits)
        self._save_edits_btn.pack(fill='x', pady=(5, 0))

        self._drift_section = preview = ttk.Frame(self._setup_split, padding=(6, 2))
        ttk.Label(preview, textvariable=self._drift_notice, wraplength=670,
                  font=UI_FONT_SM).pack(side='bottom', anchor='w', padx=8)
        ttk.Label(preview, text='Scroll: zoom · Drag: pan both previews',
                  foreground=HINT, font=UI_FONT_SM).pack(side='bottom', pady=(4, 0))
        bar = ttk.Frame(preview)
        bar.pack(pady=5)
        self._drift_frame_number = tk.StringVar(value='—')
        self._drift_play_btn, self._drift_slider, self._drift_speed = self._build_playback(
            bar, self._drift_toggle_play, self._on_drift_slide, frame_number=self._drift_frame_number,
            frame_width=155, speed_width=52)
        self._drift_interior = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text='Plate interior only', variable=self._drift_interior,
                        command=self._drift_reset_zoom).pack(side='left', padx=4)
        self._drift_plate_var = tk.StringVar()
        self._drift_plate_combo = self._plate_picker(bar, self._drift_plate_var, self._drift_load_plate)
        self._drift_plate_combo.master.pack_configure(side='left')
        split = ttk.Frame(preview)
        split.pack(fill='both', expand=True)
        split.rowconfigure(0, weight=1)
        split.columnconfigure((0, 1), weight=1, uniform='drift_comparison')
        self._drift_zoom, self._drift_pan, self._drift_viewports = 1.0, (0.0, 0.0), {}
        self._drift_drag_start = None
        canvases, self._drift_labels = [], {}
        for column, title in enumerate(('Original', 'Drift-corrected')):
            box = ttk.Frame(split)
            box.grid(row=0, column=column, sticky='nsew', padx=3)
            box.columnconfigure(0, weight=1)
            box.rowconfigure(1, weight=1)
            canvas = tk.Canvas(box, bg=BG, highlightthickness=0, width=1, height=1)
            canvas.grid(row=1, column=0, sticky='nsew')
            caption = ttk.Label(box, text=title, foreground=HEADING, font=UI_FONT_BOLD)
            self._drift_labels[canvas] = caption
            box.rowconfigure(0, minsize=caption.winfo_reqheight()+6)
            canvas.bind('<Configure>', lambda _event: self._drift_render())
            for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
                canvas.bind(event, self._drift_scroll)
            canvas.bind('<ButtonPress-1>', self._drift_pan_start)
            canvas.bind('<B1-Motion>', self._drift_pan_drag)
            canvas.bind('<ButtonRelease-1>', lambda _event: setattr(self, '_drift_drag_start', None))
            canvases.append(canvas)
        self._drift_orig_c, self._drift_reg_c = canvases
        self._drift_reg_c.bind('<ButtonPress-1>', self._drift_corrected_press)
        self._drift_reg_c.bind('<B1-Motion>', self._drift_corrected_drag)
        self._drift_reg_c.bind('<ButtonRelease-1>', self._drift_corrected_release)
        self._drift_reg_c.bind('<Motion>', self._drift_corrected_motion)
        self._drift_caption_height = max(caption.winfo_reqheight() for caption in self._drift_labels.values()) + 6
        for canvas in canvases:
            canvas.master.rowconfigure(0, minsize=self._drift_caption_height)

    def _build_scale_preview(self, pane):
        self._scale_section = view = ttk.Frame(pane)
        pane.add(view, weight=1)
        ttk.Label(view, text='Align the line with the 1 cm scale bar · Scroll: zoom · Drag: pan',
                  foreground=HINT, font=UI_FONT_SM, anchor='center').pack(side='bottom', fill='x', pady=(4, 8))
        self._scale_canvas = canvas = tk.Canvas(view, bg=BG, cursor='crosshair', highlightthickness=0)
        canvas.pack(fill='both', expand=True, pady=(12, 0))
        canvas.bind('<Configure>', lambda _event: self._scale_redraw())
        canvas.bind('<ButtonPress-1>', self._scale_press)
        canvas.bind('<B1-Motion>', self._scale_drag)
        for button in (2, 3):
            canvas.bind(f'<ButtonPress-{button}>', self._scale_pan_press)
            canvas.bind(f'<B{button}-Motion>', self._scale_pan_drag)
        for button in (1, 2, 3):
            canvas.bind(f'<ButtonRelease-{button}>', self._scale_release)
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            canvas.bind(event, self._scale_scroll)
        self._scale_img_tk = None
        self._scale_sf = 1.0
        self._drag_handle = None
        self._scale_zoom = 1.0
        self._scale_pan = [0.0, 0.0]
        self._scale_off = (0, 0)

    def _setup_preview(self, drift):
        self._showing_drift = drift
        chosen = self._drift_section if drift else self._scale_section
        other = self._scale_section if drift else self._drift_section
        if str(chosen) not in self._setup_split.panes():
            self._setup_split.forget(other)
            self._setup_split.add(chosen, weight=1)
        if drift:
            self._drift_render()
        else:
            self._end_crop_drag()
            self._drift_playing = False
            self._drift_play_btn.configure(text='▶')
            self._scale_redraw()
        self._show_setup_footer()

    def _show_setup_footer(self):
        loading = self._loading_experiment or self._selecting_experiment
        drift = not loading and (self._showing_drift or self._drift_job is not None
                                 or self._setup_save_job is not None)
        shown, hidden = ((self._drift_footer, self._load_footer) if drift else
                         (self._load_footer, self._drift_footer))
        if not shown.winfo_manager():
            hidden.pack_forget()
            shown.pack(side='bottom', fill='x', before=self._setup_split)

    def _drift_render(self):
        if not self._showing_drift:
            return
        self._drift_viewports.clear()
        self._crop_view = None
        panels = (self._drift_orig_c, self._drift_reg_c)
        viewport = min(panels, key=lambda canvas: canvas.winfo_width())
        caption_y = self._drift_caption_height-3
        index = min(self._drift_idx, len(self._drift_frames)-1)
        frame = self._drift_frames[index] if index >= 0 else None
        self._drift_frame_number.set(str(index+1) if frame else '—')
        original, corrected = None, None
        status = ''
        message = 'Run drift correction to compare frames'
        if frame is not None:
            result = self.drift_results.get(frame.plate_id)
            status = result.frame_status[index] if result else ''
            original = self.display_cache.get(frame.path)
            if original is None:
                try:
                    original = load_display(frame.path)
                except (OSError, cv2.error):
                    status = 'Unreadable image'
            if original is not None and status in ('Reference', 'Registered'):
                corrected = apply_warp(original, scale_warp(result.get_warp(index), DISPLAY_SCALE))
                if status == 'Registered':
                    status = result.frame_model[index] or status
            elif status == 'Unmatched':
                message = 'Drift correction unavailable · low confidence'
            elif status:
                message = status
            if self._night_grayscale.get() and frame.mode == 'night' and original is not None:
                original = night_grayscale_bgr(original)
                if corrected is not None:
                    corrected = night_grayscale_bgr(corrected)

        for canvas, image, empty in zip(panels, (original, corrected), ('Image could not be read', message)):
            canvas.delete('all')
            if image is not None:
                pil, scale, pad, crop, self._drift_pan, (rows, cols) = _preview_geometry(
                    image, viewport, self._drift_zoom, self._drift_pan,
                    self._applied_crop() or self._drift_interior.get())
                self._drift_viewports[canvas] = (scale, pad, crop, pil.size)
                canvas._drift_photo = rounded_piltk(pil, canvas)
                canvas.create_image(*pad, anchor='nw', image=canvas._drift_photo)
                if canvas is self._drift_reg_c:
                    self._crop_view = (image.shape[1], image.shape[0]), (cols.start, rows.start)
                    self._draw_stack_crop()
                caption_y = self._drift_caption_height + pad[1]-3
            elif frame is not None:
                canvas.create_text(canvas.winfo_width()//2, canvas.winfo_height()//2,
                                   text=empty, fill=FG, font=UI_FONT)
            caption = self._drift_labels[canvas]
            caption.place(relx=.5, y=caption_y, anchor='s')
            caption.lift()
        if frame is None:
            self._drift_info.set('No frames for this plate.' if self._drift_plate_var.get() else '')
        else:
            info = (f'Frame {index+1}/{len(self._drift_frames)}  {frame.datetime:%Y-%m-%d %H:%M} '
                    f'[{frame.mode}]  ·  {frame.elapsed_h:.1f} h')
            self._drift_info.set(f'{info}  ·  {status}' if status else info)

    def _drift_load_plate(self):
        self._end_crop_drag()
        super()._drift_load_plate()
        self._update_crop_controls()

    def _crop_reference(self, pid):
        if self.experiment is None:
            return None
        plate = self.experiment.plates.get(pid)
        result = self.drift_results.get(pid)
        if (plate is None or result is None or result.reference_idx is None
                or not 0 <= result.reference_idx < len(plate.frames)):
            return None
        return plate.frames[result.reference_idx]

    # One crop for the whole experiment, in normalized coordinates of each
    # plate's drift-corrected frames: {'roi': (x0, y0, x1, y1), 'enabled': bool}.
    _CROP_MIN = 0.02

    _CROP_HANDLE = 8

    def _crop_roi(self):
        """The experiment crop when cropping is on, otherwise None (save full images)."""
        crop = self._stack_crop_state
        return crop['roi'] if crop and crop['enabled'] else None

    def _view_crop(self):
        """What Cropped view shows in the assay tabs: the experiment crop, or the fixed plate interior."""
        roi = self._crop_roi()
        return tuple(float(v) for v in roi) if roi is not None else True

    def _crop_changed(self):
        """A crop just set turns on Cropped view in every assay tab; turning cropping off turns it off."""
        on = self._crop_roi() is not None
        views = [getattr(self, '_seed_interior', None)]
        views += [getattr(system, 'interior', None) for system in getattr(self, 'systems', {}).values()]
        for view in views:
            if view is not None:
                view.set(on)
        for system in getattr(self, 'systems', {}).values():
            system.zoom, system.pan = 1.0, (0.0, 0.0)
        if hasattr(self, '_seed_zoom'):
            self._seed_zoom, self._seed_pan = 1.0, (0.0, 0.0)

    def _applied_crop(self):
        """The crop the previews are cut to after Apply, else None."""
        roi = self._crop_roi()
        return tuple(float(v) for v in roi) if self._crop_applied and roi is not None else None

    def _apply_crop(self):
        if self._crop_roi() is None:
            return
        self._end_crop_drag()
        self._crop_applied = not self._crop_applied
        self._drift_zoom, self._drift_pan = 1.0, (0.0, 0.0)
        self._update_crop_controls()
        self._setup_preview(True)

    def _update_crop_controls(self):
        pid = self._drift_plate_var.get()
        has_reference = self._crop_reference(pid) is not None
        ready = self._setup_ready() and not self.inputs_locked() and has_reference
        self._crop_enabled.set(self._crop_roi() is not None)
        if self._crop_roi() is None:
            self._crop_applied = False
        self._crop_toggle.configure(state='normal' if ready else 'disabled')
        usable = ready and self._crop_roi() is not None
        self._crop_apply_btn.configure(text='Edit crop' if self._crop_applied else 'Apply',
                                       command=self._apply_crop if usable else None)
        text = 'Available after drift correction.' if not has_reference and self._setup_ready() else ''
        self._stack_crop_info.set(text)
        # Shown only when there is something to say.
        if text and not self._stack_crop_label.winfo_manager():
            self._stack_crop_label.pack(anchor='w', padx=(22, 0), pady=(2, 0))
        elif not text:
            self._stack_crop_label.pack_forget()

    def _toggle_crop(self):
        if self._crop_reference(self._drift_plate_var.get()) is None or self.inputs_locked():
            self._update_crop_controls()
            return
        if self._crop_enabled.get():
            if self._stack_crop_state is None:
                # Start from the fixed plate interior.
                self._stack_crop_state = {'roi': PLATE_INTERIOR, 'enabled': True}
            self._stack_crop_state['enabled'] = True
            self._setup_preview(True)
        elif self._stack_crop_state is not None:
            self._stack_crop_state['enabled'] = False
            if self._crop_applied:
                self._crop_applied = False
                self._drift_zoom, self._drift_pan = 1.0, (0.0, 0.0)
                self._setup_preview(True)
        self._crop_changed()
        self._end_crop_drag()
        self._autosave_session()

    def _end_crop_drag(self):
        self._crop_drag = None
        self._crop_live = None
        self._drift_reg_c.configure(cursor='')
        self._draw_stack_crop()
        self._update_crop_controls()

    def _crop_editable(self):
        return (not self.inputs_locked() and self._crop_roi() is not None and not self._crop_applied
                and self._crop_reference(self._drift_plate_var.get()) is not None)

    def _crop_image_point(self, event, *, clamp=False):
        canvas = self._drift_reg_c
        if self._crop_view is None or canvas not in self._drift_viewports:
            return None
        (width, height), origin = self._crop_view
        scale, pad, offset, size = self._drift_viewports[canvas]
        if not clamp and not (pad[0] <= event.x < pad[0]+size[0] and pad[1] <= event.y < pad[1]+size[1]):
            return None
        coords = np.clip((event.x, event.y), pad, np.add(pad, size))
        point = (coords - pad + offset) / scale + origin
        return tuple(float(value) for value in np.clip(point / (width, height), 0, 1))

    def _crop_canvas_bounds(self, bounds):
        """Canvas coordinates (left, top, right, bottom) of normalized crop bounds."""
        dimensions, origin = self._crop_view
        scale, pad, offset, _ = self._drift_viewports[self._drift_reg_c]
        (left, top), (right, bottom) = ((np.array(bounds).reshape(2, 2) * dimensions - origin) * scale
                                        + np.subtract(pad, offset))
        return left, top, right, bottom

    def _shown_crop(self):
        if self._crop_live is not None:
            return self._crop_live
        return self._crop_roi() if self._crop_reference(self._drift_plate_var.get()) else None

    def _draw_stack_crop(self):
        canvas = self._drift_reg_c
        canvas.delete('stack_crop_roi')
        bounds = self._shown_crop()
        # After Apply the preview is the crop itself, so no frame is drawn.
        if bounds is None or self._crop_applied or self._crop_view is None or canvas not in self._drift_viewports:
            return
        _, pad, _, size = self._drift_viewports[canvas]
        left, top, right, bottom = self._crop_canvas_bounds(bounds)
        (cl, ct), (cr, cb) = np.clip(((left, top), (right, bottom)), pad, np.add(pad, size))
        if cr <= cl or cb <= ct:
            return
        canvas.create_rectangle(cl, ct, cr, cb, outline=ACCENT, width=2, tags='stack_crop_roi')
        if not self._crop_editable():
            return
        r = 4
        for x in (left, (left + right) / 2, right):
            for y in (top, (top + bottom) / 2, bottom):
                if (x, y) != ((left + right) / 2, (top + bottom) / 2) and cl <= x <= cr and ct <= y <= cb:
                    canvas.create_rectangle(x - r, y - r, x + r, y + r, fill=ACCENT, outline='',
                                            tags='stack_crop_roi')

    def _crop_hit(self, event):
        """Which part of the crop frame is under the pointer: edge letters (n, s, w, e), 'move', or None."""
        bounds = self._shown_crop()
        if bounds is None or not self._crop_editable() or self._crop_view is None \
                or self._drift_reg_c not in self._drift_viewports:
            return None
        left, top, right, bottom = self._crop_canvas_bounds(bounds)
        near = self._CROP_HANDLE
        inside_x, inside_y = left - near <= event.x <= right + near, top - near <= event.y <= bottom + near
        if not (inside_x and inside_y):
            return None
        part = ('n' if abs(event.y - top) <= near else 's' if abs(event.y - bottom) <= near else '')
        part += ('w' if abs(event.x - left) <= near else 'e' if abs(event.x - right) <= near else '')
        if part:
            return part
        return 'move' if left < event.x < right and top < event.y < bottom else None

    _CROP_CURSORS = {'move': 'fleur', 'n': 'sb_v_double_arrow', 's': 'sb_v_double_arrow',
                     'w': 'sb_h_double_arrow', 'e': 'sb_h_double_arrow'}

    def _drift_corrected_motion(self, event):
        if self._crop_drag is None:
            part = self._crop_hit(event)
            self._drift_reg_c.configure(cursor=self._CROP_CURSORS.get(part, 'sizing' if part else ''))

    def _drift_corrected_press(self, event):
        part = self._crop_hit(event)
        point = self._crop_image_point(event, clamp=True)
        if part is None or point is None:
            self._drift_pan_start(event)
            return
        self._crop_drag = part, point, self._shown_crop()

    def _drift_corrected_drag(self, event):
        if self._crop_drag is None:
            self._drift_pan_drag(event)
            return
        point = self._crop_image_point(event, clamp=True)
        if point is None or self.inputs_locked():
            return
        part, start, (x0, y0, x1, y1) = self._crop_drag
        dx, dy = point[0] - start[0], point[1] - start[1]
        low = self._CROP_MIN
        if part == 'move':
            dx, dy = np.clip(dx, -x0, 1 - x1), np.clip(dy, -y0, 1 - y1)
            x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
        else:
            if 'w' in part:
                x0 = float(np.clip(x0 + dx, 0, x1 - low))
            if 'e' in part:
                x1 = float(np.clip(x1 + dx, x0 + low, 1))
            if 'n' in part:
                y0 = float(np.clip(y0 + dy, 0, y1 - low))
            if 's' in part:
                y1 = float(np.clip(y1 + dy, y0 + low, 1))
        self._crop_live = tuple(float(value) for value in (x0, y0, x1, y1))
        self._draw_stack_crop()

    def _drift_corrected_release(self, _event):
        self._drift_drag_start = None
        if self._crop_drag is None:
            return
        if self._crop_live is not None and not self.inputs_locked():
            self._stack_crop_state = {'roi': self._crop_live, 'enabled': True}
            self._crop_changed()
            self._autosave_session()
        self._end_crop_drag()

    def _run_drift(self):
        if self._setup_ready() and not self.inputs_locked():
            self._end_crop_drag()
            self._setup_preview(True)
            super()._run_drift()

    def _save_setup_edits(self):
        if not self._setup_ready() or self.inputs_locked():
            return
        exp = self.experiment
        save_stacks = self._export_corrected_stacks.get()
        stack_format = self._stack_format.get()
        tiff = stack_format == 'TIFF'
        grayscale = self._night_grayscale.get()
        scale = self.px_per_cm
        plates = []
        crop_rois = {}
        if save_stacks:
            if tiff and (not np.isfinite(scale) or scale <= 0):
                messagebox.showwarning('Calibration required', 'Set the scale before saving calibrated TIFFs.',
                                       parent=self)
                return
            for pid, plate in sorted(exp.plates.items()):
                result = self.drift_results.get(pid)
                if result is not None and result.reference_idx is not None:
                    plates.append((pid, plate.frames, result))
            if not plates:
                messagebox.showwarning('Drift correction required', 'Run drift correction before saving image stacks.',
                                       parent=self)
                return
            if self._crop_roi() is not None:
                crop_rois = {pid: self._crop_roi() for pid, _, _ in plates}
        snapshot = self._collect_session_data()
        folder = self._analysis_dir() / STACKS_FOLDER
        saved = [pid for pid, _, _ in plates] if save_stacks else sorted(snapshot.get('drift_results', {}))
        fingerprints = {pid: self._fingerprint(snapshot.get('drift_results', {}).get(pid),
                                               snapshot.get('drift_references', {}).get(pid)) for pid in saved}
        settings = {'stacks_saved': save_stacks, 'stack_format': stack_format if save_stacks else None,
                    'night_greyscale': grayscale, 'crop': crop_rois,
                    'px_per_cm': scale if save_stacks and tiff else None,
                    'processed_plates': sorted(fingerprints), 'plate_fingerprints': fingerprints}
        replacement = self._superseded_save(folder, settings)
        try:
            coverage = growth_plate_coverage(fingerprints, len(exp.plates)) if fingerprints else ''
        except ValueError:      # plate folders not named plate1, plate2, …
            coverage = ''
        missing = {pid for pid, plate in exp.plates.items() if plate.frames} - {pid for pid, _, _ in plates}
        job = self._setup_save_job = object()
        self._end_crop_drag()
        self._setup_preview(True)
        self._drift_set_running(False)
        self._drift_notice.set('')
        self._setup_save.start('Saving results…')

        def update(_pid, completed, total):
            if self._setup_save_job is job:
                self._setup_save.update(completed, total)

        def finish(session_saved, errors, name=''):
            if self._setup_save_job is not job:
                return
            self._setup_save_job = None
            self._drift_set_running(False)
            if errors:
                self._setup_save.finish(f'Saving incomplete · {stack_format} export failed' if session_saved else
                                        'Saving failed')
                messagebox.showwarning('Save', '\n'.join(errors), parent=self)
            else:
                self._setup_save.finish(f'Results saved in {folder.name}/{name}')
            if save_stacks and missing:
                self._drift_notice.set(f'No registered stack for {", ".join(sorted(missing))}.')
            if session_saved:
                self._autosave_session()

        def worker():
            errors = []
            try:
                with self._assay_output(folder, replacement, coverage) as (stage, out):
                    (stage / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
                    self._write_session(stage / 'drift-correction-session.json', snapshot)
                    if plates:
                        try:
                            _, errors = export_drift_stacks(
                                stage, plates, lambda *args: self.after(0, update, *args),
                                px_per_cm=scale if tiff else None, grayscale_night=grayscale,
                                crop_rois=crop_rois, stack_format=stack_format)
                        except Exception as error:
                            errors = [str(error)]
            except Exception as error:
                self.after(0, finish, False, [str(error)])
                return
            self.after(0, finish, True, errors, out.name)

        threading.Thread(target=worker, daemon=True).start()

    def _drift_set_running(self, running):
        self._update_setup_controls(running)
        self._show_setup_footer()
        self._assay_controls_changed()

    def _setup_ready(self):
        return (self.experiment is not None and not self._loading_experiment
                and any(plate.frames for plate in self.experiment.plates.values()))

    def _update_setup_controls(self, running=False):
        ready = self._setup_ready()
        locked = running or self.inputs_locked()
        self._setup_sidebar.set_enabled(self._drift_step, ready)
        self._setup_sidebar.set_enabled(self._crop_step, ready)
        self._setup_sidebar.set_enabled(self._save_edits_step, ready)
        self._drift_run_btn.configure(text='Correcting drift…' if running else 'Run drift correction',
                                      command=self._run_drift if ready and not locked else None)
        self._drift_ref_combo.configure(state='readonly' if ready and not locked else 'disabled')
        self._use_drift_btn.configure(state='normal' if ready and not locked else 'disabled')
        self._save_drift_tiff_btn.configure(state='normal' if ready and self._setup_save_job is None else 'disabled')
        self._stack_format_combo.configure(state='readonly' if ready and self._setup_save_job is None else 'disabled')
        self._night_grayscale_btn.configure(state='normal' if ready and self._setup_save_job is None else 'disabled')
        self._save_edits_btn.configure(command=self._save_setup_edits if ready and not locked else None)
        self._update_crop_controls()

    def _analysis_extras(self, pid):
        # The root and shoot groups and their own seedling anchors share the germination coordinates.
        return ([roi for system in self.systems.values() for roi in system.groups.get(pid, [])],
                [seed for system in self.systems.values() for seed in system.anchors.get(pid, [])])

    def _edit_experiment_start(self):
        """Ask for the true start of the experiment and move every image name and file time to match."""
        title = 'Edit experiment start'
        exp = self.experiment
        if exp is None:
            messagebox.showinfo(title, 'Open an experiment first.', parent=self)
            return
        if self._loading_experiment or self.inputs_locked():
            messagebox.showinfo(title, 'Wait until the experiment has loaded and running analyses have finished.',
                                parent=self)
            return
        frames = [frame for plate in exp.plates.values() for frame in plate.frames]
        if not frames:
            return
        first = min(frames, key=lambda frame: frame.datetime)

        dialog = tk.Toplevel(self)
        dialog.withdraw()
        dialog.title(title)
        dialog.configure(bg=PANEL)
        dialog.transient(self)
        dialog.resizable(False, False)
        body = ttk.Frame(dialog, style='Panel.TFrame', padding=(22, 18))
        body.pack(fill='both', expand=True)
        ttk.Label(body, text='Set the true date and time of the first image. Every image is renamed and its file '
                             'time moved by the same amount, so the time between images stays as recorded.',
                  style='Panel.TLabel', wraplength=430, justify='left').pack(anchor='w')
        ttk.Label(body, text=f'First image   {Path(first.path).name}', style='Panel.TLabel',
                  foreground=HINT).pack(anchor='w', pady=(12, 0))

        grid = ttk.Frame(body, style='Panel.TFrame')
        grid.pack(anchor='w', pady=(14, 4))
        when = first.datetime
        parts = (('Year', when.year, 1990, 2100, '%4.0f', 5), ('Month', when.month, 1, 12, '%02.0f', 3),
                 ('Day', when.day, 1, 31, '%02.0f', 3), ('Hour', when.hour, 0, 23, '%02.0f', 3),
                 ('Min', when.minute, 0, 59, '%02.0f', 3), ('Sec', when.second, 0, 59, '%02.0f', 3))
        values = []
        column = 0
        for i, (name, value, low, high, fmt, width) in enumerate(parts):
            if i:
                ttk.Label(grid, text=' ' if i == 3 else ('–' if i < 3 else ':'), style='Panel.TLabel',
                          foreground=HINT).grid(row=1, column=column, padx=(2 if i != 3 else 10, 2))
                column += 1
            var = tk.StringVar(value=fmt % value)
            ttk.Label(grid, text=name, style='Panel.TLabel', foreground=HINT, font=UI_FONT_SM).grid(
                row=0, column=column, sticky='w')
            ttk.Spinbox(grid, from_=low, to=high, increment=1, wrap=True, format=fmt, width=width,
                        textvariable=var, font=UI_FONT).grid(row=1, column=column)
            values.append(var)
            column += 1

        shift_var, example_var = tk.StringVar(), tk.StringVar()
        ttk.Label(body, textvariable=shift_var, style='Panel.TLabel', foreground=HEADING).pack(anchor='w', pady=(12, 0))
        ttk.Label(body, textvariable=example_var, style='Panel.TLabel', foreground=HINT,
                  wraplength=430, justify='left').pack(anchor='w')
        buttons = ttk.Frame(body, style='Panel.TFrame')
        buttons.pack(fill='x', pady=(18, 0))
        apply_btn = RoundedButton(buttons, text='Rename files', primary=True, bg=PANEL)
        apply_btn.pack(side='right')
        RoundedButton(buttons, text='Cancel', bg=PANEL, command=dialog.destroy).pack(side='right', padx=(0, 8))

        def chosen():
            try:
                return datetime(*(int(float(var.get())) for var in values))
            except (TypeError, ValueError, OverflowError):
                return None

        def refresh(*_args):
            new = chosen()
            if new is None:
                shift_var.set('Not a valid date and time')
                example_var.set('')
                apply_btn.configure(command=None)
                return
            offset = new - first.datetime
            shift_var.set(f'Shift  {describe_offset(offset)}')
            name = Path(first.path).name
            stamp = f'{first.datetime:%Y%m%d-%H%M%S}'
            example_var.set(f'{name}  →  {name.replace(stamp, f"{new:%Y%m%d-%H%M%S}", 1)}' if offset else '')
            apply_btn.configure(command=confirm if offset else None)

        def confirm(_event=None):
            new = chosen()
            if new is None or new == first.datetime:
                return
            try:
                plan = plan_shift(exp.folder, new)
            except Exception as error:
                messagebox.showerror(title, f'The images cannot be renamed:\n{error}', parent=dialog)
                return
            folders = len({old.parent for old, _ in plan.renames})
            if not messagebox.askyesno(
                    title,
                    f'Rename {len(plan.renames)} images in {folders} plate folders and move their file times '
                    f'by {describe_offset(plan.offset)}?\n\nThe experiment will start {new:%Y-%m-%d %H:%M:%S}. '
                    f'Saved sessions in the experiment folder are updated to the new names, and a list of every '
                    f'old and new name is saved there as SPIRO_time_shift_….csv. To undo, set the start back to '
                    f'{first.datetime:%Y-%m-%d %H:%M:%S}.\n\nClose other programs that have these images open first.',
                    icon='warning', parent=dialog):
                return
            dialog.destroy()
            self._shift_experiment(plan)

        for var in values:
            var.trace_add('write', refresh)
        refresh()
        self._show_dialog(dialog, confirm)

    def _shift_experiment(self, plan):
        """Apply a planned time shift, then reload the experiment with the saved work."""
        title = 'Edit experiment start'
        self._autosave_session()
        self.configure(cursor='watch')
        self.update_idletasks()
        try:
            log = apply_shift(plan)
        except Exception as error:
            self.configure(cursor='')
            messagebox.showerror(title, f'Renaming failed and every image keeps its old name:\n{error}', parent=self)
            return
        try:
            update_saved_names(plan)
            note = ''
        except Exception as error:
            note = (f'\n\nSaved sessions could not all be updated ({error}). '
                    f'Results saved with the old names will need to be run again.')
        finally:
            self.configure(cursor='')
        messagebox.showinfo(title, f'Renamed {len(plan.renames)} images. The experiment now starts '
                                   f'{plan.new_start:%Y-%m-%d %H:%M:%S}.\n\nList of renamed files: {log.name}{note}',
                            parent=self)
        latest = latest_session(plan.folder)
        if latest.is_file():
            self._load_session_file(latest)
        else:
            self._begin_experiment_load()
            threading.Thread(target=self._load_worker, args=(str(plan.folder),), daemon=True).start()
