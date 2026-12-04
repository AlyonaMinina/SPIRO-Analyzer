"""
spiro_widgets.py  —  Reusable GUI widgets
==========================================
DraggableCanvas   - canvas with draggable point handles
TimelapseViewer   - scrollable/playable frame viewer with overlay
ScaleDisplay      - converts between display and full-res coordinates
"""

import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
from typing import Callable, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════════
# COLOUR SCHEME
# ══════════════════════════════════════════════════════════════════════
BG       = '#1e1e2e'
BG_PANEL = '#313244'
FG       = '#cdd6f4'
ACCENT   = '#89b4fa'
GREEN    = '#a6e3a1'
RED      = '#f38ba8'
YELLOW   = '#f9e2af'
SURFACE  = '#45475a'


# ══════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════

def cv2pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def piltk(pil: Image.Image) -> ImageTk.PhotoImage:
    return ImageTk.PhotoImage(pil)

def fit_image(pil: Image.Image, max_w: int, max_h: int) -> Image.Image:
    p = pil.copy()
    p.thumbnail((max(1,max_w), max(1,max_h)), Image.LANCZOS)
    return p

def apply_style(widget, style_map: dict):
    """Apply ttk style configure."""
    s = ttk.Style(widget)
    for k, v in style_map.items():
        s.configure(k, **v)


# ══════════════════════════════════════════════════════════════════════
# DRAGGABLE HANDLE CANVAS
# ══════════════════════════════════════════════════════════════════════

class DraggableCanvas(tk.Canvas):
    """
    Canvas that displays an image and supports draggable circular handles.
    Coordinates are always in IMAGE space (not canvas/display space).
    The canvas auto-scales the image to fit.
    """

    HANDLE_R     = 7    # handle radius in display pixels
    HANDLE_COLOR = '#f9e2af'
    HANDLE_HOVER = '#fab387'

    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=BG, highlightthickness=0, **kwargs)
        self._img_bgr     = None
        self._img_tk      = None
        self._scale       = 1.0       # display px per image px
        self._handles     = {}        # name → [x_img, y_img, tag, on_move_cb]
        self._drag_handle = None
        self._overlay_fns = []        # list of callables(canvas) for overlays

        self.bind('<Configure>',    self._on_resize)
        self.bind('<ButtonPress-1>',self._on_press)
        self.bind('<B1-Motion>',    self._on_drag)
        self.bind('<ButtonRelease-1>', self._on_release)
        self.bind('<Motion>',       self._on_hover)

    # ── Public API ────────────────────────────────────────────────────

    def set_image(self, img_bgr: np.ndarray):
        self._img_bgr = img_bgr
        self._redraw()

    def set_image_rgb(self, img_rgb: np.ndarray):
        self._img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        self._redraw()

    def add_handle(self, name: str, x_img: float, y_img: float,
                   on_move: Optional[Callable] = None,
                   color: str = HANDLE_COLOR):
        """Add a draggable handle at image coordinates (x_img, y_img)."""
        self._handles[name] = {
            'x': x_img, 'y': y_img,
            'on_move': on_move,
            'color': color,
            'hover': False,
        }
        self._redraw()

    def move_handle(self, name: str, x_img: float, y_img: float):
        if name in self._handles:
            self._handles[name]['x'] = x_img
            self._handles[name]['y'] = y_img
            self._redraw()

    def get_handle(self, name: str) -> Optional[Tuple[float,float]]:
        h = self._handles.get(name)
        return (h['x'], h['y']) if h else None

    def remove_handle(self, name: str):
        self._handles.pop(name, None)
        self._redraw()

    def clear_handles(self):
        self._handles.clear()
        self._redraw()

    def add_overlay(self, fn: Callable):
        """Add a draw function called after image but before handles."""
        self._overlay_fns.append(fn)

    def clear_overlays(self):
        self._overlay_fns.clear()

    def img_to_canvas(self, x: float, y: float) -> Tuple[float,float]:
        return x * self._scale, y * self._scale

    def canvas_to_img(self, cx: float, cy: float) -> Tuple[float,float]:
        s = max(self._scale, 1e-6)
        return cx / s, cy / s

    @property
    def scale(self): return self._scale

    # ── Internal ──────────────────────────────────────────────────────

    def _on_resize(self, event):
        self._redraw()

    def _redraw(self):
        self.delete('all')
        if self._img_bgr is None:
            return
        cw = max(1, self.winfo_width())
        ch = max(1, self.winfo_height())
        pil = fit_image(cv2pil(self._img_bgr), cw, ch)
        self._scale = pil.width / self._img_bgr.shape[1]
        self._img_tk = piltk(pil)
        self.create_image(0, 0, anchor='nw', image=self._img_tk)
        # Overlay draw functions
        for fn in self._overlay_fns:
            fn(self)
        # Draw handles
        for name, h in self._handles.items():
            cx, cy = self.img_to_canvas(h['x'], h['y'])
            r = self.HANDLE_R
            col = self.HANDLE_HOVER if h['hover'] else h['color']
            self.create_oval(cx-r, cy-r, cx+r, cy+r,
                             fill=col, outline='white', width=1,
                             tags=('handle', name))

    def _handle_at(self, cx, cy) -> Optional[str]:
        r = self.HANDLE_R + 3
        for name, h in self._handles.items():
            hx, hy = self.img_to_canvas(h['x'], h['y'])
            if abs(cx-hx) <= r and abs(cy-hy) <= r:
                return name
        return None

    def _on_press(self, event):
        self._drag_handle = self._handle_at(event.x, event.y)

    def _on_drag(self, event):
        if self._drag_handle is None:
            return
        h = self._handles[self._drag_handle]
        ix, iy = self.canvas_to_img(event.x, event.y)
        # Clamp to image bounds
        if self._img_bgr is not None:
            H, W = self._img_bgr.shape[:2]
            ix = max(0, min(W-1, ix))
            iy = max(0, min(H-1, iy))
        h['x'], h['y'] = ix, iy
        if h['on_move']:
            h['on_move'](self._drag_handle, ix, iy)
        self._redraw()

    def _on_release(self, event):
        self._drag_handle = None

    def _on_hover(self, event):
        hit = self._handle_at(event.x, event.y)
        changed = False
        for name, h in self._handles.items():
            new_hover = (name == hit)
            if h['hover'] != new_hover:
                h['hover'] = new_hover
                changed = True
        if changed:
            self._redraw()
        self.configure(cursor='fleur' if hit else 'crosshair')


# ══════════════════════════════════════════════════════════════════════
# TIMELAPSE VIEWER
# ══════════════════════════════════════════════════════════════════════

class TimelapseViewer(ttk.Frame):
    """
    Scrollable + playable timelapse viewer.
    Shows one or two panels side-by-side (e.g. original | registered).
    Supports frame overlays drawn by caller.
    """

    def __init__(self, parent, n_panels=1, **kwargs):
        super().__init__(parent, **kwargs)
        self.configure(style='TFrame')
        self._frames_data  = []   # list of items; each item = list of n_panels images (BGR)
        self._frame_labels = []   # list of str labels per frame
        self._idx          = 0
        self._playing      = False
        self._speed_ms     = 200
        self._overlay_fns  = []   # list of fn(canvas_idx, canvas, frame_idx)
        self._on_frame_cb  = None # called when frame changes
        self._n_panels     = n_panels
        self._toggle_state = tk.BooleanVar(value=False)  # for view toggle

        self._build()

    def _build(self):
        # Controls bar
        cb = ttk.Frame(self); cb.pack(fill='x', pady=2)
        self._play_btn = ttk.Button(cb, text='▶', command=self._toggle_play, width=3)
        self._play_btn.pack(side='left', padx=3)
        ttk.Label(cb, text='Speed:').pack(side='left')
        self._speed = tk.IntVar(value=5)
        ttk.Scale(cb, from_=1, to=10, variable=self._speed,
                  orient='horizontal', length=80,
                  command=self._on_speed).pack(side='left', padx=4)
        ttk.Label(cb, text='Frame:').pack(side='left', padx=(8,0))
        self._slider = ttk.Scale(cb, from_=0, to=1, orient='horizontal',
                                  length=300, command=self._on_slider)
        self._slider.pack(side='left', padx=4)
        self._info_var = tk.StringVar(value='—')
        ttk.Label(cb, textvariable=self._info_var, width=38).pack(side='left')

        # Panel area
        pf = ttk.Frame(self); pf.pack(fill='both', expand=True)
        self._canvases = []
        for i in range(self._n_panels):
            c = tk.Canvas(pf, bg=BG, highlightthickness=0)
            c.grid(row=0, column=i, sticky='nsew', padx=1)
            pf.columnconfigure(i, weight=1)
            self._canvases.append(c)
        pf.rowconfigure(0, weight=1)
        for c in self._canvases:
            c.bind('<Configure>', lambda e: self._render())

    # ── Public API ────────────────────────────────────────────────────

    def load_frames(self, frames_data: list, labels: list = None):
        """
        frames_data: list of items.
          If n_panels=1: list of BGR arrays.
          If n_panels=2: list of (BGR, BGR) tuples.
        labels: optional list of strings shown in info bar.
        """
        self._frames_data  = frames_data
        self._frame_labels = labels or [str(i) for i in range(len(frames_data))]
        self._idx = 0
        n = max(0, len(frames_data)-1)
        self._slider.configure(to=n)
        self._slider.set(0)
        self._render()

    def set_frame(self, idx: int):
        idx = max(0, min(idx, len(self._frames_data)-1))
        self._idx = idx
        self._slider.set(idx)
        self._render()

    def current_frame(self) -> int:
        return self._idx

    def set_overlay(self, fn):
        """fn(canvas_idx, canvas, frame_idx) called after each render."""
        self._overlay_fns = [fn]

    def on_frame_change(self, cb):
        """Callback(frame_idx) when frame changes."""
        self._on_frame_cb = cb

    def get_toggle(self) -> bool:
        return self._toggle_state.get()

    def add_toggle_button(self, label_off: str, label_on: str):
        """Add a toggle button to the controls bar (call before packing)."""
        cb = self.winfo_children()[0]
        ttk.Separator(cb, orient='vertical').pack(side='left', padx=6, fill='y')
        self._toggle_lbl_off = label_off
        self._toggle_lbl_on  = label_on
        self._toggle_btn = ttk.Checkbutton(
            cb, text=label_off, variable=self._toggle_state,
            command=self._on_toggle)
        self._toggle_btn.pack(side='left', padx=4)

    def _on_toggle(self):
        lbl = self._toggle_lbl_on if self._toggle_state.get() else self._toggle_lbl_off
        self._toggle_btn.configure(text=lbl)
        self._render()

    # ── Internal ──────────────────────────────────────────────────────

    def _render(self):
        if not self._frames_data:
            return
        idx  = min(self._idx, len(self._frames_data)-1)
        item = self._frames_data[idx]

        # Normalise to list of panels
        if self._n_panels == 1:
            panels = [item]
        else:
            panels = list(item) if hasattr(item,'__iter__') else [item]
        panels = panels[:self._n_panels]

        for ci, canvas in enumerate(self._canvases):
            if ci >= len(panels):
                break
            bgr = panels[ci]
            if bgr is None:
                continue
            cw = max(1, canvas.winfo_width())
            ch = max(1, canvas.winfo_height())
            pil = fit_image(cv2pil(bgr), cw, ch)
            tk_img = piltk(pil)
            canvas.delete('all')
            canvas.create_image(0, 0, anchor='nw', image=tk_img)
            canvas._tk_img = tk_img
            # Overlays
            for fn in self._overlay_fns:
                fn(ci, canvas, idx)

        lbl = self._frame_labels[idx] if idx < len(self._frame_labels) else str(idx)
        self._info_var.set(f'Frame {idx+1}/{len(self._frames_data)}  {lbl}')
        if self._on_frame_cb:
            self._on_frame_cb(idx)

    def _on_slider(self, val):
        self._idx = int(float(val))
        self._render()

    def _on_speed(self, val):
        self._speed_ms = max(50, 1100 - int(float(val))*100)

    def _toggle_play(self):
        self._playing = not self._playing
        self._play_btn.configure(text='⏸' if self._playing else '▶')
        if self._playing:
            self._tick()

    def _tick(self):
        if not self._playing or not self._frames_data:
            return
        n = len(self._frames_data)
        self._idx = (self._idx + 1) % n
        self._slider.set(self._idx)
        self._render()
        ms = max(50, 1100 - self._speed.get()*100)
        self.after(ms, self._tick)


# ══════════════════════════════════════════════════════════════════════
# STATUS BAR
# ══════════════════════════════════════════════════════════════════════

class StatusBar(ttk.Frame):
    """Simple bottom status bar with progress."""
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self._var = tk.StringVar(value='Ready')
        ttk.Label(self, textvariable=self._var, anchor='w').pack(side='left', fill='x', expand=True)
        self._prog = ttk.Progressbar(self, mode='determinate', length=200)
        self._prog.pack(side='right', padx=4)

    def set(self, text: str, pct: float = 0):
        self._var.set(text)
        self._prog['value'] = pct
        self.update_idletasks()

    def done(self, text='Ready'):
        self._var.set(text)
        self._prog['value'] = 0
        self.update_idletasks()


# ══════════════════════════════════════════════════════════════════════
# APPLY GLOBAL STYLE
# ══════════════════════════════════════════════════════════════════════

def apply_global_style(root):
    s = ttk.Style(root)
    s.theme_use('clam')
    s.configure('TFrame',      background=BG)
    s.configure('TLabel',      background=BG,       foreground=FG,     font=('Segoe UI',10))
    s.configure('TButton',     background=BG_PANEL, foreground=FG,     font=('Segoe UI',10))
    s.configure('TLabelframe', background=BG,       foreground=ACCENT)
    s.configure('TLabelframe.Label',
                               background=BG,       foreground=ACCENT, font=('Segoe UI',10,'bold'))
    s.configure('TCheckbutton',background=BG,       foreground=FG)
    s.configure('TRadiobutton',background=BG,       foreground=FG)
    s.configure('TCombobox',   fieldbackground=BG_PANEL, foreground=FG)
    s.configure('TEntry',      fieldbackground=BG_PANEL, foreground=FG)
    s.configure('TSpinbox',    fieldbackground=BG_PANEL, foreground=FG)
    s.configure('TProgressbar',troughcolor=BG_PANEL,background=ACCENT)
    s.configure('TScale',      background=BG,       troughcolor=BG_PANEL)
    s.configure('TNotebook',   background=BG,       tabmargins=[2,2,2,0])
    s.configure('TNotebook.Tab',background=BG_PANEL,foreground=FG,     padding=[10,4])
    s.map('TNotebook.Tab',
          background=[('selected',BG)],
          foreground=[('selected',ACCENT)])
    s.configure('Treeview',    background=BG_PANEL, foreground=FG,
                               fieldbackground=BG_PANEL, rowheight=22)
    s.configure('Treeview.Heading', background=SURFACE, foreground=FG)
    s.configure('TSeparator',  background=SURFACE)
