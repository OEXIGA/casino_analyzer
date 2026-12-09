"""
overlay_base.py — Module commun aux deux analyseurs Casino.

Centralise :
  • _enable_dpi_awareness()          — DPI natif Windows
  • exclude_from_capture(win)         — WDA_EXCLUDEFROMCAPTURE
  • load_config()                     — Lecture de config.toml
  • OverlayApp                        — Classe de base Tkinter (fenêtre flottante,
                                          transparence, drag-and-drop, exclusion capture,
                                          calibration zones, file d'attente thread-safe)
  • ZoneCalibrationWindow               — Fenêtre de calibration générique
"""

import ctypes
import json
import os
import queue
import threading
import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw, ImageGrab, ImageTk

# ==============================================================================
# Configuration TOML
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.toml")


def load_config() -> dict:
    """Charge config.toml et retourne un dictionnaire plat avec des valeurs par défaut."""
    cfg = {
        'scan_interval_ms': 250,
        'ocr_confidence_threshold': 0.45,
        'use_mss': True,
        'blackjack': {
            'log_file': 'detections.log',
            'capture_zones_file': 'blackjack_capture_zones.json',
            'alpha': 0.93,
            'window_position': '+40+40',
            'hit_soft_17': False,
            'das': True,
        },
        'poker': {
            'log_file': 'detections.log',
            'capture_zones_file': 'poker_capture_zones.json',
            'alpha': 0.95,
            'window_position': '+40+40',
            'num_opponents': 1,
            'n_sims': 2500,
        },
        'colors': {
            'stand': '#15803d',
            'hit': '#1d4ed8',
            'double': '#b45309',
            'split': '#7e22ce',
            'bust': '#b91c1c',
            'raise_fort': '#15803d',
            'raise': '#b45309',
            'call': '#1d4ed8',
            'check': '#0f766e',
            'fold': '#991b1b',
            'default': '#1e293b',
        },
    }
    if not os.path.exists(CONFIG_FILE):
        return cfg
    try:
        import tomllib  # Python 3.11+
        with open(CONFIG_FILE, 'rb') as f:
            data = tomllib.load(f)
        for section in ('general', 'blackjack', 'poker', 'capture', 'colors'):
            if section in data:
                if section == 'general':
                    cfg['scan_interval_ms'] = data[section].get('scan_interval_ms', 250)
                    cfg['ocr_confidence_threshold'] = data[section].get('ocr_confidence_threshold', 0.45)
                elif section == 'capture':
                    cfg['use_mss'] = data[section].get('use_mss', True)
                else:
                    for k, v in data[section].items():
                        if section in cfg and isinstance(cfg[section], dict):
                            cfg[section][k] = v
    except Exception:
        pass
    return cfg


# ==============================================================================
# DPI Awareness
# ==============================================================================

def _enable_dpi_awareness() -> None:
    """Active le mode DPI natif Windows (pixels physiques 1:1)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_enable_dpi_awareness()


# ==============================================================================
# Exclusion de capture Windows
# ==============================================================================

def exclude_from_capture(win) -> bool:
    """Rend une fenêtre invisible pour la capture d'écran Windows (WDA_EXCLUDEFROMCAPTURE)."""
    try:
        win.update_idletasks()
        wid = win.winfo_id()
        if not wid:
            return False
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(wid) or wid
        return bool(user32.SetWindowDisplayAffinity(hwnd, 0x00000011))
    except Exception:
        return False


# ==============================================================================
# Capture d'écran unifiée (mss ou PIL)
# ==============================================================================

class ScreenCapture:
    """Abstraction de capture d'écran : mss (rapide) ou PIL.ImageGrab (fallback)."""

    def __init__(self, use_mss: bool = True):
        self._use_mss = use_mss and ScreenCapture._has_mss()
        self._mss_instance = None

    @staticmethod
    def _has_mss() -> bool:
        try:
            import mss  # noqa: F401
            return True
        except ImportError:
            return False

    def grab(self) -> Image.Image:
        """Capture l'écran complet et retourne une PIL Image RGB."""
        if self._use_mss:
            return self._grab_mss()
        return ImageGrab.grab()

    def _grab_mss(self) -> Image.Image:
        try:
            import mss
            if self._mss_instance is None:
                self._mss_instance = mss.mss()
            monitor = self._mss_instance.monitors[0]  # écran principal
            raw = self._mss_instance.grab(monitor)
            img = Image.frombytes('RGB', (raw.width, raw.height), raw.tobytes('raw', 'BGRX'))
            return img
        except Exception:
            # Fallback vers PIL si mss échoue
            return ImageGrab.grab()


# ==============================================================================
# Gestion des zones JSON
# ==============================================================================

def load_zones_from_file(filepath: str, zone_keys: list[str]) -> dict:
    """Charge les zones depuis un fichier JSON."""
    default = {key: None for key in zone_keys}
    if not os.path.exists(filepath):
        return default
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {
            key: (
                tuple(int(v) for v in data[key])
                if isinstance(data.get(key), (list, tuple)) and len(data[key]) == 4
                else None
            )
            for key in zone_keys
        }
    except (OSError, ValueError, TypeError):
        return default


def save_zones_to_file(filepath: str, zones: dict, zone_keys: list[str]) -> None:
    """Sauvegarde les zones dans un fichier JSON."""
    payload = {key: list(zones[key]) if zones.get(key) else None for key in zone_keys}
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
    except OSError:
        pass


# ==============================================================================
# Journalisation
# ==============================================================================

def append_log(log_file: str, line: str, max_lines: int = 500) -> None:
    """Ajoute une ligne au fichier de log (tronqué à max_lines)."""
    try:
        lines: list[str] = []
        if os.path.exists(log_file):
            with open(log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        lines.append(line)
        if len(lines) > max_lines:
            lines = lines[-max_lines:]
        with open(log_file, 'w', encoding='utf-8') as f:
            f.writelines(lines)
    except OSError:
        pass


# ==============================================================================
# Fenêtre de calibration générique
# ==============================================================================

class ZoneCalibrationWindow(tk.Toplevel):
    """
    Fenêtre de calibration générique pour tracer des zones sur un instantané figé.

    Parameters
    ----------
    parent_app : OverlayApp
        L'application parente (doit avoir .root, .zones, ._auto_running, ._set_running,
        ._reset_detection_state, ._on_calibration_closed, ._apply_capture_exclusion).
    zone_specs : dict
        {key: (label, color_hex, default_fracs)} — spécifie chaque zone à calibrer.
    title : str
        Titre de la fenêtre.
    window_size : tuple[int, int]
        Dimensions initiales de la fenêtre.
    save_zones_fn : callable
        Fonction de sauvegarde des zones.
    """

    def __init__(self, parent_app, zone_specs: dict, title: str = "Calibration",
                 window_size: tuple[int, int] = (1040, 700), save_zones_fn=None):
        super().__init__(parent_app.root)
        self.app = parent_app
        self._zone_specs = zone_specs
        self._save_zones_fn = save_zones_fn or (lambda z: None)

        self.title(title)
        self.configure(bg='#0d1117')
        self.geometry(f"{window_size[0]}x{window_size[1]}")
        self.zones = dict(parent_app.zones)
        self._was_running = parent_app._auto_running
        parent_app._set_running(False)

        self._draw_mode: str | None = None
        self._drag_start: tuple[int, int] | None = None
        self._drag_rect_id: int | None = None
        self._capture_ratio: float = 1.0
        self._screen_size: tuple[int, int] = (1, 1)
        self._raw_screenshot: Image.Image | None = None
        self._photo: ImageTk.PhotoImage | None = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(40, self._take_clean_snapshot)

    def _build_ui(self):
        toolbar = tk.Frame(self, bg='#16213e')
        toolbar.pack(fill=tk.X, padx=5, pady=5)
        self.status_label = tk.Label(
            toolbar,
            text="Instantané figé : tracez les zones puis Validez",
            font=('Segoe UI', 9, 'bold'),
            fg='#f5c518',
            bg='#16213e',
        )
        self.status_label.pack(side=tk.LEFT, padx=8)

        tk.Button(
            toolbar, text="\u2714 Valider & Fermer", command=self._validate_and_close,
            bg='#0f9b0f', fg='white', font=('Segoe UI', 9, 'bold'),
        ).pack(side=tk.RIGHT, padx=3)
        tk.Button(
            toolbar, text="\U0001f504 Actualiser", command=self._take_clean_snapshot,
            bg='#2a4a6a', fg='white', font=('Segoe UI', 9),
        ).pack(side=tk.RIGHT, padx=2)
        tk.Button(
            toolbar, text="Effacer zones", command=self._clear_zones,
            bg='#444', fg='white', font=('Segoe UI', 9),
        ).pack(side=tk.RIGHT, padx=2)

        # Boutons de zone dynamiques (ordre inverse pour que le premier soit à droite)
        for key, (label, color, _fracs) in self._zone_specs.items():
            tk.Button(
                toolbar, text=label,
                command=lambda k=key: self._begin_zone_draw(k),
                bg=color, fg='white', font=('Segoe UI', 9, 'bold'),
            ).pack(side=tk.RIGHT, padx=2)

        self.canvas = tk.Canvas(
            self, bg='#0d1117', cursor='crosshair',
            highlightthickness=1, highlightbackground='#333',
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))
        self.canvas.bind('<ButtonPress-1>', self._on_canvas_press)
        self.canvas.bind('<B1-Motion>', self._on_canvas_drag)
        self.canvas.bind('<ButtonRelease-1>', self._on_canvas_release)

    def _begin_zone_draw(self, mode: str):
        self._draw_mode = mode
        label = self._zone_specs[mode][0]
        self.status_label.config(text=f"Tracez le rectangle {label}...", fg='#f5c518')

    def _clear_zones(self):
        self.zones = {key: None for key in self._zone_specs}
        self._sync_zones()
        self.status_label.config(text="Zones réinitialisées (mode auto)", fg='#0f9b0f')

    def _sync_zones(self):
        self.app.zones = dict(self.zones)
        self._save_zones_fn(self.zones)
        self.app.detector.reset_cache()
        self._render_frozen_snapshot()

    def _on_canvas_press(self, event):
        if self._draw_mode:
            self._drag_start = (event.x, event.y)

    def _on_canvas_drag(self, event):
        if not self._draw_mode or not self._drag_start:
            return
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
        color = self._zone_specs[self._draw_mode][1]
        self._drag_rect_id = self.canvas.create_rectangle(
            self._drag_start[0], self._drag_start[1], event.x, event.y,
            outline=color, width=2, dash=(4, 2),
        )

    def _on_canvas_release(self, event):
        if not self._draw_mode or not self._drag_start:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None
        mode = self._draw_mode
        self._draw_mode = None
        if abs(x1 - x0) < 12 or abs(y1 - y0) < 12:
            return
        ratio = self._capture_ratio or 1.0
        sw, sh = self._screen_size
        self.zones[mode] = (
            max(0, min(sw - 1, int(min(x0, x1) / ratio))),
            max(0, min(sh - 1, int(min(y0, y1) / ratio))),
            max(1, min(sw, int(max(x0, x1) / ratio))),
            max(1, min(sh, int(max(y0, y1) / ratio))),
        )
        self._sync_zones()
        label = self._zone_specs[mode][0]
        self.status_label.config(text=f"Zone {label} enregistrée", fg='#0f9b0f')

    def _render_frozen_snapshot(self):
        if self._raw_screenshot is None:
            return
        w, h = self._raw_screenshot.size
        self._screen_size = (w, h)
        ratio = min(980 / w, 580 / h, 1.0)
        self._capture_ratio = ratio
        img = (
            self._raw_screenshot.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
            if ratio < 1.0 else self._raw_screenshot
        )
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self._photo)

        for key, (label, color, fracs) in self._zone_specs.items():
            box = self.zones.get(key)
            coords = [v * ratio for v in box] if box else [
                w * fracs[0] * ratio, h * fracs[1] * ratio,
                w * fracs[2] * ratio, h * fracs[3] * ratio,
            ]
            self.canvas.create_rectangle(*coords, outline=color, width=2, dash=() if box else (5, 4))
            self.canvas.create_text(
                coords[0] + 6, coords[1] + 10, text=label, anchor=tk.W,
                fill=color, font=('Segoe UI', 9, 'bold'),
            )

    def _take_clean_snapshot(self):
        if not self.winfo_exists():
            return
        root_visible = False
        try:
            root_visible = (self.app.root.state() != 'withdrawn')
            self.withdraw()
            if root_visible:
                self.app.root.withdraw()
            self.app.root.update_idletasks()
            time.sleep(0.12)
            self._raw_screenshot = ImageGrab.grab()
        except Exception as e:
            self.status_label.config(text=f"Erreur capture : {e}", fg='#e94560')
        finally:
            if root_visible and self.app.root.winfo_exists():
                self.app.root.deiconify()
            if self.winfo_exists():
                self.deiconify()
                self.lift()
                self.app._apply_capture_exclusion()
        if self._raw_screenshot is not None and self.winfo_exists():
            self._render_frozen_snapshot()
            self.status_label.config(
                text=f"Instantané propre ({self._screen_size[0]}x{self._screen_size[1]}) — Tracez puis Validez",
                fg='#0f9b0f',
            )

    def _validate_and_close(self):
        self._sync_zones()
        self.app._reset_detection_state()
        self._on_close()

    def _on_close(self):
        try:
            self.app._on_calibration_closed(resume=self._was_running)
        except Exception:
            pass
        if self.winfo_exists():
            self.destroy()


# ==============================================================================
# Classe de base pour les applications popup flottantes
# ==============================================================================

class OverlayApp:
    """
    Classe de base pour une application popup flottante Tkinter.

    Centralise :
      • Création de la fenêtre (overrideredirect, topmost, alpha)
      • Drag-and-drop
      • Exclusion de capture Windows
      • File d'attente thread-safe pour les résultats d'analyse
      • Calibration des zones
      • Boucle de capture automatique

    Les sous-classes doivent :
      1. Appeler super().__init__(config, zone_specs, ...) dans __init__
      2. Implémenter _build_extra_ui() pour ajouter des widgets spécifiques
      3. Implémenter _handle_detection_result(res) pour traiter les résultats
      4. Appeler self.run() pour lancer mainloop
    """

    def __init__(self, config: dict | None = None, zone_specs: dict | None = None,
                 action_colors: dict | None = None, title: str = "Casino Analyzer",
                 window_size: tuple[int, int] = (1040, 700)):
        self._config = config or load_config()
        self._zone_specs = zone_specs or {}
        self._action_colors = action_colors or {'default': '#1e293b'}
        self._title = title
        self._window_size = window_size

        # Fenêtre principale
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes('-topmost', True)
        alpha = self._config.get('blackjack', {}).get('alpha', 0.93)
        if 'poker' in self._config:
            alpha = self._config['poker'].get('alpha', 0.95)
        self.root.attributes('-alpha', alpha)
        pos = self._config.get('blackjack', {}).get('window_position', '+40+40')
        if 'poker' in self._config:
            pos = self._config['poker'].get('window_position', '+40+40')
        self.root.geometry(pos)

        self._drag_offset = (0, 0)
        self.detector = None  # À définir dans la sous-classe
        self.zones: dict = {}
        self.calibration_window: ZoneCalibrationWindow | None = None
        self._capture_excluded = False
        self._auto_running = True
        self._auto_scan_busy = False
        self._auto_after_id: str | None = None
        self._poll_after_id: str | None = None
        self._result_queue: queue.SimpleQueue = queue.SimpleQueue()

        # Capture d'écran
        use_mss = self._config.get('use_mss', True)
        self._screen_capture = ScreenCapture(use_mss=use_mss)

                # Hook : la sous-classe peut créer ses variables Tkinter ici (root existe déjà)
        self._init_vars()

        # Construction UI
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._apply_capture_exclusion)
        self.root.after(150, self._auto_capture_tick)
        self._poll_after_id = self.root.after(40, self._drain_result_queue)

    def _init_vars(self):
        """Hook : les sous-classes créent ici leurs variables Tkinter (root existe déjà)."""
        pass

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        bg = self._action_colors.get('default', '#1e293b')
        self.root.configure(bg=bg)
        self.box = tk.Frame(
            self.root, bg=bg, bd=2, relief=tk.RIDGE,
            highlightthickness=2, highlightbackground='#f5c518',
        )
        self.box.pack(fill=tk.BOTH, expand=True)

        self.top_bar = tk.Frame(self.box, bg=bg)
        self.top_bar.pack(fill=tk.X, padx=4, pady=(2, 0))
        btn_cfg = dict(
            font=('Segoe UI', 8, 'bold'), bg=bg, fg='#e2e8f0',
            bd=0, highlightthickness=0, activebackground=bg,
            activeforeground='white', cursor='hand2',
        )
        self.close_btn = tk.Button(self.top_bar, text='\u2715', command=self._on_close, **btn_cfg)
        self.close_btn.pack(side=tk.RIGHT, padx=(2, 0))
        self.cal_btn = tk.Button(self.top_bar, text='\U0001f3af', command=self._open_calibration, **btn_cfg)
        self.cal_btn.pack(side=tk.RIGHT, padx=2)
        self.pause_btn = tk.Button(
            self.top_bar, text='\u23f8',
            command=lambda: self._set_running(not self._auto_running), **btn_cfg,
        )
        self.pause_btn.pack(side=tk.RIGHT, padx=2)

        # Widget d'action principal (à personnaliser dans la sous-classe)
        self.action_label = tk.Label(
            self.box, text="--", font=('Segoe UI', 24, 'bold'),
            fg='white', bg=bg, padx=24, pady=10,
        )
        self.action_label.pack()

        # Hook pour les sous-classes
        self._build_extra_ui()

        for widget in self._all_drag_widgets():
            widget.bind('<ButtonPress-1>', self._start_drag)
            widget.bind('<B1-Motion>', self._on_drag)

    def _build_extra_ui(self):
        """Hook : les sous-classes ajoutent ici leurs widgets spécifiques."""
        pass

    def _all_drag_widgets(self) -> list:
        """Liste des widgets sur lesquels le drag est actif."""
        return [self.box, self.top_bar, self.action_label]

    # ------------------------------------------------------------------ Drag

    def _start_drag(self, event):
        self._drag_offset = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag(self, event):
        self.root.geometry(f"+{event.x_root - self._drag_offset[0]}+{event.y_root - self._drag_offset[1]}")

    # ------------------------------------------------------------------ Capture exclusion

    def _apply_capture_exclusion(self):
        self._capture_excluded = exclude_from_capture(self.root)

    def _mask_own_windows(self, full_img: Image.Image) -> Image.Image:
        if self._capture_excluded:
            return full_img
        draw = ImageDraw.Draw(full_img)
        sw, sh = full_img.size
        for win in (self.root, self.calibration_window):
            try:
                if win is not None and win.winfo_exists() and win.winfo_viewable():
                    x0, y0 = max(0, win.winfo_rootx()), max(0, win.winfo_rooty())
                    x1, y1 = min(sw, x0 + win.winfo_width()), min(sh, y0 + win.winfo_height())
                    if x1 > x0 and y1 > y0:
                        draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
            except tk.TclError:
                pass
        return full_img

    # ------------------------------------------------------------------ Display helpers

    def _set_action_display(self, text: str, action_key: str | None = None):
        """Met à jour l'affichage de l'action principale."""
        if not self.root.winfo_exists():
            return
        bg = self._action_colors.get(action_key, self._action_colors.get('default', '#1e293b'))
        self.root.configure(bg=bg)
        self.box.config(bg=bg)
        self.top_bar.config(bg=bg)
        self.action_label.config(text=text, bg=bg)
        for btn in (self.pause_btn, self.cal_btn, self.close_btn):
            btn.config(bg=bg, activebackground=bg)

    # ------------------------------------------------------------------ State management

    def _reset_detection_state(self):
        """Réinitialise l'état de détection (appelé par la calibration)."""
        pass

    def _set_running(self, running: bool):
        self._auto_running = running
        if not running and self._auto_after_id:
            try:
                self.root.after_cancel(self._auto_after_id)
            except tk.TclError:
                pass
            self._auto_after_id = None
        if self.root.winfo_exists():
            self.pause_btn.config(text='\u23f8' if running else '\u25b6')
            if running:
                self._auto_capture_tick()

    def _on_calibration_closed(self, resume: bool):
        self.calibration_window = None
        if resume and self.root.winfo_exists():
            self._set_running(True)

    def _open_calibration(self):
        if self.calibration_window and self.calibration_window.winfo_exists():
            self.calibration_window.deiconify()
            self.calibration_window.lift()
        else:
            self.calibration_window = ZoneCalibrationWindow(
                self,
                zone_specs=self._zone_specs,
                title=f"Calibration des zones — {self._title}",
                window_size=self._window_size,
                save_zones_fn=self._save_zones,
            )

    def _save_zones(self, zones: dict) -> None:
        """Sauvegarde les zones (override dans la sous-classe si nécessaire)."""
        pass

    # ------------------------------------------------------------------ Auto-capture loop

    def _auto_capture_tick(self):
        if not self._auto_running or not self.root.winfo_exists():
            return
        if not self._auto_scan_busy:
            try:
                screenshot = self._mask_own_windows(self._screen_capture.grab())
                self._auto_scan_busy = True
                threading.Thread(
                    target=self._run_detection_async,
                    args=(screenshot, dict(self.zones)),
                    daemon=True,
                ).start()
            except Exception:
                self._auto_scan_busy = False
        if self._auto_running:
            self._auto_after_id = self.root.after(
                self._config.get('scan_interval_ms', 250),
                self._auto_capture_tick,
            )

    def _run_detection_async(self, screenshot, zones):
        """Exécuté dans un thread : analyse la capture et pousse le résultat dans la queue."""
        res = err = None
        try:
            res = self.detector.analyze_screenshot(screenshot, zones)
        except Exception as exc:
            err = exc
        self._result_queue.put(('detection', (res, err)))

    def _drain_result_queue(self):
        """Exécuté dans le thread principal : consomme la file de résultats."""
        if not self.root.winfo_exists():
            return
        while True:
            try:
                kind, payload = self._result_queue.get_nowait()
            except queue.Empty:
                break
            if kind == 'detection':
                res, err = payload
                self._handle_detection_result(res, err)
            else:
                self._handle_extra_result(kind, payload)
        if self.root.winfo_exists():
            self._poll_after_id = self.root.after(40, self._drain_result_queue)

    def _handle_detection_result(self, res, err=None):
        """Hook : traite le résultat de détection (override dans la sous-classe)."""
        self._auto_scan_busy = False

    def _handle_extra_result(self, kind: str, payload):
        """Hook : traite un résultat supplémentaire de la file (override si nécessaire)."""
        pass

    # ------------------------------------------------------------------ Close / Run

    def _on_close(self):
        self._set_running(False)
        if self._poll_after_id:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        if self.calibration_window and self.calibration_window.winfo_exists():
            self.calibration_window.destroy()
            self.calibration_window = None
        if self.root.winfo_exists():
            self.root.destroy()

    def run(self):
        self.root.mainloop()