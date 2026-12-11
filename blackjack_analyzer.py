"""
blackjack_analyzer.py — Pop-up flottante Blackjack avec auto-analyse continue de l'écran.

Utilise :
  • blackjack_engine.py — Calcul d'espérance exacte (PD) et gestion du split multi-mains
  • vision.py           — Capture mss + détection OpenCV / RapidOCR (mono et multi-mains)
  • overlay_base.py     — Fenêtre flottante, queue thread-safe, calibration et config.toml
"""

import os
import time
import tkinter as tk

from blackjack_engine import recommend_action, recommend_split_hands
from overlay_base import (
    OverlayApp,
    append_log,
    build_zone_specs,
    load_config,
    load_zones_from_file,
    save_zones_to_file,
)
from vision import BlackjackVisionDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_ZONE_SPECS = {
    'dealer': ('Croupier', '#f5c518', (0.15, 0.10, 0.85, 0.48)),
    'player': ('Joueur', '#0f9b0f', (0.15, 0.50, 0.85, 0.90)),
}


def log_detection(
    log_file: str,
    dealer: list[str],
    player: list[str],
    conf: float,
    action: str,
    evs: dict[str, float],
) -> None:
    """Journalise chaque main détectée et la décision dans detections.log (max 500 lignes)."""
    ev_str = " ".join(f"{k}={v:+.3f}" for k, v in evs.items())
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | D={','.join(dealer)} | "
        f"P={','.join(player)} | conf={conf:.2f} | action={action.upper()} | {ev_str}\n"
    )
    append_log(log_file, line)


def log_split_detection(
    log_file: str,
    dealer: list[str],
    split_results: list[dict],
    conf: float,
) -> None:
    """Journalise une situation de split multi-mains dans detections.log."""
    hands_str = " | ".join(
        f"M{idx + 1}={','.join(r['cards'])}:{(r['action'] or '?').upper()}"
        for idx, r in enumerate(split_results)
    )
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | D={','.join(dealer)} | "
        f"SPLIT | {hands_str} | conf={conf:.2f}\n"
    )
    append_log(log_file, line)


class BlackjackPopupApp(OverlayApp):
    """Application pop-up flottante pour l'analyse Blackjack en temps réel."""

    def __init__(self):
        cfg = load_config()
        bj_cfg = cfg.get('blackjack', {})
        colors = cfg.get('colors', {})

        self._log_file = os.path.join(BASE_DIR, bj_cfg.get('log_file', 'detections.log'))
        self._zones_file = os.path.join(BASE_DIR, bj_cfg.get('capture_zones_file', 'blackjack_capture_zones.json'))
        self._hit_soft_17 = bool(bj_cfg.get('hit_soft_17', False))
        self._das = bool(bj_cfg.get('das', True))
        self._resplit = bool(bj_cfg.get('resplit', False))

        action_colors = {
            'stand': colors.get('stand', '#15803d'),
            'hit': colors.get('hit', '#1d4ed8'),
            'double': colors.get('double', '#b45309'),
            'split': colors.get('split', '#7e22ce'),
            'bust': colors.get('bust', '#b91c1c'),
            None: colors.get('default', '#1e293b'),
            'default': colors.get('default', '#1e293b'),
        }
        zone_specs = build_zone_specs(BASE_ZONE_SPECS, cfg.get('zones', {}).get('blackjack'))

        super().__init__(
            config=cfg,
            zone_specs=zone_specs,
            action_colors=action_colors,
            title="Blackjack Analyzer",
            window_size=(1040, 700),
            app_section='blackjack',
        )

    def _init_vars(self):
        ocr_thr = float(self._config.get('ocr_confidence_threshold', 0.45))
        self.detector = BlackjackVisionDetector(ocr_conf_threshold=ocr_thr)
        self.zones = load_zones_from_file(self._zones_file, list(BASE_ZONE_SPECS.keys()))
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

    def _build_extra_ui(self):
        bg = self._action_colors[None]
        self.split_frame = tk.Frame(self.box, bg=bg)
        self._split_visible = False

    def _all_drag_widgets(self) -> list:
        return super()._all_drag_widgets() + [self.split_frame]

    def _bind_drag_recursive(self, widget):
        widget.bind('<ButtonPress-1>', self._start_drag)
        widget.bind('<B1-Motion>', self._on_drag)
        for child in widget.winfo_children():
            self._bind_drag_recursive(child)

    def _hide_split_panel(self):
        if self._split_visible:
            self.split_frame.pack_forget()
            self._split_visible = False
        for child in self.split_frame.winfo_children():
            child.destroy()

    def _set_single_display(self, text: str, action_key: str | None = None):
        self._hide_split_panel()
        self.action_label.config(font=('Segoe UI', 24, 'bold'))
        self._set_action_display(text, action_key)

    def _set_split_display(
        self,
        split_results: list[dict],
        active_hand_idx: int | None,
    ):
        if not self.root.winfo_exists():
            return

        if active_hand_idx is not None and 0 <= active_hand_idx < len(split_results):
            active_res = split_results[active_hand_idx]
            act = active_res['action']
            main_text = f"M{active_hand_idx + 1} : {act.upper() if act else '...'}"
            main_key = act
        else:
            main_text = " | ".join(
                f"M{i + 1}: {r['action'].upper() if r['action'] else '...'}"
                for i, r in enumerate(split_results)
            )
            main_key = None

        self.action_label.config(font=('Segoe UI', 19 if len(main_text) > 12 else 22, 'bold'))
        self._set_action_display(main_text, main_key)

        bg = self._action_colors.get(main_key, self._action_colors['default'])
        self.split_frame.config(bg=bg)

        for child in self.split_frame.winfo_children():
            child.destroy()

        for col in range(len(split_results)):
            self.split_frame.grid_columnconfigure(col, weight=1, uniform='bjsplit')

        for idx, hand_res in enumerate(split_results):
            is_active = (active_hand_idx == idx)
            act = hand_res['action']
            act_bg = self._action_colors.get(act, self._action_colors['default'])
            border_col = '#f5c518' if is_active else '#475569'
            border_w = 2 if is_active else 1

            card_box = tk.Frame(
                self.split_frame,
                bg='#0f172a',
                highlightthickness=border_w,
                highlightbackground=border_col,
                padx=8,
                pady=4,
            )
            card_box.grid(row=0, column=idx, sticky='ew', padx=3)

            prefix = "\u25b6 " if is_active else ""
            title_lbl = tk.Label(
                card_box,
                text=f"{prefix}MAIN {idx + 1} ({hand_res['total']})",
                font=('Segoe UI', 8, 'bold'),
                fg='#f5c518' if is_active else '#cbd5e1',
                bg='#0f172a',
            )
            title_lbl.pack()

            cards_lbl = tk.Label(
                card_box,
                text=" + ".join(hand_res['cards']) or "--",
                font=('Segoe UI', 10, 'bold'),
                fg='#e2e8f0',
                bg='#0f172a',
            )
            cards_lbl.pack(pady=(1, 3))

            act_lbl = tk.Label(
                card_box,
                text=act.upper() if act else "...",
                font=('Segoe UI', 11, 'bold'),
                fg='white',
                bg=act_bg,
                padx=8,
                pady=2,
            )
            act_lbl.pack(fill=tk.X)

        self._bind_drag_recursive(self.split_frame)
        if not self._split_visible:
            self.split_frame.pack(fill=tk.X, padx=8, pady=(0, 6))
            self._split_visible = True

    def _save_zones(self, zones: dict) -> None:
        save_zones_to_file(self._zones_file, zones, list(BASE_ZONE_SPECS.keys()))

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

    def _handle_detection_result(self, res, err=None):
        self._auto_scan_busy = False
        if not self.root.winfo_exists() or err is not None or not res:
            return

        dealer = res.get('dealer', [])
        player_hands = res.get('player_hands')
        if player_hands is None:
            player = res.get('player', [])
            player_hands = [player] if player else []
        active_hand_idx = res.get('active_hand_idx')

        has_playable_hand = any(len(h) >= 2 for h in player_hands)
        if len(dealer) < 1 or not player_hands or not has_playable_hand:
            self._incomplete_count += 1
            if self._incomplete_count >= 3:
                self._reset_detection_state()
                self._set_single_display("--", None)
            return

        self._incomplete_count = 0
        hands_key = tuple(tuple(h) for h in player_hands)
        state = (tuple(dealer), hands_key, active_hand_idx)
        if state == self._pending_state:
            self._pending_count += 1
        else:
            self._pending_state = state
            self._pending_count = 1

        conf = float(res.get('conf', 0.0) or 0.0)
        required_count = 1 if (conf >= 0.90 and len(dealer) >= 1 and has_playable_hand) else 2

        if self._pending_count >= required_count and state != self._last_applied_state:
            self._last_applied_state = state
            if len(player_hands) == 1:
                player = player_hands[0]
                action, evs = recommend_action(
                    player,
                    dealer,
                    hit_soft_17=self._hit_soft_17,
                    das=self._das,
                )
                if action is None:
                    self._set_single_display("--", None)
                else:
                    self._set_single_display(action.upper(), action)
                    if evs:
                        log_detection(self._log_file, dealer, player, conf, action, evs)
            else:
                split_results = recommend_split_hands(
                    player_hands,
                    dealer,
                    hit_soft_17=self._hit_soft_17,
                    das=self._das,
                    allow_resplit=self._resplit,
                )
                self._set_split_display(split_results, active_hand_idx)
                log_split_detection(self._log_file, dealer, split_results, conf)


if __name__ == '__main__':
    BlackjackPopupApp().run()
