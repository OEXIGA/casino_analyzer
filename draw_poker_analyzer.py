"""
draw_poker_analyzer.py — Pop-up flottante Draw Poker (5 cartes, 1 seul remplacement).

Utilise :
  • draw_poker_engine.py — Calcul combinatoire exact des 32 combinaisons de garde
  • vision.py            — Capture mss, OpenCV, RapidOCR et Template Matching enseignes
  • overlay_base.py      — Fenêtre flottante, queue thread-safe, calibration et config.toml
"""

import os
import threading
import time
import tkinter as tk

from draw_poker_engine import (
    PAYTABLE_KEYS,
    build_paytable,
    format_hold_summary,
    recommend_draw_poker_hold,
)
from overlay_base import (
    OverlayApp,
    append_log,
    build_zone_specs,
    load_config,
    load_zones_from_file,
    save_zones_to_file,
)
from poker_engine import SUITS
from vision import DRAW_POKER_DEFAULT_FRACS, DrawPokerVisionDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_ZONE_SPECS = {
    'hand': ('Main (5 cartes)', '#10b981', DRAW_POKER_DEFAULT_FRACS['hand']),
}


def _format_card_label(card: tuple[str, str]) -> str:
    rank, suit = card
    return f"{rank}{suit if suit in SUITS else '?'}"


def log_detection(
    log_file: str,
    cards: list[tuple[str, str]],
    conf: float,
    action_text: str,
    keep_positions: tuple[int, ...],
    ev: float,
    win_prob: float,
    current_desc: str,
) -> None:
    """Journalise chaque main de Draw Poker stabilisée dans detections.log (max 500 lignes)."""
    cards_str = ",".join(_format_card_label(c) for c in cards)
    keep_str = ",".join(str(p) for p in keep_positions) if keep_positions else "aucune"
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | DRAW | C={cards_str} | "
        f"keep={keep_str} | hand={current_desc} | conf={conf:.2f} | "
        f"action={action_text} | ev={ev:.3f}x | gain={win_prob:.1f}%\n"
    )
    append_log(log_file, line)


class DrawPokerPopupApp(OverlayApp):
    """Application pop-up flottante pour l'analyse Draw Poker en temps réel."""

    def __init__(self):
        cfg = load_config()
        dp_cfg = cfg.get('draw_poker', {})
        colors = cfg.get('colors', {})

        self._log_file = os.path.join(BASE_DIR, dp_cfg.get('log_file', 'detections.log'))
        self._zones_file = os.path.join(
            BASE_DIR, dp_cfg.get('capture_zones_file', 'draw_poker_capture_zones.json')
        )
        self._paytable = build_paytable({k: dp_cfg[k] for k in PAYTABLE_KEYS if k in dp_cfg})

        action_colors = {
            'KEEP_ALL': colors.get('keep_all', '#15803d'),
            'KEEP_SOME': colors.get('keep_some', '#1d4ed8'),
            'DISCARD_ALL': colors.get('discard_all', '#b45309'),
            None: colors.get('default', '#1e293b'),
            'default': colors.get('default', '#1e293b'),
        }
        zone_specs = build_zone_specs(BASE_ZONE_SPECS, cfg.get('zones', {}).get('draw_poker'))

        super().__init__(
            config=cfg,
            zone_specs=zone_specs,
            action_colors=action_colors,
            title="Draw Poker Analyzer",
            window_size=(1100, 720),
            app_section='draw_poker',
        )

    def _init_vars(self):
        ocr_thr = float(self._config.get('ocr_confidence_threshold', 0.45))
        suit_thr = float(self._config.get('suit_match_threshold', 0.38))
        self.detector = DrawPokerVisionDetector(
            ocr_conf_threshold=ocr_thr,
            suit_match_threshold=suit_thr,
        )
        self.zones = load_zones_from_file(self._zones_file, list(BASE_ZONE_SPECS.keys()))

        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._confirmed_cards = None
        self._empty_count = 0

    def _save_zones(self, zones: dict) -> None:
        save_zones_to_file(self._zones_file, zones, list(BASE_ZONE_SPECS.keys()))

    def _build_extra_ui(self):
        bg = self._action_colors[None]
        self.action_label.config(font=('Segoe UI', 20, 'bold'), padx=18, pady=4)

        # Barre visuelle des 5 cartes (#1 .. #5)
        self.cards_frame = tk.Frame(self.box, bg=bg)
        self.cards_frame.pack(fill=tk.X, padx=10, pady=(2, 4))
        for col in range(5):
            self.cards_frame.grid_columnconfigure(col, weight=1, uniform='dpcard')

        self._card_slots: list[tuple[tk.Frame, tk.Label, tk.Label]] = []
        for idx in range(5):
            slot_frame = tk.Frame(
                self.cards_frame,
                bg='#0f172a',
                highlightthickness=1,
                highlightbackground='#334155',
                padx=6,
                pady=4,
            )
            slot_frame.grid(row=0, column=idx, sticky='ew', padx=3)

            card_lbl = tk.Label(
                slot_frame,
                text=f"#{idx + 1} : --",
                font=('Segoe UI', 10, 'bold'),
                fg='#cbd5e1',
                bg='#0f172a',
            )
            card_lbl.pack()

            state_lbl = tk.Label(
                slot_frame,
                text="--",
                font=('Segoe UI', 8, 'bold'),
                fg='#94a3b8',
                bg='#0f172a',
            )
            state_lbl.pack()

            self._card_slots.append((slot_frame, card_lbl, state_lbl))

        self.hint_label = tk.Label(
            self.box, text="", font=('Segoe UI', 9, 'bold'),
            fg='#fef08a', bg=bg, padx=10,
        )
        self.hint_label.pack(fill=tk.X, pady=(0, 2))

        self.stats_frame = tk.Frame(self.box, bg=bg)
        self.stats_frame.pack(fill=tk.X, padx=10, pady=(0, 2))

        self.ev_label = tk.Label(
            self.stats_frame, text="EV: --", font=('Segoe UI', 10, 'bold'),
            fg='#e2e8f0', bg=bg, padx=4,
        )
        self.ev_label.pack(side=tk.LEFT)

        self.hand_label = tk.Label(
            self.stats_frame, text="Main: --", font=('Segoe UI', 10),
            fg='#cbd5e1', bg=bg, padx=4,
        )
        self.hand_label.pack(side=tk.RIGHT)

        self.info_label = tk.Label(
            self.box, text="En attente de 5 cartes...", font=('Segoe UI', 8, 'italic'),
            fg='#94a3b8', bg=bg, padx=10, pady=3,
        )
        self.info_label.pack(fill=tk.X)

    def _all_drag_widgets(self) -> list:
        drag_widgets = super()._all_drag_widgets() + [
            self.cards_frame,
            self.hint_label,
            self.stats_frame,
            self.ev_label,
            self.hand_label,
            self.info_label,
        ]
        for slot_frame, card_lbl, state_lbl in self._card_slots:
            drag_widgets.extend([slot_frame, card_lbl, state_lbl])
        return drag_widgets

    def _update_card_slots(
        self,
        cards: list[tuple[str, str]],
        keep_flags: tuple[bool, ...] | None = None,
    ) -> None:
        if not self.root.winfo_exists():
            return
        for idx, (slot_frame, card_lbl, state_lbl) in enumerate(self._card_slots):
            card_txt = f"#{idx + 1} : {_format_card_label(cards[idx])}" if idx < len(cards) else f"#{idx + 1} : --"
            if keep_flags is None:
                slot_bg = '#0f172a'
                border_col = '#334155'
                card_fg = '#e2e8f0' if idx < len(cards) else '#94a3b8'
                state_txt = "--"
                state_fg = '#94a3b8'
            elif keep_flags[idx]:
                slot_bg = '#15803d'
                border_col = '#f5c518'
                card_fg = '#ffffff'
                state_txt = "GARDER"
                state_fg = '#fef08a'
            else:
                slot_bg = '#1e293b'
                border_col = '#475569'
                card_fg = '#94a3b8'
                state_txt = "JETER"
                state_fg = '#94a3b8'

            slot_frame.config(bg=slot_bg, highlightbackground=border_col)
            card_lbl.config(text=card_txt, bg=slot_bg, fg=card_fg)
            state_lbl.config(text=state_txt, bg=slot_bg, fg=state_fg)

    def _set_action_display(
        self,
        action_text: str,
        color_key: str | None = None,
        cards: list[tuple[str, str]] | None = None,
        keep_flags: tuple[bool, ...] | None = None,
        hint_text: str = "",
        ev_text: str = "EV: --",
        hand_text: str = "Main: --",
        info_text: str = "",
    ):
        if not self.root.winfo_exists():
            return
        bg = self._action_colors.get(color_key, self._action_colors[None])

        self.root.configure(bg=bg)
        for widget in (self.box, self.top_bar, self.cards_frame, self.stats_frame):
            widget.config(bg=bg)

        self.action_label.config(text=action_text, bg=bg)
        self.hint_label.config(text=hint_text, bg=bg)
        self.ev_label.config(text=ev_text, bg=bg)
        self.hand_label.config(text=hand_text, bg=bg)
        self.info_label.config(
            text=info_text,
            bg=bg,
            fg='#e2e8f0' if color_key is not None else '#94a3b8',
        )
        for btn in (self.pause_btn, self.cal_btn, self.close_btn):
            btn.config(bg=bg, activebackground=bg)

        self._update_card_slots(cards or [], keep_flags=keep_flags)

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._confirmed_cards = None
        self._empty_count = 0

    def _handle_extra_result(self, kind: str, payload):
        if kind == 'analysis':
            (
                expected_state,
                action_text,
                color_key,
                cards,
                keep_flags,
                hint_text,
                ev_text,
                hand_text,
                info_text,
            ) = payload
            if expected_state is None or self._last_applied_state == expected_state:
                self._set_action_display(
                    action_text=action_text,
                    color_key=color_key,
                    cards=cards,
                    keep_flags=keep_flags,
                    hint_text=hint_text,
                    ev_text=ev_text,
                    hand_text=hand_text,
                    info_text=info_text,
                )

    def _handle_detection_result(self, res, err=None):
        self._auto_scan_busy = False
        if not self.root.winfo_exists() or err is not None or not res:
            return

        cards = list(res.get('cards') or [])
        conf = float(res.get('conf', 0.0) or 0.0)

        if not cards:
            self._empty_count += 1
            if self._empty_count >= 3:
                self._reset_detection_state()
                self._set_action_display(
                    action_text="--",
                    color_key=None,
                    cards=[],
                    keep_flags=None,
                    hint_text="",
                    ev_text="EV: --",
                    hand_text="Main: --",
                    info_text="En attente de 5 cartes... (\U0001f3af pour calibrer)",
                )
            return

        self._empty_count = 0
        if len(cards) < 5:
            self._last_applied_state = None
            self._pending_state = None
            self._pending_count = 0
            self._set_action_display(
                action_text="--",
                color_key=None,
                cards=cards,
                keep_flags=None,
                hint_text=f"{len(cards)}/5 cartes détectées — lecture en cours...",
                ev_text="EV: --",
                hand_text="Main: --",
                info_text="Vérifiez la zone de capture (\U0001f3af) si des cartes manquent",
            )
            return

        state = tuple(cards[:5])
        if state == self._pending_state:
            self._pending_count += 1
        else:
            self._pending_state = state
            self._pending_count = 1

        suits_known = all(s in SUITS for _, s in cards[:5])
        required_count = (
            1
            if (state == self._confirmed_cards or (conf >= 0.88 and suits_known))
            else 2
        )

        if self._pending_count >= required_count and state != self._last_applied_state:
            self._confirmed_cards = state
            self._last_applied_state = state
            threading.Thread(
                target=self._run_draw_poker_analysis,
                args=(list(cards[:5]), conf, state),
                daemon=True,
            ).start()

    def _run_draw_poker_analysis(
        self,
        cards: list[tuple[str, str]],
        conf: float,
        expected_state,
    ):
        """Calcule la combinaison optimale dans un thread et met à jour l'interface."""
        rec = recommend_draw_poker_hold(cards, paytable=self._paytable)
        action = rec['action']
        norm_cards = rec['normalized_cards'] or list(cards[:5])
        current_hand = rec['current_hand']

        ev_text = f"EV: {rec['ev']:.2f}x (Gain: {rec['win_prob']:.1f}%)"
        hand_text = f"Main: {current_hand['description']} ({current_hand['payout']}x)"

        hint_text = rec['cards_hint']
        if rec['unknown_suits'] > 0:
            hint_text = f"{hint_text}  [⚠ {rec['unknown_suits']} enseigne(s) incertaine(s)]"

        info_parts = ["5/5 cartes"]
        if rec['second_best'] is not None:
            info_parts.append(f"Alt: {format_hold_summary(rec['second_best'], norm_cards)}")
        info_text = " | ".join(info_parts)

        self._result_queue.put((
            'analysis',
            (
                expected_state,
                rec['action_text'],
                action,
                norm_cards,
                rec['keep_flags'],
                hint_text,
                ev_text,
                hand_text,
                info_text,
            ),
        ))

        if action is not None:
            log_detection(
                self._log_file,
                norm_cards,
                conf,
                rec['action_text'],
                rec['keep_positions'],
                rec['ev'],
                rec['win_prob'],
                current_hand['description'],
            )


if __name__ == '__main__':
    DrawPokerPopupApp().run()
