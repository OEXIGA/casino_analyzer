"""
draw_poker_analyzer.py — Pop-up flottante et bot autonome Draw Poker (5 cartes, 1 tirage).

Utilise :
  • draw_poker_engine.py     — Calcul combinatoire exact des 32 combinaisons + stats session
  • draw_poker_automation.py — Clics sécurisés (Distribuer + HOLD différentiel + Tirer)
  • vision.py                — Capture mss, OpenCV, RapidOCR et Template Matching enseignes
  • overlay_base.py          — Fenêtre flottante, queue thread-safe, calibration et config.toml

Note importante : la mise (MISE ALTECOINS, ½, 2×, Max) est strictement ignorée et
laissée entièrement sous contrôle manuel de l'utilisateur.
"""

import os
import threading
import time
import tkinter as tk

from mouse_automation import is_escape_pressed
from draw_poker_automation import DrawPokerAutomator
from draw_poker_engine import (
    PAYTABLE_KEYS,
    DrawPokerSessionStats,
    build_paytable,
    format_hold_summary,
    recommend_draw_poker_hold,
)
from overlay_base import (
    OverlayApp,
    append_log,
    build_zone_specs,
    check_session_limits,
    load_config,
    load_zones_from_file,
    save_zones_to_file,
)
from poker_engine import SUITS
from vision import DRAW_POKER_DEFAULT_FRACS, DrawPokerVisionDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_ZONE_SPECS = {
    'hand': ('Main (5 cartes)', '#10b981', DRAW_POKER_DEFAULT_FRACS['hand']),
    'actions': ('Bouton & Profit', '#38bdf8', DRAW_POKER_DEFAULT_FRACS['actions']),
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
    hand_idx: int | None = None,
    payout: int | None = None,
    alt_summary: str = "",
    ev_gap: float | None = None,
    held_mask: str = "",
    unknown_suits: int = 0,
    session_profit: int | None = None,
    max_lines: int = 5000,
) -> None:
    """Journalise chaque main de Draw Poker stabilisée dans detections.log."""
    cards_str = ",".join(_format_card_label(c) for c in cards)
    keep_str = ",".join(str(p) for p in keep_positions) if keep_positions else "aucune"
    extras: list[str] = []
    if hand_idx is not None:
        extras.append(f"hand=#{hand_idx}")
    if payout is not None:
        extras.append(f"payout={payout}x")
    if held_mask:
        extras.append(f"held={held_mask}")
    if alt_summary:
        extras.append(f"alt={alt_summary}")
    if ev_gap is not None:
        extras.append(f"ev_gap={ev_gap:+.3f}x")
    if unknown_suits > 0:
        extras.append(f"unk={unknown_suits}")
    if session_profit is not None:
        extras.append(f"profit={session_profit:+d}")
    extra_part = (" | " + " | ".join(extras)) if extras else ""
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | DRAW | C={cards_str} | "
        f"keep={keep_str} | hand={current_desc} | conf={conf:.2f} | "
        f"action={action_text} | ev={ev:.3f}x | gain={win_prob:.1f}%{extra_part}\n"
    )
    append_log(log_file, line, max_lines=max_lines)


def log_round_result(
    log_file: str,
    hand_idx: int,
    won: bool,
    final_cards: list[tuple[str, str]],
    hand_desc: str,
    gain: int | None,
    delta: int | None,
    session_profit: int | None,
    stats: DrawPokerSessionStats,
    max_lines: int = 5000,
) -> None:
    """Journalise le résultat d'une manche Draw Poker clôturée."""
    losses = max(0, stats.hands - stats.wins)
    wr = (100.0 * stats.wins / stats.hands) if stats.hands > 0 else 0.0
    final_s = ",".join(_format_card_label(c) for c in final_cards) if final_cards else "-"
    gain_s = str(gain) if gain is not None else "-"
    delta_s = f"{delta:+d}" if delta is not None else "-"
    prof_s = f"{session_profit:+d}" if session_profit is not None else "-"
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | DRAW_STATS | hand=#{hand_idx} | "
        f"result={'WIN' if won else 'LOSS'} | final={final_s} | hand_desc={hand_desc or '-'} | "
        f"gain={gain_s} | delta={delta_s} | profit={prof_s} | "
        f"record={stats.wins}G/{losses}P ({wr:.1f}%)\n"
    )
    append_log(log_file, line, max_lines=max_lines)


def log_automation(
    log_file: str,
    action_desc: str,
    ok: bool,
    detail: str,
    duration_s: float | None = None,
    phase: str = "",
    session_profit: int | None = None,
    max_lines: int = 5000,
) -> None:
    """Journalise une action d'automatisation Draw Poker dans detections.log."""
    status = "OK" if ok else "ERR"
    extras: list[str] = []
    if duration_s is not None:
        extras.append(f"dur={duration_s:.2f}s")
    if phase:
        extras.append(f"phase={phase}")
    if session_profit is not None:
        extras.append(f"profit={session_profit:+d}")
    extra_part = (" | " + " | ".join(extras)) if extras else ""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | DRAW_BOT | {status}{extra_part} | {action_desc} | {detail}\n"
    append_log(log_file, line, max_lines=max_lines)


class DrawPokerPopupApp(OverlayApp):
    """Application pop-up flottante avec bot Draw Poker en temps réel."""

    def __init__(self):
        cfg = load_config()
        dp_cfg = cfg.get('draw_poker', {})
        colors = cfg.get('colors', {})

        self._log_file = os.path.join(BASE_DIR, dp_cfg.get('log_file', 'detections.log'))
        self._log_max_lines = int(cfg.get('log_max_lines', 5000))
        self._zones_file = os.path.join(
            BASE_DIR, dp_cfg.get('capture_zones_file', 'draw_poker_capture_zones.json')
        )
        self._paytable = build_paytable({k: dp_cfg[k] for k in PAYTABLE_KEYS if k in dp_cfg})
        self._default_stop_loss = abs(int(dp_cfg.get('stop_loss', 0)))
        self._default_take_profit = max(0, int(dp_cfg.get('take_profit', 0)))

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
        dp_cfg = self._config.get('draw_poker', {})

        self.detector = DrawPokerVisionDetector(
            ocr_conf_threshold=ocr_thr,
            suit_match_threshold=suit_thr,
        )
        self.zones = load_zones_from_file(self._zones_file, list(BASE_ZONE_SPECS.keys()))

        pre_click_min_ms = int(dp_cfg.get(
            'pre_click_delay_min_ms',
            dp_cfg.get('pre_click_delay_ms', self._config.get('pre_click_delay_min_ms', 2000)),
        ))
        pre_click_max_ms = max(
            pre_click_min_ms,
            int(dp_cfg.get('pre_click_delay_max_ms', self._config.get('pre_click_delay_max_ms', 5000))),
        )
        rand_move = bool(dp_cfg.get('random_mouse_move', self._config.get('random_mouse_move', True)))
        self.session_stats = DrawPokerSessionStats()
        self.stop_loss_var = tk.IntVar(value=self._default_stop_loss)
        self.take_profit_var = tk.IntVar(value=self._default_take_profit)
        self.automator = DrawPokerAutomator(
            click_delay_ms=int(dp_cfg.get('click_delay_ms', 130)),
            card_click_delay_ms=int(dp_cfg.get('card_click_delay_ms', 110)),
            draw_delay_ms=int(dp_cfg.get('draw_delay_ms', 220)),
            pre_click_delay_ms=pre_click_min_ms,
            random_mouse_move=rand_move,
            pre_click_delay_max_ms=pre_click_max_ms,
        )

        self._auto_play = bool(dp_cfg.get('auto_play', False))
        self._click_busy = False
        self._abort_event = threading.Event()
        self._action_cooldown_ms = max(200, int(dp_cfg.get('action_cooldown_ms', 900)))
        self._deal_cooldown_ms = max(400, int(dp_cfg.get('deal_cooldown_ms', 2000)))
        self._draw_cooldown_ms = max(400, int(dp_cfg.get('draw_cooldown_ms', 2000)))
        self._draw_confirm_scans = max(1, int(dp_cfg.get('draw_confirm_scans', 2)))

        self._last_click_ts = 0.0
        self._last_deal_ts = 0.0
        self._last_draw_ts = 0.0
        self._last_acted_draw_state = None
        self._awaiting_draw_result = False
        self._last_profit_before_draw: int | None = None
        self._draw_ready_sig = None
        self._draw_ready_hits = 0

        self._last_ui_res: dict | None = None
        self._last_rec: dict | None = None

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
            fg='#94a3b8', bg=bg, padx=10, pady=2,
        )
        self.info_label.pack(fill=tk.X)

        self.ui_status_label = tk.Label(
            self.box,
            text="Phase: -- | Mise manuelle",
            font=('Segoe UI', 8, 'bold'),
            fg='#94a3b8',
            bg=bg,
            padx=10,
            pady=1,
        )
        self.ui_status_label.pack(fill=tk.X)

        # Contrôles d'automatisation (sans toucher à la mise)
        self.ctrl_frame = tk.Frame(self.box, bg=bg)
        self.ctrl_frame.pack(fill=tk.X, padx=10, pady=(3, 2))

        self.auto_btn = tk.Button(
            self.ctrl_frame,
            text="Auto: ON (ESC)" if self._auto_play else "Auto: OFF",
            command=self._toggle_auto_play,
            font=('Segoe UI', 8, 'bold'),
            fg='white',
            bg='#15803d' if self._auto_play else '#475569',
            activebackground='#166534' if self._auto_play else '#334155',
            activeforeground='white',
            bd=0,
            padx=8,
            pady=3,
            cursor='hand2',
        )
        self.auto_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.click_btn = tk.Button(
            self.ctrl_frame,
            text="Cliquer",
            command=self._manual_click_action,
            font=('Segoe UI', 8, 'bold'),
            fg='white',
            bg='#7c3aed',
            activebackground='#6d28d9',
            activeforeground='white',
            bd=0,
            padx=8,
            pady=3,
            cursor='hand2',
        )
        self.click_btn.pack(side=tk.LEFT)

        self.auto_status_label = tk.Label(
            self.box,
            text="Prêt (mise manuelle, ESC = STOP)",
            font=('Segoe UI', 8, 'italic'),
            fg='#94a3b8',
            bg=bg,
            padx=10,
            pady=2,
        )
        self.auto_status_label.pack(fill=tk.X)

        self.limits_frame = tk.Frame(self.box, bg=bg)
        self.limits_frame.pack(fill=tk.X, padx=10, pady=(0, 2))
        self._sl_lbl = tk.Label(self.limits_frame, text="SL:", font=('Segoe UI', 8), fg='#94a3b8', bg=bg)
        self._sl_lbl.pack(side=tk.LEFT, padx=(0, 2))
        self.stop_loss_spin = tk.Spinbox(
            self.limits_frame,
            from_=0,
            to=100000,
            increment=25,
            textvariable=self.stop_loss_var,
            width=5,
            font=('Segoe UI', 8),
            bg='#0f172a',
            fg='#fca5a5',
            buttonbackground='#334155',
            insertbackground='white',
            bd=0,
        )
        self.stop_loss_spin.pack(side=tk.LEFT, padx=(0, 6))
        self._tp_lbl = tk.Label(self.limits_frame, text="TP:", font=('Segoe UI', 8), fg='#94a3b8', bg=bg)
        self._tp_lbl.pack(side=tk.LEFT, padx=(0, 2))
        self.take_profit_spin = tk.Spinbox(
            self.limits_frame,
            from_=0,
            to=100000,
            increment=25,
            textvariable=self.take_profit_var,
            width=5,
            font=('Segoe UI', 8),
            bg='#0f172a',
            fg='#86efac',
            buttonbackground='#334155',
            insertbackground='white',
            bd=0,
        )
        self.take_profit_spin.pack(side=tk.LEFT, padx=(0, 4))
        self._lim_hint_lbl = tk.Label(
            self.limits_frame, text="(0=off)", font=('Segoe UI', 7, 'italic'), fg='#64748b', bg=bg
        )
        self._lim_hint_lbl.pack(side=tk.LEFT)

        self.session_frame = tk.Frame(self.box, bg=bg)
        self.session_frame.pack(fill=tk.X, padx=10, pady=(0, 4))

        self.session_label = tk.Label(
            self.session_frame,
            text=self.session_stats.format_summary(),
            font=('Segoe UI', 8, 'bold'),
            fg='#93c5fd',
            bg=bg,
            anchor=tk.W,
        )
        self.session_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.reset_stats_btn = tk.Button(
            self.session_frame,
            text="\u21ba",
            command=self._reset_session_stats,
            font=('Segoe UI', 8, 'bold'),
            fg='#cbd5e1',
            bg='#334155',
            activebackground='#475569',
            activeforeground='white',
            bd=0,
            padx=5,
            pady=0,
            cursor='hand2',
        )
        self.reset_stats_btn.pack(side=tk.RIGHT)

    def _all_drag_widgets(self) -> list:
        drag_widgets = super()._all_drag_widgets() + [
            self.cards_frame,
            self.hint_label,
            self.stats_frame,
            self.ev_label,
            self.hand_label,
            self.info_label,
            self.ui_status_label,
            self.ctrl_frame,
            self.auto_status_label,
            self.limits_frame,
            self._sl_lbl,
            self._tp_lbl,
            self._lim_hint_lbl,
            self.session_frame,
            self.session_label,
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
        for widget in (
            self.box,
            self.top_bar,
            self.cards_frame,
            self.stats_frame,
            self.ctrl_frame,
            self.limits_frame,
            self.session_frame,
        ):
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
        self.ui_status_label.config(bg=bg)
        self.auto_status_label.config(bg=bg)
        self.session_label.config(bg=bg)
        self._sl_lbl.config(bg=bg)
        self._tp_lbl.config(bg=bg)
        self._lim_hint_lbl.config(bg=bg)
        for btn in (self.pause_btn, self.cal_btn, self.close_btn):
            btn.config(bg=bg, activebackground=bg)

        self._update_card_slots(cards or [], keep_flags=keep_flags)

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._confirmed_cards = None
        self._empty_count = 0

    def _get_safe_limits(self) -> tuple[int, int]:
        try:
            sl = abs(int(self.stop_loss_var.get()))
        except (tk.TclError, ValueError):
            sl = 0
        try:
            tp = max(0, int(self.take_profit_var.get()))
        except (tk.TclError, ValueError):
            tp = 0
        return sl, tp

    def _enforce_session_limits(self) -> bool:
        if not self._auto_play:
            return False
        sl, tp = self._get_safe_limits()
        msg = check_session_limits(self.session_stats.last_session_profit, sl, tp)
        if msg is not None:
            self._set_auto_play(False, msg)
            log_automation(self._log_file, "Limite session", True, msg)
            return True
        return False

    def _set_auto_play(self, enabled: bool, status_msg: str | None = None):
        self._auto_play = bool(enabled)
        if not self._auto_play:
            self._abort_event.set()
        else:
            self._abort_event.clear()
            self._last_acted_draw_state = None
        if self.root.winfo_exists():
            self.auto_btn.config(
                text="Auto: ON (ESC)" if self._auto_play else "Auto: OFF",
                bg='#15803d' if self._auto_play else '#475569',
                activebackground='#166534' if self._auto_play else '#334155',
            )
            if status_msg is not None:
                fg = '#fca5a5' if ('Arrêt' in status_msg or 'ESC' in status_msg) else '#cbd5e1'
                self.auto_status_label.config(text=status_msg, fg=fg)

    def _toggle_auto_play(self):
        new_state = not self._auto_play
        msg = "Mode Auto activé (mise manuelle, ESC = STOP)" if new_state else "Mode Auto désactivé"
        self._set_auto_play(new_state, status_msg=msg)

    def _reset_session_stats(self):
        self.session_stats.reset()
        if self.root.winfo_exists():
            self.session_label.config(text=self.session_stats.format_summary())

    def _set_running(self, running: bool):
        if not running:
            self._abort_event.set()
        else:
            self._abort_event.clear()
        super()._set_running(running)

    def _open_calibration(self):
        self._abort_event.set()
        if self._auto_play:
            self._set_auto_play(False, "Auto stoppé (calibration)")
        super()._open_calibration()

    def _on_close(self):
        self._abort_event.set()
        super()._on_close()

    def _get_own_window_rects(self) -> list[tuple[int, int, int, int]]:
        rects: list[tuple[int, int, int, int]] = []
        for win in (self.root, self.calibration_window):
            try:
                if win is not None and win.winfo_exists() and win.winfo_viewable():
                    x0 = int(win.winfo_rootx())
                    y0 = int(win.winfo_rooty())
                    rects.append((x0, y0, x0 + int(win.winfo_width()), y0 + int(win.winfo_height())))
            except tk.TclError:
                pass
        return rects

    def _drain_result_queue(self):
        if self._auto_play and is_escape_pressed():
            self._set_auto_play(False, "Arrêt d'urgence (ESC)")
        super()._drain_result_queue()

    def _update_ui_status_label(self, res: dict):
        if not self.root.winfo_exists():
            return
        phase = res.get('phase', 'unknown')
        buttons = res.get('buttons') or {}
        card_boxes = res.get('card_boxes') or []
        held_pos = [f"#{i + 1}" for i, cb in enumerate(card_boxes) if cb.get('held')]

        if phase == 'deal':
            btn_txt = "Distribuer OK" if buttons.get('deal', {}).get('enabled') else "Distribuer (?)"
        elif phase == 'draw':
            btn_txt = "Tirer OK" if buttons.get('draw', {}).get('enabled') else "Tirer (?)"
        else:
            btn_txt = "En attente"
        held_txt = f" | HOLD: {' '.join(held_pos)}" if held_pos else ""
        self.ui_status_label.config(
            text=f"Phase: {phase.upper()} | {btn_txt}{held_txt}",
            fg='#7dd3fc' if buttons else '#94a3b8',
        )

    def _run_click_async(self, fn, action_desc: str, action_kind: str):
        if self._click_busy:
            return
        self._click_busy = True
        self._abort_event.clear()
        res = self._last_ui_res or {}
        phase = str(res.get('phase', '') or '')
        sess_prof = self.session_stats.last_session_profit
        t0 = time.monotonic()
        if self.root.winfo_exists():
            self.auto_status_label.config(text=f"Action : {action_desc}...", fg='#fef08a')

        def _worker():
            ok = False
            msg = ""
            meta = {}
            try:
                result = fn()
                if isinstance(result, tuple) and len(result) == 3:
                    ok, msg, meta = result
                else:
                    ok, msg = result
            except Exception as exc:
                ok, msg = False, f"Erreur : {exc}"
            duration_s = time.monotonic() - t0
            self._result_queue.put(
                ('click_done', (ok, msg, action_desc, action_kind, meta, duration_s, phase, sess_prof))
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _manual_click_action(self):
        res = self._last_ui_res
        if not res:
            self.auto_status_label.config(text="Aucune capture analysée", fg='#fca5a5')
            return

        phase = res.get('phase')
        buttons = res.get('buttons') or {}
        excluded = self._get_own_window_rects()

        if phase == 'deal':
            deal_btn = buttons.get('deal')
            if not deal_btn or not deal_btn.get('enabled'):
                self.auto_status_label.config(text="Bouton Distribuer non actif", fg='#fca5a5')
                return
            self._run_click_async(
                lambda btn=dict(deal_btn): self.automator.click_deal(
                    btn,
                    excluded_rects=excluded,
                    abort_event=self._abort_event,
                ),
                "Clic Distribuer",
                action_kind='deal',
            )
            return

        draw_btn = buttons.get('draw')
        card_boxes = res.get('card_boxes') or []
        rec = self._last_rec
        if not rec or not rec.get('action'):
            self.auto_status_label.config(text="Aucune recommandation prête", fg='#fca5a5')
            return
        if len(card_boxes) != 5:
            self.auto_status_label.config(text="5 cartes localisées requises", fg='#fca5a5')
            return
        if not draw_btn or not draw_btn.get('enabled'):
            self.auto_status_label.config(text="Bouton Tirer non actif", fg='#fca5a5')
            return

        keep_flags = tuple(rec['keep_flags'])
        boxes_copy = [dict(cb) for cb in card_boxes]
        self._run_click_async(
            lambda: self.automator.play_draw_hand(
                keep_flags=keep_flags,
                card_boxes=boxes_copy,
                draw_btn=dict(draw_btn),
                excluded_rects=excluded,
                abort_event=self._abort_event,
            ),
            "Clic Draw",
            action_kind='draw',
        )

    def _maybe_run_auto_draw(self, expected_state):
        if not self._auto_play or self._click_busy or not self._auto_running:
            return
        if is_escape_pressed():
            self._set_auto_play(False, "Arrêt d'urgence (ESC)")
            return
        res = self._last_ui_res
        rec = self._last_rec
        if not res or res.get('phase') != 'draw' or not rec or not rec.get('action'):
            return
        if expected_state is None or expected_state == self._last_acted_draw_state:
            return
        if self._draw_ready_hits < self._draw_confirm_scans:
            return

        buttons = res.get('buttons') or {}
        draw_btn = buttons.get('draw')
        card_boxes = res.get('card_boxes') or []
        if len(card_boxes) != 5 or not draw_btn or not draw_btn.get('enabled'):
            return

        now = time.monotonic()
        if (now - self._last_click_ts) * 1000.0 < self._action_cooldown_ms:
            return
        if (now - self._last_draw_ts) * 1000.0 < self._draw_cooldown_ms:
            return

        self._last_acted_draw_state = expected_state
        excluded = self._get_own_window_rects()
        keep_flags = tuple(rec['keep_flags'])
        boxes_copy = [dict(cb) for cb in card_boxes]
        self._run_click_async(
            lambda: self.automator.play_draw_hand(
                keep_flags=keep_flags,
                card_boxes=boxes_copy,
                draw_btn=dict(draw_btn),
                excluded_rects=excluded,
                abort_event=self._abort_event,
            ),
            "Auto Draw",
            action_kind='draw',
        )

    def _handle_extra_result(self, kind: str, payload):
        if kind == 'analysis':
            (
                expected_state,
                rec,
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
                self._last_rec = rec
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
                self._maybe_run_auto_draw(expected_state)
        elif kind == 'click_done':
            if len(payload) >= 8:
                ok, msg, action_desc, action_kind, _meta, duration_s, phase, sess_prof = payload[:8]
            else:
                ok, msg, action_desc, action_kind, _meta = payload
                duration_s, phase, sess_prof = None, "", None
            self._click_busy = False
            now = time.monotonic()
            self._last_click_ts = now
            if ok:
                if action_kind == 'deal':
                    self._last_deal_ts = now
                elif action_kind == 'draw':
                    self._last_draw_ts = now
                    self._awaiting_draw_result = True
                    self._last_profit_before_draw = self.session_stats.last_session_profit
            elif action_kind == 'draw':
                self._last_acted_draw_state = None

            log_automation(
                self._log_file,
                action_desc,
                ok,
                msg,
                duration_s=duration_s,
                phase=phase,
                session_profit=sess_prof,
                max_lines=getattr(self, '_log_max_lines', 5000),
            )
            if ok and self.detector is not None:
                self.detector.reset_cache()

            if self.root.winfo_exists():
                if not ok and ('Arrêt' in msg or 'ESC' in msg):
                    self._set_auto_play(False, msg)
                else:
                    fg = '#86efac' if ok else '#fca5a5'
                    self.auto_status_label.config(text=msg, fg=fg)

    def _handle_detection_result(self, res, err=None):
        self._auto_scan_busy = False
        if not self.root.winfo_exists() or err is not None or not res:
            return

        self._last_ui_res = res
        phase = res.get('phase') or 'unknown'
        buttons = res.get('buttons') or {}
        money = res.get('money') or {}
        meta = res.get('meta') or {}
        cards = list(res.get('cards') or [])
        card_boxes = list(res.get('card_boxes') or [])
        conf = float(res.get('conf', 0.0) or 0.0)

        self.session_stats.update_money(money.get('session_profit'), money.get('gain'))
        self.session_label.config(text=self.session_stats.format_summary())
        self._update_ui_status_label(res)

        if phase == 'deal':
            if self._awaiting_draw_result:
                gain_val = money.get('gain')
                profit_val = money.get('session_profit')
                won = bool(
                    (gain_val is not None and gain_val > 0)
                    or (
                        profit_val is not None
                        and self._last_profit_before_draw is not None
                        and profit_val > self._last_profit_before_draw
                    )
                )
                self.session_stats.record_hand(won=won, hand_desc=meta.get('hand_label', ''))
                delta = (
                    (profit_val - self._last_profit_before_draw)
                    if (profit_val is not None and self._last_profit_before_draw is not None)
                    else None
                )
                log_round_result(
                    self._log_file,
                    self.session_stats.hands,
                    won=won,
                    final_cards=cards,
                    hand_desc=meta.get('hand_label', ''),
                    gain=gain_val,
                    delta=delta,
                    session_profit=profit_val,
                    stats=self.session_stats,
                    max_lines=getattr(self, '_log_max_lines', 5000),
                )
                self._awaiting_draw_result = False
                self.session_label.config(text=self.session_stats.format_summary())

            self._reset_detection_state()
            self._last_acted_draw_state = None
            self._draw_ready_sig = None
            self._draw_ready_hits = 0
            self._last_rec = None

            if len(cards) == 5:
                hand_lbl = meta.get('hand_label') or "--"
                gain_val = money.get('gain')
                gain_txt = f"+{gain_val}" if (gain_val is not None and gain_val > 0) else (
                    str(gain_val) if gain_val is not None else "--"
                )
                self._set_action_display(
                    action_text="DISTRIBUER",
                    color_key='KEEP_ALL' if (gain_val is not None and gain_val > 0) else None,
                    cards=cards,
                    keep_flags=None,
                    hint_text=f"Fin de manche | Gain: {gain_txt} — Mise manuelle",
                    ev_text="EV: --",
                    hand_text=f"Main: {hand_lbl}",
                    info_text="Cliquez Distribuer (Deal) pour la manche suivante",
                )
            else:
                self._set_action_display(
                    action_text="DISTRIBUER",
                    color_key=None,
                    cards=[],
                    keep_flags=None,
                    hint_text="Mise manuelle — cliquez Distribuer (Deal)",
                    ev_text="EV: --",
                    hand_text="Main: --",
                    info_text="Prêt pour nouvelle manche",
                )

            if self._enforce_session_limits():
                return

            if self._auto_play and not self._click_busy and self._auto_running:
                deal_btn = buttons.get('deal')
                now = time.monotonic()
                if (
                    deal_btn
                    and deal_btn.get('enabled')
                    and (now - self._last_deal_ts) * 1000.0 >= self._deal_cooldown_ms
                    and (now - self._last_click_ts) * 1000.0 >= self._action_cooldown_ms
                ):
                    excluded = self._get_own_window_rects()
                    self._run_click_async(
                        lambda btn=dict(deal_btn), excl=excluded: self.automator.click_deal(
                            btn,
                            excluded_rects=excl,
                            abort_event=self._abort_event,
                        ),
                        "Auto Distribuer",
                        action_kind='deal',
                    )
            return

        if not cards:
            self._draw_ready_sig = None
            self._draw_ready_hits = 0
            self._last_rec = None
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
            self._draw_ready_sig = None
            self._draw_ready_hits = 0
            self._last_rec = None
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

        if phase == 'draw' and len(card_boxes) == 5 and buttons.get('draw', {}).get('enabled'):
            held_sig = tuple(bool(cb.get('held', False)) for cb in card_boxes)
            sig = (state, held_sig)
            if sig == self._draw_ready_sig:
                self._draw_ready_hits += 1
            else:
                self._draw_ready_sig = sig
                self._draw_ready_hits = 1
        else:
            self._draw_ready_sig = None
            self._draw_ready_hits = 0

        suits_known = all(s in SUITS for _, s in cards[:5])
        required_count = (
            1
            if (state == self._confirmed_cards or (conf >= 0.88 and suits_known))
            else 2
        )

        held_mask = "".join("1" if bool(cb.get('held', False)) else "0" for cb in card_boxes) if len(card_boxes) == 5 else ""
        if self._pending_count >= required_count and state != self._last_applied_state:
            self._confirmed_cards = state
            self._last_applied_state = state
            self._last_rec = None
            threading.Thread(
                target=self._run_draw_poker_analysis,
                args=(list(cards[:5]), conf, state, held_mask, self.session_stats.hands + 1, money.get('session_profit')),
                daemon=True,
            ).start()
        elif state == self._last_applied_state and self._last_rec is not None:
            self._maybe_run_auto_draw(state)

    def _run_draw_poker_analysis(
        self,
        cards: list[tuple[str, str]],
        conf: float,
        expected_state,
        held_mask: str = "",
        hand_idx: int | None = None,
        session_profit: int | None = None,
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
            hint_text = f"{hint_text}  [\u26a0 {rec['unknown_suits']} enseigne(s) incertaine(s)]"

        info_parts = ["5/5 cartes"]
        if rec['second_best'] is not None:
            info_parts.append(f"Alt: {format_hold_summary(rec['second_best'], norm_cards)}")
        info_text = " | ".join(info_parts)

        self._result_queue.put((
            'analysis',
            (
                expected_state,
                rec,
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
            alt_summary = (
                format_hold_summary(rec['second_best'], norm_cards)
                if rec['second_best'] is not None
                else ""
            )
            ev_gap = (
                float(rec['ev']) - float(rec['second_best']['ev'])
                if rec['second_best'] is not None
                else None
            )
            log_detection(
                self._log_file,
                norm_cards,
                conf,
                rec['action_text'],
                rec['keep_positions'],
                rec['ev'],
                rec['win_prob'],
                current_hand['description'],
                hand_idx=hand_idx,
                payout=current_hand.get('payout'),
                alt_summary=alt_summary,
                ev_gap=ev_gap,
                held_mask=held_mask,
                unknown_suits=int(rec.get('unknown_suits', 0) or 0),
                session_profit=session_profit,
                max_lines=getattr(self, '_log_max_lines', 5000),
            )


if __name__ == '__main__':
    DrawPokerPopupApp().run()
