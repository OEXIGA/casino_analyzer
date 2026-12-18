"""
blackjack_analyzer.py — Pop-up flottante Blackjack avec auto-analyse continue,
localisation des boutons/jetons/soldes, calcul de mise (%) et automatisation des clics.

Utilise :
  • blackjack_engine.py     — Calcul d'espérance exacte (PD), split multi-mains et calcul de mise
  • blackjack_automation.py — Primitives Windows SendInput sécurisées (ESC, coin écran, exclusions)
  • vision.py               — Capture mss + détection cartes, solde, boutons, mise et jetons
  • overlay_base.py         — Fenêtre flottante, queue thread-safe, calibration et config.toml
"""

import os
import threading
import time
import tkinter as tk

from blackjack_automation import BlackjackAutomator
from mouse_automation import is_escape_pressed
from blackjack_engine import (
    BlackjackSessionStats,
    choose_best_available_action,
    compute_bet_amount,
    recommend_action,
    recommend_split_hands,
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
from vision import BLACKJACK_DEFAULT_FRACS, BlackjackVisionDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_ZONE_SPECS = {
    'dealer': ('Croupier', '#f5c518', BLACKJACK_DEFAULT_FRACS['dealer']),
    'player': ('Joueur', '#0f9b0f', BLACKJACK_DEFAULT_FRACS['player']),
    'balance': ('Solde', '#22c55e', BLACKJACK_DEFAULT_FRACS['balance']),
    'actions': ('Boutons & Mise', '#38bdf8', BLACKJACK_DEFAULT_FRACS['actions']),
    'betting': ('Mise & Jetons', '#a855f7', BLACKJACK_DEFAULT_FRACS['betting']),
}

_UI_BUTTON_LABELS = {
    'deal': 'Distribuer',
    'hit': 'Tirer',
    'stand': 'Rester',
    'double': 'Doubler',
    'split': 'Séparer',
    'new_round': 'Rejouer',
    'insurance_no': 'Refuser',
    'insurance_yes': 'Assurer',
    'bet_spot': 'MISE',
    'undo': 'Annuler',
    'clear': 'Effacer',
}


def _format_bj_buttons(buttons: dict | None) -> str:
    """Formate les boutons Blackjack actifs sous forme compacte."""
    if not buttons:
        return "-"
    active = [str(k) for k, btn in buttons.items() if isinstance(btn, dict) and btn.get('enabled')]
    return ",".join(active) if active else "-"


def log_detection(
    log_file: str,
    dealer: list[str],
    player: list[str],
    conf: float,
    action: str,
    evs: dict[str, float],
    hand_idx: int | None = None,
    phase: str = "",
    balance: int | None = None,
    current_bet: int | None = None,
    target_bet: int | None = None,
    buttons_summary: str = "",
    session_pnl: int | None = None,
    max_lines: int = 5000,
) -> None:
    """Journalise chaque main détectée et la décision dans detections.log."""
    ev_str = " ".join(f"{k}={v:+.3f}" for k, v in evs.items())
    extras: list[str] = []
    if hand_idx is not None:
        extras.append(f"hand=#{hand_idx}")
    if phase:
        extras.append(f"phase={phase}")
    if balance is not None:
        extras.append(f"bal={balance}")
    if current_bet is not None:
        extras.append(f"bet={current_bet}")
    if target_bet is not None:
        extras.append(f"target={target_bet}")
    if len(evs) >= 2:
        sorted_evs = sorted(evs.values(), reverse=True)
        extras.append(f"ev_gap={sorted_evs[0] - sorted_evs[1]:+.3f}")
    if buttons_summary:
        extras.append(f"btns={buttons_summary}")
    if session_pnl is not None:
        extras.append(f"session={session_pnl:+d}")
    extra_part = (" | " + " | ".join(extras)) if extras else ""
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | D={','.join(dealer)} | "
        f"P={','.join(player)} | conf={conf:.2f} | action={action.upper()} | {ev_str}{extra_part}\n"
    )
    append_log(log_file, line, max_lines=max_lines)


def log_split_detection(
    log_file: str,
    dealer: list[str],
    split_results: list[dict],
    conf: float,
    balance: int | None = None,
    current_bet: int | None = None,
    max_lines: int = 5000,
) -> None:
    """Journalise une situation de split multi-mains dans detections.log."""
    hands_str = " | ".join(
        f"M{idx + 1}={','.join(r['cards'])}:{(r['action'] or '?').upper()}"
        for idx, r in enumerate(split_results)
    )
    extras: list[str] = []
    if balance is not None:
        extras.append(f"bal={balance}")
    if current_bet is not None:
        extras.append(f"bet={current_bet}")
    extra_part = (" | " + " | ".join(extras)) if extras else ""
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | D={','.join(dealer)} | "
        f"SPLIT | {hands_str} | conf={conf:.2f}{extra_part}\n"
    )
    append_log(log_file, line, max_lines=max_lines)


def log_automation(
    log_file: str,
    action_desc: str,
    ok: bool,
    msg: str,
    duration_s: float | None = None,
    phase: str = "",
    balance: int | None = None,
    current_bet: int | None = None,
    max_lines: int = 5000,
) -> None:
    """Journalise chaque action automatisée (mise ou clic bouton)."""
    status = "OK" if ok else "ERR"
    extras: list[str] = []
    if duration_s is not None:
        extras.append(f"dur={duration_s:.2f}s")
    if phase:
        extras.append(f"phase={phase}")
    if balance is not None:
        extras.append(f"bal={balance}")
    if current_bet is not None:
        extras.append(f"bet={current_bet}")
    extra_part = (" | " + " | ".join(extras)) if extras else ""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | AUTO | {action_desc} | {status}{extra_part} | {msg}\n"
    append_log(log_file, line, max_lines=max_lines)


def log_session_round(
    log_file: str,
    settled: dict,
    stats: BlackjackSessionStats,
    dealer_cards: list[str] | None = None,
    player_cards: list[str] | None = None,
    max_lines: int = 5000,
) -> None:
    """Journalise le résultat d'une manche clôturée et le cumul de session."""
    extras: list[str] = [f"wr={stats.win_rate:.1f}%", f"wagered={stats.total_wagered}"]
    if stats.total_wagered > 0:
        roi = (float(settled['net_pnl']) / float(stats.total_wagered)) * 100.0
        extras.append(f"roi={roi:+.1f}%")
    if dealer_cards:
        extras.append(f"D={','.join(dealer_cards)}")
    if player_cards:
        extras.append(f"P={','.join(player_cards)}")
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | STATS | hand=#{settled['hand']} | "
        f"result={settled['outcome']} | bet={settled['bet']} | delta={settled['delta']:+d} | "
        f"bankroll={settled['bankroll']} | session={settled['net_pnl']:+d} "
        f"(G:{stats.wins} P:{stats.losses} E:{stats.pushes}) | {' | '.join(extras)}\n"
    )
    append_log(log_file, line, max_lines=max_lines)


class BlackjackPopupApp(OverlayApp):
    """Application pop-up flottante pour l'analyse et l'automatisation Blackjack en temps réel."""

    def __init__(self):
        cfg = load_config()
        bj_cfg = cfg.get('blackjack', {})
        colors = cfg.get('colors', {})

        self._log_file = os.path.join(BASE_DIR, bj_cfg.get('log_file', 'detections.log'))
        self._log_max_lines = int(cfg.get('log_max_lines', 5000))
        self._zones_file = os.path.join(BASE_DIR, bj_cfg.get('capture_zones_file', 'blackjack_capture_zones.json'))
        self._hit_soft_17 = bool(bj_cfg.get('hit_soft_17', False))
        self._das = bool(bj_cfg.get('das', True))
        self._resplit = bool(bj_cfg.get('resplit', False))
        self._default_bet_percent = float(bj_cfg.get('bet_percent', 5.0))
        self._min_bet = max(1, int(bj_cfg.get('min_bet', 1)))
        self._max_bet = max(0, int(bj_cfg.get('max_bet', 0)))
        self._bet_round_step = max(1, int(bj_cfg.get('bet_round_step', 5)))
        self._bet_tolerance = max(0, int(bj_cfg.get('bet_tolerance', 2)))
        self._default_stop_loss = abs(int(bj_cfg.get('stop_loss', 0)))
        self._default_take_profit = max(0, int(bj_cfg.get('take_profit', 0)))
        self._default_auto_play = bool(bj_cfg.get('auto_play', False))
        self._click_delay_ms = max(40, int(bj_cfg.get('click_delay_ms', 140)))
        self._action_cooldown_ms = max(200, int(bj_cfg.get('action_cooldown_ms', 850)))
        self._deal_delay_ms = max(100, int(bj_cfg.get('deal_delay_ms', 300)))
        self._deal_cooldown_ms = max(500, int(bj_cfg.get('deal_cooldown_ms', 2600)))
        self._insurance_cooldown_ms = max(500, int(bj_cfg.get('insurance_cooldown_ms', 2200)))
        self._clear_wait_ms = max(500, int(bj_cfg.get('clear_wait_ms', 3000)))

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
        bj_cfg = self._config.get('blackjack', {})
        pre_click_min_ms = int(bj_cfg.get(
            'pre_click_delay_min_ms',
            bj_cfg.get('pre_click_delay_ms', self._config.get('pre_click_delay_min_ms', 2000)),
        ))
        pre_click_max_ms = max(
            pre_click_min_ms,
            int(bj_cfg.get('pre_click_delay_max_ms', self._config.get('pre_click_delay_max_ms', 5000))),
        )
        rand_move = bool(bj_cfg.get('random_mouse_move', self._config.get('random_mouse_move', True)))
        self.detector = BlackjackVisionDetector(ocr_conf_threshold=ocr_thr)
        self.zones = load_zones_from_file(self._zones_file, list(BASE_ZONE_SPECS.keys()))
        self.automator = BlackjackAutomator(
            click_delay_ms=self._click_delay_ms,
            pre_click_delay_ms=pre_click_min_ms,
            random_mouse_move=rand_move,
            pre_click_delay_max_ms=pre_click_max_ms,
        )
        self.session_stats = BlackjackSessionStats()
        self.bet_percent = tk.DoubleVar(value=self._default_bet_percent)
        self.stop_loss_var = tk.IntVar(value=self._default_stop_loss)
        self.take_profit_var = tk.IntVar(value=self._default_take_profit)

        self._auto_play = self._default_auto_play
        self._click_busy = False
        self._abort_event = threading.Event()
        self._last_ui_res: dict = {}
        self._last_acted_key = None
        self._last_click_ts: float = 0.0
        self._last_deal_click_ts: float = 0.0
        self._last_insurance_click_ts: float = 0.0
        self._wait_clear_since: float | None = None
        self._bet_attempts: int = 0
        self._last_recommended_action: str | None = None
        self._last_recommended_evs: dict[str, float] = {}
        self._last_round_dealer: list[str] = []
        self._last_round_player: list[str] = []
        self._last_target_bet: int | None = None

        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

    def _build_extra_ui(self):
        bg = self._action_colors[None]
        self.split_frame = tk.Frame(self.box, bg=bg)
        self._split_visible = False

        self.money_label = tk.Label(
            self.box,
            text="Solde: -- | Mise: -- | 5%: --",
            font=('Segoe UI', 9, 'bold'),
            fg='#fef08a',
            bg=bg,
            padx=8,
            pady=1,
        )
        self.money_label.pack(fill=tk.X)

        self.ui_status_label = tk.Label(
            self.box,
            text="Boutons: -- | Jetons: --",
            font=('Segoe UI', 8),
            fg='#cbd5e1',
            bg=bg,
            padx=8,
            pady=1,
        )
        self.ui_status_label.pack(fill=tk.X)

        self.ctrl_frame = tk.Frame(self.box, bg=bg)
        self.ctrl_frame.pack(fill=tk.X, padx=8, pady=(3, 2))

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
            padx=7,
            pady=3,
            cursor='hand2',
        )
        self.auto_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.pct_label = tk.Label(
            self.ctrl_frame,
            text="%:",
            font=('Segoe UI', 8, 'bold'),
            fg='#cbd5e1',
            bg=bg,
        )
        self.pct_label.pack(side=tk.LEFT, padx=(0, 2))

        self.pct_spin = tk.Spinbox(
            self.ctrl_frame,
            from_=1,
            to=100,
            increment=1,
            width=4,
            textvariable=self.bet_percent,
            font=('Segoe UI', 8, 'bold'),
            bg='#0f172a',
            fg='white',
            insertbackground='white',
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground='#475569',
            command=self._on_pct_changed,
        )
        self.pct_spin.pack(side=tk.LEFT, padx=(0, 6))
        self.pct_spin.bind('<Return>', lambda _e: self._on_pct_changed())
        self.pct_spin.bind('<KeyRelease>', lambda _e: self._on_pct_changed())

        pct_str = self._format_pct(self._get_safe_bet_percent())
        self.bet_btn = tk.Button(
            self.ctrl_frame,
            text=f"Miser {pct_str}%",
            command=self._manual_place_bet,
            font=('Segoe UI', 8, 'bold'),
            fg='white',
            bg='#0284c7',
            activebackground='#0369a1',
            activeforeground='white',
            bd=0,
            padx=7,
            pady=3,
            cursor='hand2',
        )
        self.bet_btn.pack(side=tk.LEFT, padx=(0, 4))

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
            padx=7,
            pady=3,
            cursor='hand2',
        )
        self.click_btn.pack(side=tk.LEFT)

        self.auto_status_label = tk.Label(
            self.box,
            text="Prêt (ESC = arrêt d'urgence)",
            font=('Segoe UI', 8, 'italic'),
            fg='#94a3b8',
            bg=bg,
            padx=8,
            pady=2,
        )
        self.auto_status_label.pack(fill=tk.X)

        self.limits_frame = tk.Frame(self.box, bg=bg)
        self.limits_frame.pack(fill=tk.X, padx=8, pady=(0, 2))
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
        self.session_frame.pack(fill=tk.X, padx=8, pady=(0, 3))

        self.session_label = tk.Label(
            self.session_frame,
            text="Session: 0M | \u0394 +0",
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
        return super()._all_drag_widgets() + [
            self.split_frame,
            self.money_label,
            self.ui_status_label,
            self.ctrl_frame,
            self.pct_label,
            self.auto_status_label,
            self.limits_frame,
            self._sl_lbl,
            self._tp_lbl,
            self._lim_hint_lbl,
            self.session_frame,
            self.session_label,
        ]

    def _bind_drag_recursive(self, widget):
        widget.bind('<ButtonPress-1>', self._start_drag)
        widget.bind('<B1-Motion>', self._on_drag)
        for child in widget.winfo_children():
            self._bind_drag_recursive(child)

    def _set_action_display(self, text: str, action_key: str | None = None):
        super()._set_action_display(text, action_key)
        if not self.root.winfo_exists():
            return
        bg = self._action_colors.get(action_key, self._action_colors.get('default', '#1e293b'))
        for widget in (
            self.money_label,
            self.ui_status_label,
            self.ctrl_frame,
            self.pct_label,
            self.auto_status_label,
            self.limits_frame,
            self._sl_lbl,
            self._tp_lbl,
            self._lim_hint_lbl,
            self.session_frame,
            self.session_label,
        ):
            widget.config(bg=bg)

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
        self._last_recommended_action = None
        self._last_recommended_evs = {}
        self._last_acted_key = None

    @staticmethod
    def _format_pct(pct: float) -> str:
        return f"{int(pct)}" if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}"

    def _get_safe_bet_percent(self) -> float:
        try:
            val = float(self.bet_percent.get())
            return max(0.5, min(100.0, val))
        except (tk.TclError, ValueError):
            return self._default_bet_percent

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
        pnl = self.session_stats.net_pnl if self.session_stats.start_bankroll is not None else None
        sl, tp = self._get_safe_limits()
        msg = check_session_limits(pnl, sl, tp)
        if msg is not None:
            self._set_auto_play(False, msg)
            log_automation(self._log_file, "Limite session", True, msg)
            return True
        return False

    def _on_pct_changed(self):
        pct = self._get_safe_bet_percent()
        if self.root.winfo_exists():
            self.bet_btn.config(text=f"Miser {self._format_pct(pct)}%")
            if self._last_ui_res:
                self._update_ui_summaries(self._last_ui_res)

    def _set_auto_play(self, enabled: bool, status_msg: str | None = None):
        self._auto_play = bool(enabled)
        if not self._auto_play:
            self._abort_event.set()
        else:
            self._abort_event.clear()
            self._bet_attempts = 0
            self._last_acted_key = None
        if self.root.winfo_exists():
            self.auto_btn.config(
                text="Auto: ON (ESC)" if self._auto_play else "Auto: OFF",
                bg='#15803d' if self._auto_play else '#475569',
                activebackground='#166534' if self._auto_play else '#334155',
            )
            if status_msg is not None:
                fg = '#fca5a5' if ('Arrêt' in status_msg or 'Échec' in status_msg) else '#cbd5e1'
                self.auto_status_label.config(text=status_msg, fg=fg)

    def _toggle_auto_play(self):
        new_state = not self._auto_play
        msg = "Mode Auto activé (ESC pour stopper)" if new_state else "Mode Auto désactivé"
        self._set_auto_play(new_state, status_msg=msg)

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

    def _run_click_async(self, fn, action_desc: str):
        if self._click_busy:
            return
        self._click_busy = True
        self._abort_event.clear()
        res = self._last_ui_res or {}
        money = res.get('money', {})
        phase = str(res.get('phase', '') or '')
        bal = money.get('balance', {}).get('amount')
        bet = money.get('current_bet', {}).get('amount')
        t0 = time.monotonic()
        if self.root.winfo_exists():
            self.auto_status_label.config(text=f"Action : {action_desc}...", fg='#fef08a')

        def _worker():
            ok = False
            msg = ""
            try:
                ok, msg = fn()
            except Exception as exc:
                ok, msg = False, f"Erreur : {exc}"
            duration_s = time.monotonic() - t0
            self._result_queue.put(('click_done', (ok, msg, action_desc, duration_s, phase, bal, bet)))

        threading.Thread(target=_worker, daemon=True).start()

    def _drain_result_queue(self):
        if self._auto_play and is_escape_pressed():
            self._set_auto_play(False, "Arrêt d'urgence (ESC)")
        super()._drain_result_queue()

    def _reset_session_stats(self):
        money = self._last_ui_res.get('money', {}) if self._last_ui_res else {}
        bal = money.get('balance', {}).get('amount')
        cur_bet = money.get('current_bet', {}).get('amount')
        bankroll = (int(bal) + max(0, int(cur_bet or 0))) if bal is not None else None
        self.session_stats.reset(bankroll)
        if self.root.winfo_exists():
            self.session_label.config(text=self.session_stats.format_summary())

    def _handle_extra_result(self, kind: str, payload):
        if kind != 'click_done':
            return
        if len(payload) >= 7:
            ok, msg, action_desc, duration_s, phase, bal, bet = payload[:7]
        else:
            ok, msg, action_desc = payload
            duration_s, phase, bal, bet = None, "", None, None
        self._click_busy = False
        now = time.monotonic()
        self._last_click_ts = now
        if ok and 'Distribuer' in action_desc:
            self._last_deal_click_ts = now
        elif ok and 'assurance' in action_desc.lower():
            self._last_insurance_click_ts = now
        log_automation(
            self._log_file,
            action_desc,
            ok,
            msg,
            duration_s=duration_s,
            phase=phase,
            balance=bal,
            current_bet=bet,
            max_lines=getattr(self, '_log_max_lines', 5000),
        )
        if self.detector is not None:
            self.detector.reset_cache()

        if self.root.winfo_exists():
            if not ok and ('Arrêt' in msg or 'ESC' in msg):
                self._set_auto_play(False, msg)
            else:
                fg = '#86efac' if ok else '#fca5a5'
                self.auto_status_label.config(text=msg, fg=fg)

    @staticmethod
    def _is_bet_editable(buttons: dict) -> bool:
        """Indique si la mise affichée correspond à des jetons actifs sur le tapis (Effacer/Annuler)."""
        return bool(buttons.get('clear', {}).get('enabled') or buttons.get('undo', {}).get('enabled'))

    def _manual_place_bet(self):
        res = self._last_ui_res
        if not res:
            self.auto_status_label.config(text="Aucune capture analysée", fg='#fca5a5')
            return
        money = res.get('money', {})
        bal = money.get('balance', {}).get('amount')
        cur_bet = money.get('current_bet', {}).get('amount') or 0
        gain = money.get('gain', {}).get('amount')
        phase = res.get('phase', 'unknown')
        buttons = res.get('buttons', {})
        bet_editable = self._is_bet_editable(buttons)
        effective_cur_bet = cur_bet if (phase != 'betting' or bet_editable) else 0
        bet_deducted = bool(
            effective_cur_bet > 0
            and (phase in ('playing', 'insurance') or (bet_editable and gain is None))
        )
        pct = self._get_safe_bet_percent()
        target = compute_bet_amount(
            bal,
            pct,
            effective_cur_bet if bet_deducted else 0,
            self._min_bet,
            self._max_bet or None,
            round_step=self._bet_round_step,
        )
        if target <= 0:
            self.auto_status_label.config(text="Solde non détecté ou insuffisant", fg='#fca5a5')
            return

        chips = res.get('chips', {})
        excluded = self._get_own_window_rects()
        deal_btn = buttons.get('deal')
        if deal_btn and deal_btn.get('center'):
            self._run_click_async(
                lambda b=effective_cur_bet, t=target: self.automator.place_bet_and_deal(
                    target_bet=t,
                    current_bet=b,
                    chips=chips,
                    bet_spot=buttons.get('bet_spot'),
                    deal_btn=deal_btn,
                    clear_btn=buttons.get('clear'),
                    deal_delay_ms=self._deal_delay_ms,
                    excluded_rects=excluded,
                    abort_event=self._abort_event,
                ),
                f"Mise {self._format_pct(pct)}% ({target}) + Distribuer",
            )
        else:
            self._run_click_async(
                lambda b=effective_cur_bet, t=target: self.automator.place_bet(
                    target_bet=t,
                    current_bet=b,
                    chips=chips,
                    bet_spot=buttons.get('bet_spot'),
                    clear_btn=buttons.get('clear'),
                    excluded_rects=excluded,
                    abort_event=self._abort_event,
                ),
                f"Mise {self._format_pct(pct)}% ({target})",
            )

    def _manual_click_action(self):
        res = self._last_ui_res
        if not res:
            self.auto_status_label.config(text="Aucune capture analysée", fg='#fca5a5')
            return
        buttons = res.get('buttons', {})
        phase = res.get('phase', 'unknown')
        excluded = self._get_own_window_rects()

        target_key = None
        if phase == 'insurance' and buttons.get('insurance_no', {}).get('enabled'):
            target_key = 'insurance_no'
        elif phase in ('playing', 'unknown') and self._last_recommended_action:
            enabled_actions = {
                k for k in ('hit', 'stand', 'double', 'split')
                if buttons.get(k, {}).get('enabled')
            }
            target_key = choose_best_available_action(
                self._last_recommended_action,
                self._last_recommended_evs,
                enabled_actions,
            )
        elif phase == 'betting' and buttons.get('deal', {}).get('enabled'):
            target_key = 'deal'
        elif phase == 'round_over' and buttons.get('new_round', {}).get('enabled'):
            target_key = 'new_round'

        if not target_key or target_key not in buttons:
            self.auto_status_label.config(text="Aucun bouton d'action prêt", fg='#fca5a5')
            return

        btn_info = buttons[target_key]
        self._run_click_async(
            lambda: self.automator.click_button(
                btn_info,
                excluded_rects=excluded,
                abort_event=self._abort_event,
            ),
            f"Clic {btn_info.get('label', target_key)}",
        )

    def _update_ui_summaries(self, res: dict):
        if not self.root.winfo_exists():
            return
        money = res.get('money', {})
        bal = money.get('balance', {}).get('amount')
        cur_bet = money.get('current_bet', {}).get('amount')
        gain = money.get('gain', {}).get('amount')
        phase = res.get('phase', 'unknown')
        buttons = res.get('buttons', {})
        bet_deducted = bool(
            cur_bet
            and (
                phase in ('playing', 'insurance')
                or (phase == 'betting' and self._is_bet_editable(buttons) and gain is None)
            )
        )
        pct = self._get_safe_bet_percent()
        target = compute_bet_amount(
            bal,
            pct,
            cur_bet if bet_deducted else 0,
            self._min_bet,
            self._max_bet or None,
            round_step=self._bet_round_step,
        )

        bal_s = str(bal) if bal is not None else "--"
        bet_s = str(cur_bet) if cur_bet is not None else "--"
        tgt_s = str(target) if target > 0 else "--"
        pct_s = self._format_pct(pct)
        money_text = f"Solde: {bal_s} | Mise: {bet_s} | {pct_s}%: {tgt_s}"
        if gain is not None:
            money_text += f" | Gain: {gain}"
        self.money_label.config(text=money_text)

        chips = res.get('chips', {})
        order = ('deal', 'hit', 'stand', 'double', 'split', 'new_round', 'insurance_no', 'bet_spot', 'undo', 'clear')
        btn_parts = []
        for key in order:
            if key in buttons:
                mark = "\u2713" if buttons[key].get('enabled', True) else "\u2717"
                btn_parts.append(f"{_UI_BUTTON_LABELS.get(key, key)} {mark}")
        btn_str = " · ".join(btn_parts[:5]) if btn_parts else "--"
        self.ui_status_label.config(text=f"{btn_str} | {len(chips)} jetons")

    def _maybe_run_auto_play(self, res: dict, state):
        if not self._auto_play or self._click_busy or not self._auto_running:
            return
        if is_escape_pressed():
            self._set_auto_play(False, "Arrêt d'urgence (ESC)")
            return
        now = time.monotonic()
        if (now - self._last_click_ts) * 1000.0 < self._action_cooldown_ms:
            return

        phase = res.get('phase', 'unknown')
        if phase in ('betting', 'round_over') and self._enforce_session_limits():
            return
        buttons = res.get('buttons', {})
        chips = res.get('chips', {})
        money = res.get('money', {})
        excluded = self._get_own_window_rects()

        if phase == 'betting':
            if (now - self._last_deal_click_ts) * 1000.0 < self._deal_cooldown_ms:
                return
            bal = money.get('balance', {}).get('amount')
            cur_bet = money.get('current_bet', {}).get('amount')
            if bal is None or cur_bet is None:
                return
            gain = money.get('gain', {}).get('amount')
            clear_btn = buttons.get('clear')
            clear_ready = bool(clear_btn and clear_btn.get('center') and clear_btn.get('enabled'))
            bet_editable = self._is_bet_editable(buttons)
            pct = self._get_safe_bet_percent()

            if cur_bet > 0 and not bet_editable:
                if self._wait_clear_since is None:
                    self._wait_clear_since = now
                if (now - self._wait_clear_since) * 1000.0 < min(self._clear_wait_ms, 1800):
                    if self.root.winfo_exists():
                        self.auto_status_label.config(text="Attente fin de manche...", fg='#fef08a')
                    return
                effective_cur_bet = 0
                self._wait_clear_since = None
                target = compute_bet_amount(
                    bal, pct, 0, self._min_bet, self._max_bet or None, round_step=self._bet_round_step
                )
            else:
                effective_cur_bet = cur_bet
                bet_deducted = bool(effective_cur_bet > 0 and bet_editable and gain is None)
                target = compute_bet_amount(
                    bal,
                    pct,
                    effective_cur_bet if bet_deducted else 0,
                    self._min_bet,
                    self._max_bet or None,
                    round_step=self._bet_round_step,
                )
                if effective_cur_bet > target and not clear_ready:
                    if self._wait_clear_since is None:
                        self._wait_clear_since = now
                    if (now - self._wait_clear_since) * 1000.0 < self._clear_wait_ms:
                        if self.root.winfo_exists():
                            self.auto_status_label.config(text="Attente fin de manche...", fg='#fef08a')
                        return
                self._wait_clear_since = None

            if target <= 0:
                return
            bet_close_enough = (
                effective_cur_bet == target
                or (
                    effective_cur_bet > 0
                    and self._bet_tolerance > 0
                    and abs(effective_cur_bet - target) <= self._bet_tolerance
                )
            )
            if bet_close_enough:
                self._wait_clear_since = None
                deal_btn = buttons.get('deal')
                if deal_btn and deal_btn.get('enabled'):
                    self._bet_attempts = 0
                    self._last_deal_click_ts = now
                    self._run_click_async(
                        lambda: self.automator.click_button(
                            deal_btn,
                            excluded_rects=excluded,
                            abort_event=self._abort_event,
                            wait_ms=self._deal_delay_ms,
                        ),
                        f"Auto Distribuer (mise={effective_cur_bet})",
                    )
                return

            if self._bet_attempts < 3:
                self._bet_attempts += 1
                self._last_deal_click_ts = now
                self._run_click_async(
                    lambda b=effective_cur_bet, t=target: self.automator.place_bet_and_deal(
                        target_bet=t,
                        current_bet=b,
                        chips=chips,
                        bet_spot=buttons.get('bet_spot'),
                        deal_btn=buttons.get('deal'),
                        clear_btn=clear_btn,
                        deal_delay_ms=self._deal_delay_ms,
                        excluded_rects=excluded,
                        abort_event=self._abort_event,
                    ),
                    f"Auto Mise {self._format_pct(pct)}% ({target}) + Distribuer",
                )
            else:
                self._set_auto_play(False, "Échec vérification mise (Auto stoppé)")
            return

        if phase == 'insurance':
            if (now - self._last_insurance_click_ts) * 1000.0 < self._insurance_cooldown_ms:
                return
            ins_no = buttons.get('insurance_no')
            if ins_no and ins_no.get('enabled'):
                self._last_insurance_click_ts = now
                self._run_click_async(
                    lambda: self.automator.click_button(
                        ins_no,
                        excluded_rects=excluded,
                        abort_event=self._abort_event,
                    ),
                    "Auto Refuser assurance",
                )
            return

        if phase == 'playing':
            self._bet_attempts = 0
            self._last_deal_click_ts = 0.0
            self._wait_clear_since = None
            if state is None or self._last_recommended_action is None:
                return
            enabled_actions = {
                k for k in ('hit', 'stand', 'double', 'split')
                if buttons.get(k, {}).get('enabled')
            }
            chosen = choose_best_available_action(
                self._last_recommended_action,
                self._last_recommended_evs,
                enabled_actions,
            )
            if chosen and (state, chosen) != self._last_acted_key:
                self._last_acted_key = (state, chosen)
                btn_info = buttons[chosen]
                self._run_click_async(
                    lambda: self.automator.click_button(
                        btn_info,
                        excluded_rects=excluded,
                        abort_event=self._abort_event,
                    ),
                    f"Auto {btn_info.get('label', chosen)}",
                )
            return

        if phase == 'round_over':
            new_btn = buttons.get('new_round')
            if new_btn and new_btn.get('enabled'):
                self._bet_attempts = 0
                self._run_click_async(
                    lambda: self.automator.click_button(
                        new_btn,
                        excluded_rects=excluded,
                        abort_event=self._abort_event,
                    ),
                    "Auto Nouvelle manche",
                )

    def _handle_detection_result(self, res, err=None):
        self._auto_scan_busy = False
        if not self.root.winfo_exists() or err is not None or not res:
            return

        self._last_ui_res = res
        self._update_ui_summaries(res)

        dealer = res.get('dealer', [])
        player_hands = res.get('player_hands')
        if player_hands is None:
            player = res.get('player', [])
            player_hands = [player] if player else []
        active_hand_idx = res.get('active_hand_idx')

        has_playable_hand = any(len(h) >= 2 for h in player_hands)
        phase = res.get('phase', 'unknown')
        buttons = res.get('buttons', {})
        money = res.get('money', {})
        bal = money.get('balance', {}).get('amount')
        cur_bet = money.get('current_bet', {}).get('amount')
        gain = money.get('gain', {}).get('amount')
        bet_editable = self._is_bet_editable(buttons)
        bet_ready = bool(cur_bet == 0 or bet_editable)
        settled = self.session_stats.update(
            phase=phase,
            balance=bal,
            current_bet=cur_bet,
            now=time.monotonic(),
            bet_ready=bet_ready,
            gain=gain,
        )
        if self.root.winfo_exists():
            self.session_label.config(text=self.session_stats.format_summary())
        if settled is not None:
            log_session_round(
                self._log_file,
                settled,
                self.session_stats,
                dealer_cards=self._last_round_dealer or None,
                player_cards=self._last_round_player or None,
                max_lines=getattr(self, '_log_max_lines', 5000),
            )
            self._last_round_dealer = []
            self._last_round_player = []

        if phase in ('betting', 'round_over'):
            self._incomplete_count = 0
            self._reset_detection_state()
            if phase == 'betting' and ('deal' in buttons or 'bet_spot' in buttons):
                eff_bet = (cur_bet or 0) if (cur_bet and bet_editable and gain is None) else 0
                target = compute_bet_amount(
                    bal,
                    self._get_safe_bet_percent(),
                    eff_bet,
                    self._min_bet,
                    self._max_bet or None,
                    round_step=self._bet_round_step,
                )
                self._last_target_bet = target
                disp_close = bool(
                    target > 0
                    and cur_bet
                    and bet_editable
                    and (
                        cur_bet == target
                        or (self._bet_tolerance > 0 and abs(cur_bet - target) <= self._bet_tolerance)
                    )
                )
                if disp_close and 'deal' in buttons:
                    self._set_single_display("DISTRIBUER", 'stand')
                else:
                    self._set_single_display("MISER", None)
            else:
                self._set_single_display("--", None)
            self._maybe_run_auto_play(res, None)
            return

        if len(dealer) < 1 or not player_hands or not has_playable_hand:
            self._incomplete_count += 1
            if self._incomplete_count >= 3:
                self._reset_detection_state()
                self._set_single_display("--", None)
            self._maybe_run_auto_play(res, None)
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
            self._last_acted_key = None
            self._last_round_dealer = list(dealer)
            if len(player_hands) == 1:
                self._last_round_player = list(player_hands[0])
                player = player_hands[0]
                action, evs = recommend_action(
                    player,
                    dealer,
                    hit_soft_17=self._hit_soft_17,
                    das=self._das,
                )
                self._last_recommended_action = action
                self._last_recommended_evs = dict(evs)
                if action is None:
                    self._set_single_display("--", None)
                else:
                    self._set_single_display(action.upper(), action)
                    if evs:
                        log_detection(
                            self._log_file,
                            dealer,
                            player,
                            conf,
                            action,
                            evs,
                            hand_idx=self.session_stats.hands + 1,
                            phase=phase,
                            balance=bal,
                            current_bet=cur_bet,
                            target_bet=self._last_target_bet,
                            buttons_summary=_format_bj_buttons(buttons),
                            session_pnl=self.session_stats.net_pnl,
                            max_lines=getattr(self, '_log_max_lines', 5000),
                        )
            else:
                self._last_round_player = [c for h in player_hands for c in h]
                split_results = recommend_split_hands(
                    player_hands,
                    dealer,
                    hit_soft_17=self._hit_soft_17,
                    das=self._das,
                    allow_resplit=self._resplit,
                )
                if active_hand_idx is not None and 0 <= active_hand_idx < len(split_results):
                    self._last_recommended_action = split_results[active_hand_idx]['action']
                    self._last_recommended_evs = dict(split_results[active_hand_idx]['evs'])
                elif split_results:
                    self._last_recommended_action = split_results[0]['action']
                    self._last_recommended_evs = dict(split_results[0]['evs'])
                else:
                    self._last_recommended_action = None
                    self._last_recommended_evs = {}
                self._set_split_display(split_results, active_hand_idx)
                log_split_detection(
                    self._log_file,
                    dealer,
                    split_results,
                    conf,
                    balance=bal,
                    current_bet=cur_bet,
                    max_lines=getattr(self, '_log_max_lines', 5000),
                )

        if self._pending_count >= required_count:
            self._maybe_run_auto_play(res, state)


if __name__ == '__main__':
    BlackjackPopupApp().run()
