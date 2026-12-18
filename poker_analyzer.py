"""
poker_analyzer.py — Pop-up flottante Texas Hold'em avec auto-analyse continue de l'écran.

Utilise :
  • poker_engine.py — Simulation Monte Carlo NumPy vectorisée, analyse tapis/SPR, stratégie prudente
  • vision.py       — Capture mss, OpenCV, Template Matching enseignes, détection pot et tapis
  • overlay_base.py — Fenêtre flottante, file thread-safe, calibration et config.toml
"""

import os
import threading
import time
import tkinter as tk

from mouse_automation import is_escape_pressed
from overlay_base import (
    OverlayApp,
    append_log,
    build_zone_specs,
    check_session_limits,
    load_config,
    load_zones_from_file,
    save_zones_to_file,
)
from poker_automation import PokerAutomator
from poker_engine import (
    PokerSessionStats,
    _normalize_visible_cards,
    analyze_stacks,
    evaluate_best_hand,
    recommend_poker_action,
    recommend_poker_decision,
    simulate_holdem,
)
from vision import POKER_DEFAULT_FRACS, PokerVisionDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_ZONE_SPECS = {
    'player': ('Joueur (2 cartes)', '#0f9b0f', POKER_DEFAULT_FRACS['player']),
    'board': ('Tableau (5 cartes)', '#f5c518', POKER_DEFAULT_FRACS['board']),
    'opponents': ('Table Adversaires', '#e94560', POKER_DEFAULT_FRACS['opponents']),
    'pot': ('Pot', '#22c55e', POKER_DEFAULT_FRACS['pot']),
    'actions': ('Boutons Action', '#38bdf8', POKER_DEFAULT_FRACS['actions']),
    'player_stack': ('Tapis Joueur', '#a855f7', POKER_DEFAULT_FRACS['player_stack']),
    'opponent_stacks': ('Tapis Adv.', '#f97316', POKER_DEFAULT_FRACS['opponent_stacks']),
}

_POKER_BTN_LABELS = {
    'fold': 'Coucher',
    'check': 'Parole',
    'call': 'Suivre',
    'all_in_call': 'Tapis',
    'raise': 'Relancer',
    'replay': 'Rejouer',
    'size_min': 'Min',
    'size_half': '1/2',
    'size_pot': 'Pot',
    'size_max': 'Max',
}


def _street_label(board_len: int) -> str:
    """Retourne le nom lisible de la street Poker."""
    if board_len < 3:
        return "PREFLOP"
    if board_len == 3:
        return "FLOP"
    if board_len == 4:
        return "TURN"
    return "RIVER"


def _format_poker_buttons(buttons: dict | None) -> str:
    """Formate les boutons Poker actifs sous forme compacte."""
    if not buttons:
        return "-"
    short_names = {
        'fold': 'fold',
        'check': 'check',
        'call': 'call',
        'all_in_call': 'allin_call',
        'raise': 'raise',
        'replay': 'replay',
        'size_min': 'min',
        'size_half': 'half',
        'size_pot': 'pot',
        'size_max': 'max',
    }
    parts: list[str] = []
    for key, btn in buttons.items():
        if not isinstance(btn, dict) or not btn.get('enabled'):
            continue
        name = short_names.get(key, str(key))
        amt = btn.get('amount')
        if amt is not None:
            parts.append(f"{name}={amt}")
        else:
            parts.append(name)
    return ",".join(parts) if parts else "-"


def log_automation(
    log_file: str,
    action_desc: str,
    ok: bool,
    msg: str,
    duration_s: float | None = None,
    context: str = "",
    profit: int | None = None,
    stale_note: str = "",
    max_lines: int = 5000,
) -> None:
    """Journalise chaque clic Poker automatisé dans detections.log."""
    status = "OK" if ok else "ERR"
    extras: list[str] = []
    if duration_s is not None:
        extras.append(f"dur={duration_s:.2f}s")
    if context:
        extras.append(f"ctx={context}")
    if profit is not None:
        extras.append(f"profit={profit:+d}")
    if stale_note:
        extras.append(stale_note)
    extra_txt = (" | " + " | ".join(extras)) if extras else ""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | PK_AUTO | {action_desc} | {status}{extra_txt} | {msg}\n"
    append_log(log_file, line, max_lines=max_lines)


def log_game_over(
    log_file: str,
    game_idx: int,
    stats: PokerSessionStats,
    session_profit: int | None = None,
    game_delta: int | None = None,
    outcome: str = "END",
    last_p_stack: int | None = None,
    last_opp_stacks: list[int] | None = None,
    max_lines: int = 5000,
) -> None:
    """Journalise la fin d'une partie Poker (Spin & Go) avec bilan et statistiques."""
    prof_s = f"{session_profit:+d}" if session_profit is not None else "-"
    delta_s = f"{game_delta:+d}" if game_delta is not None else "-"
    ps_s = str(last_p_stack) if last_p_stack is not None else "-"
    os_s = ",".join(str(s) for s in (last_opp_stacks or [])) or "-"
    f_cnt = stats.actions_count.get('FOLD', 0)
    c_cnt = stats.actions_count.get('CHECK', 0) + stats.actions_count.get('CALL', 0)
    r_cnt = stats.actions_count.get('RAISE', 0) + stats.actions_count.get('RAISE FORT', 0)
    ai_cnt = stats.actions_count.get('ALL-IN', 0)
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | PK_GAME_OVER | game=#{game_idx} | "
        f"outcome={outcome} | hands={stats.hands} | profit={prof_s} | game_delta={delta_s} | "
        f"p_stack={ps_s} | opp_stacks={os_s} | F:{f_cnt} C:{c_cnt} R:{r_cnt} AI:{ai_cnt}\n"
    )
    append_log(log_file, line, max_lines=max_lines)


def log_detection(
    log_file: str,
    player_cards: list[tuple[str, str]],
    board_cards: list[tuple[str, str]],
    num_opponents: int,
    conf: float,
    action: str,
    wr: float,
    pot: int | None = None,
    to_call: int | None = None,
    can_check: bool | None = None,
    player_stack: int | None = None,
    opponent_stacks: list[int] | None = None,
    spr: float | None = None,
    effective_wr: float | None = None,
    prior_aggression: int = 0,
    game_idx: int | None = None,
    hand_idx: int | None = None,
    is_my_turn: bool | None = None,
    hand_desc: str = "",
    pot_odds: float | None = None,
    eff_stack: int | None = None,
    bet_to_pot: float | None = None,
    recommended_preset: str | None = None,
    short_stack_push: bool = False,
    flags: list[str] | None = None,
    buttons_summary: str = "",
    session_profit: int | None = None,
    reason: str = "",
    max_lines: int = 5000,
) -> None:
    """Journalise chaque main stabilisée dans detections.log avec contexte détaillé."""
    p_str = ",".join(f"{r}{s}" for r, s in player_cards)
    b_str = ",".join(f"{r}{s}" for r, s in board_cards) or "-"
    pot_str = str(pot) if pot is not None else "-"
    call_str = "check" if can_check else (str(to_call) if to_call is not None else "-")
    ps_str = str(player_stack) if player_stack is not None else "-"
    os_str = ",".join(str(s) for s in (opponent_stacks or [])) or "-"
    spr_str = f"{spr:.1f}" if spr is not None else "-"
    eff_part = f" | eff={effective_wr:.1f}%" if effective_wr is not None else ""
    extras: list[str] = []
    if game_idx is not None:
        extras.append(f"game=#{game_idx}")
    if hand_idx is not None:
        extras.append(f"hand=#{hand_idx}")
    extras.append(f"street={_street_label(len(board_cards))}")
    if is_my_turn is not None:
        extras.append(f"turn={'YES' if is_my_turn else 'WAIT'}")
    if hand_desc:
        extras.append(f"desc={hand_desc}")
    if pot_odds is not None:
        extras.append(f"odds={pot_odds:.1f}%")
    if eff_stack is not None:
        extras.append(f"eff_s={eff_stack}")
    if bet_to_pot is not None:
        extras.append(f"btp={bet_to_pot:.2f}")
    if recommended_preset:
        extras.append(f"preset={recommended_preset}")
    if short_stack_push:
        extras.append("push=1")
    if flags:
        extras.append(f"flags={','.join(flags)}")
    if buttons_summary:
        extras.append(f"btns={buttons_summary}")
    if session_profit is not None:
        extras.append(f"profit={session_profit:+d}")
    if reason:
        extras.append(f"note={reason}")
    extra_part = (" | " + " | ".join(extras)) if extras else ""
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | P={p_str} | B={b_str} | "
        f"opp={num_opponents} | pot={pot_str} | call={call_str} | "
        f"p_stack={ps_str} | opp_stacks={os_str} | spr={spr_str} | "
        f"conf={conf:.2f} | action={action} | wr={wr:.1f}%{eff_part} | agg={prior_aggression}"
        f"{extra_part}\n"
    )
    append_log(log_file, line, max_lines=max_lines)


class PokerPopupApp(OverlayApp):
    """Application pop-up flottante pour l'analyse Texas Hold'em en temps réel."""

    ACTION_DISPLAY = {
        'ALL-IN': ("TAPIS (ALL-IN)", "Main monstrueuse / pot engagé"),
        'RAISE FORT': ("MISE FORTE", "Mise : 2/3 – 3/4 Pot (très forte valeur)"),
        'RAISE': ("RELANCER", "Mise : 1/3 – 1/2 Pot (bonne valeur)"),
        'CALL': ("SUIVRE", "Suivre / contrôle de pot"),
        'CHECK': ("PAROLE", "Check gratuit — aucun risque"),
        'FOLD': ("SE COUCHER", "Trop risqué / main trop faible"),
        'REJOUER': ("REJOUER", "Partie terminée — relance"),
        None: ("--", ""),
    }

    def __init__(self):
        cfg = load_config()
        pk_cfg = cfg.get('poker', {})
        colors = cfg.get('colors', {})

        self._log_file = os.path.join(BASE_DIR, pk_cfg.get('log_file', 'detections.log'))
        self._log_max_lines = int(cfg.get('log_max_lines', 5000))
        self._zones_file = os.path.join(BASE_DIR, pk_cfg.get('capture_zones_file', 'poker_capture_zones.json'))
        self._n_sims = int(pk_cfg.get('n_sims', 2500))
        self._strategy_cfg = {
            'risk_profile': pk_cfg.get('risk_profile', 'prudent'),
            'allow_all_in': bool(pk_cfg.get('allow_all_in', False)),
            'all_in_min_equity': pk_cfg.get('all_in_min_equity', 88.0),
            'all_in_max_spr': pk_cfg.get('all_in_max_spr', 1.8),
            'short_stack_push_fold': bool(pk_cfg.get('short_stack_push_fold', True)),
            'short_stack_push_bb': float(pk_cfg.get('short_stack_push_bb', 7.0)),
        }
        self._default_auto_play = bool(pk_cfg.get('auto_play', False))
        self._default_stop_loss = abs(int(pk_cfg.get('stop_loss', 0)))
        self._default_take_profit = max(0, int(pk_cfg.get('take_profit', 0)))
        self._click_delay_ms = max(40, int(pk_cfg.get('click_delay_ms', 150)))
        self._preset_delay_ms = max(40, int(pk_cfg.get('preset_delay_ms', 180)))
        self._action_cooldown_ms = max(300, int(pk_cfg.get('action_cooldown_ms', 1200)))
        self._replay_cooldown_ms = max(1000, int(pk_cfg.get('replay_cooldown_ms', 3500)))

        action_colors = {
            'ALL-IN': colors.get('all_in', '#9333ea'),
            'RAISE FORT': colors.get('raise_fort', '#15803d'),
            'RAISE': colors.get('raise', '#b45309'),
            'CALL': colors.get('call', '#1d4ed8'),
            'CHECK': colors.get('check', '#0f766e'),
            'FOLD': colors.get('fold', '#991b1b'),
            'REJOUER': colors.get('raise_fort', '#15803d'),
            None: colors.get('default', '#1e293b'),
            'default': colors.get('default', '#1e293b'),
        }
        zone_specs = build_zone_specs(BASE_ZONE_SPECS, cfg.get('zones', {}).get('poker'))

        super().__init__(
            config=cfg,
            zone_specs=zone_specs,
            action_colors=action_colors,
            title="Poker Analyzer",
            window_size=(1100, 720),
            app_section='poker',
        )

    def _init_vars(self):
        pk_cfg = self._config.get('poker', {})
        default_opp = max(1, min(8, int(pk_cfg.get('num_opponents', 1))))
        self.num_opponents = tk.IntVar(value=default_opp)
        self.auto_opponents = tk.BooleanVar(value=True)
        self.stop_loss_var = tk.IntVar(value=self._default_stop_loss)
        self.take_profit_var = tk.IntVar(value=self._default_take_profit)

        ocr_thr = float(self._config.get('ocr_confidence_threshold', 0.45))
        suit_thr = float(self._config.get('suit_match_threshold', 0.38))
        self.detector = PokerVisionDetector(
            ocr_conf_threshold=ocr_thr,
            suit_match_threshold=suit_thr,
        )
        self.zones = load_zones_from_file(self._zones_file, list(BASE_ZONE_SPECS.keys()))
        pre_click_min_ms = int(pk_cfg.get(
            'pre_click_delay_min_ms',
            pk_cfg.get('pre_click_delay_ms', self._config.get('pre_click_delay_min_ms', 2000)),
        ))
        pre_click_max_ms = max(
            pre_click_min_ms,
            int(pk_cfg.get('pre_click_delay_max_ms', self._config.get('pre_click_delay_max_ms', 5000))),
        )
        rand_move = bool(pk_cfg.get('random_mouse_move', self._config.get('random_mouse_move', True)))
        self.automator = PokerAutomator(
            click_delay_ms=self._click_delay_ms,
            preset_delay_ms=self._preset_delay_ms,
            pre_click_delay_ms=pre_click_min_ms,
            random_mouse_move=rand_move,
            pre_click_delay_max_ms=pre_click_max_ms,
        )
        self.session_stats = PokerSessionStats()

        self._auto_play = self._default_auto_play
        self._click_busy = False
        self._abort_event = threading.Event()
        self._last_ui_res: dict = {}
        self._last_decision: dict | None = None
        self._last_acted_key = None
        self._last_click_ts: float = 0.0
        self._last_replay_click_ts: float = 0.0

        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._confirmed_cards = None
        self._empty_count = 0
        self._hand_key: tuple[tuple[str, str], ...] | None = None
        self._hand_board_len: int = 0
        self._board_drop_count: int = 0
        self._hand_aggression_streets: set[int] = set()
        self._hand_bet_streets: set[int] = set()
        self._current_street: int | None = None
        self._street_pot_ref: int | None = None
        self._street_pstack_ref: int | None = None
        self._last_detected_cards: tuple[list[tuple[str, str]], list[tuple[str, str]], float] = ([], [], 0.0)
        self._last_detected_context: tuple[int | None, bool | None, int | None, int | None, list[int]] = (
            None, None, None, None, []
        )
        self._game_idx: int = 1
        self._game_logged_over: bool = False
        self._game_start_profit: int | None = None
        self._last_known_p_stack: int | None = None
        self._last_known_opp_stacks: list[int] = []
        self._last_click_launch_sig: tuple | None = None
        self._active_click_is_replay: bool = False
        self._stale_cancel_reason: str | None = None
        self._click_not_my_turn_hits: int = 0
        self._game_over_hits: int = 0

    def _save_zones(self, zones: dict) -> None:
        save_zones_to_file(self._zones_file, zones, list(BASE_ZONE_SPECS.keys()))

    def _build_extra_ui(self):
        bg = self._action_colors[None]
        self.action_label.config(padx=20, pady=4)

        self.sizing_label = tk.Label(
            self.box, text="", font=('Segoe UI', 9, 'bold'),
            fg='#fef08a', bg=bg, padx=8,
        )
        self.sizing_label.pack(fill=tk.X, pady=(0, 2))

        self.stats_frame = tk.Frame(self.box, bg=bg)
        self.stats_frame.pack(fill=tk.X, padx=10, pady=(0, 2))

        self.wr_label = tk.Label(
            self.stats_frame, text="Win Rate: --", font=('Segoe UI', 10, 'bold'),
            fg='#e2e8f0', bg=bg, padx=4,
        )
        self.wr_label.pack(side=tk.LEFT)

        self.hand_label = tk.Label(
            self.stats_frame, text="Main: --", font=('Segoe UI', 10),
            fg='#cbd5e1', bg=bg, padx=4,
        )
        self.hand_label.pack(side=tk.RIGHT)

        self.config_bar = tk.Frame(self.box, bg=bg)
        self.config_bar.pack(fill=tk.X, padx=6, pady=(0, 2))

        self.opp_title_label = tk.Label(
            self.config_bar, text="Adversaires:", font=('Segoe UI', 9),
            fg='#cbd5e1', bg=bg,
        )
        self.opp_title_label.pack(side=tk.LEFT, padx=(4, 2))

        self.opp_spin = tk.Spinbox(
            self.config_bar,
            from_=1,
            to=8,
            width=3,
            textvariable=self.num_opponents,
            font=('Segoe UI', 9, 'bold'),
            bg='#2a2a3a',
            fg='white',
            insertbackground='white',
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground='#555',
            command=self._on_num_opponents_changed,
        )
        self.opp_spin.pack(side=tk.LEFT)
        self.opp_spin.bind('<Return>', lambda _e: self._on_num_opponents_changed())

        self.auto_opp_check = tk.Checkbutton(
            self.config_bar,
            text="Auto",
            variable=self.auto_opponents,
            command=self._on_auto_opponents_toggled,
            font=('Segoe UI', 8, 'bold'),
            fg='#cbd5e1',
            bg=bg,
            activebackground=bg,
            activeforeground='white',
            selectcolor='#0d1117',
            highlightthickness=0,
            bd=0,
        )
        self.auto_opp_check.pack(side=tk.LEFT, padx=(6, 0))

        self.stacks_label = tk.Label(
            self.box, text="", font=('Segoe UI', 8, 'bold'),
            fg='#bfdbfe', bg=bg, padx=8, pady=1,
        )
        self.stacks_label.pack(fill=tk.X)

        self.info_label = tk.Label(
            self.box, text="", font=('Segoe UI', 8, 'italic'),
            fg='#94a3b8', bg=bg, padx=8, pady=2,
        )
        self.info_label.pack(fill=tk.X)

        self.ui_buttons_label = tk.Label(
            self.box,
            text="En attente | Boutons: --",
            font=('Segoe UI', 8),
            fg='#cbd5e1',
            bg=bg,
            padx=8,
            pady=1,
        )
        self.ui_buttons_label.pack(fill=tk.X)

        self.ctrl_frame = tk.Frame(self.box, bg=bg)
        self.ctrl_frame.pack(fill=tk.X, padx=8, pady=(2, 2))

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
            text="Prêt — mode prudent sans all-in (ESC = STOP)",
            font=('Segoe UI', 8, 'italic'),
            fg='#94a3b8',
            bg=bg,
            padx=8,
            pady=1,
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
            text="Session: 0M | Profit: -- | F:0 C:0 R:0",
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
            self.sizing_label,
            self.stats_frame,
            self.wr_label,
            self.hand_label,
            self.config_bar,
            self.opp_title_label,
            self.stacks_label,
            self.info_label,
            self.ui_buttons_label,
            self.ctrl_frame,
            self.auto_status_label,
            self.limits_frame,
            self._sl_lbl,
            self._tp_lbl,
            self._lim_hint_lbl,
            self.session_frame,
            self.session_label,
        ]

    def _set_action_display(
        self,
        action_text: str,
        wr: float,
        hand_desc: str,
        color_key: str | None,
        sizing_override: str | None = None,
        effective_wr: float | None = None,
    ):
        if not self.root.winfo_exists():
            return
        bg = self._action_colors.get(color_key, self._action_colors[None])
        disp_text, sizing_hint = self.ACTION_DISPLAY.get(color_key, (action_text, ""))
        if sizing_override is not None:
            sizing_hint = sizing_override

        self.root.configure(bg=bg)
        for widget in (
            self.box, self.top_bar, self.stats_frame, self.config_bar,
            self.opp_title_label, self.auto_opp_check,
        ):
            widget.config(bg=bg)
        self.auto_opp_check.config(activebackground=bg)

        self.action_label.config(text=disp_text, bg=bg)
        self.sizing_label.config(text=sizing_hint, bg=bg)
        if color_key is not None:
            if effective_wr is not None and abs(wr - effective_wr) >= 1.5:
                wr_text = f"Équité: {effective_wr:.1f}% (brut {wr:.1f}%)"
            else:
                wr_text = f"Win Rate: {wr:.1f}%"
        else:
            wr_text = "Win Rate: --"
        self.wr_label.config(text=wr_text, bg=bg)
        self.hand_label.config(
            text=f"Main: {hand_desc}" if color_key is not None else "Main: --",
            bg=bg,
        )
        self.stacks_label.config(bg=bg)
        self.info_label.config(bg=bg, fg='#e2e8f0' if color_key is not None else '#94a3b8')
        for w in (
            self.ui_buttons_label,
            self.ctrl_frame,
            self.auto_status_label,
            self.limits_frame,
            self._sl_lbl,
            self._tp_lbl,
            self._lim_hint_lbl,
            self.session_frame,
            self.session_label,
        ):
            w.config(bg=bg)
        for btn in (self.pause_btn, self.cal_btn, self.close_btn):
            btn.config(bg=bg, activebackground=bg)

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._confirmed_cards = None
        self._empty_count = 0
        self._last_decision = None
        self._last_acted_key = None
        self._hand_key = None
        self._hand_board_len = 0
        self._board_drop_count = 0
        self._hand_aggression_streets = set()
        self._hand_bet_streets = set()
        self._current_street = None
        self._street_pot_ref = None
        self._street_pstack_ref = None

    def _compute_max_callable_pot(
        self,
        num_opp: int,
        can_check: bool | None,
        to_call: int | None,
        p_stack: int | None,
    ) -> int | None:
        if (
            num_opp >= 1
            and can_check is False
            and to_call is not None
            and to_call > 0
            and p_stack is not None
            and p_stack > 0
            and to_call >= p_stack
            and self._street_pot_ref is not None
            and self._street_pstack_ref is not None
        ):
            eff_call_amt = min(to_call, p_stack)
            my_street_bet = max(0, self._street_pstack_ref - p_stack)
            return self._street_pot_ref + (num_opp + 1) * my_street_bet + num_opp * eff_call_amt
        return None

    def _compute_prior_aggression(
        self,
        street: int,
        can_check: bool | None,
        to_call: int | None,
    ) -> int:
        if can_check is False and to_call is not None and to_call > 0:
            return sum(1 for s in self._hand_aggression_streets if s < street)
        return sum(1 for s in self._hand_aggression_streets if s <= street)

    @staticmethod
    def _is_meaningful_preflop_raise(
        pot: int | None,
        to_call: int | None,
        player_stack: int | None,
    ) -> bool:
        if to_call is None or to_call <= 0:
            return False
        if pot is not None and abs(pot - 1.5 * to_call) <= 1:
            return False
        if player_stack is not None and player_stack > 0 and to_call >= 0.15 * player_stack:
            return True
        pre_pot = (pot - to_call) if (pot is not None and pot > to_call) else pot
        if pre_pot is not None and pre_pot > 0 and (to_call / pre_pot) >= 0.65:
            return True
        return False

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
        msg = check_session_limits(self.session_stats.session_profit, sl, tp)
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
            self._last_acted_key = None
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
        msg = "Mode Auto activé (prudent, ESC = STOP)" if new_state else "Mode Auto désactivé"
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

    def _run_click_async(self, fn, action_desc: str, executed_action: str | None = None):
        if self._click_busy:
            return
        self._click_busy = True
        self._abort_event.clear()
        res = self._last_ui_res or {}
        p_cards = res.get('player_cards') or []
        b_cards = res.get('board_cards') or []
        pot = res.get('pot')
        can_check = res.get('can_check')
        to_call = res.get('to_call')
        p_str = ",".join(f"{r}{s}" for r, s in p_cards[:2]) or "-"
        b_str = ",".join(f"{r}{s}" for r, s in b_cards[:5]) or "-"
        call_s = "check" if can_check else (str(to_call) if to_call is not None else "-")
        street_s = _street_label(len(b_cards))
        launch_ctx = f"G{self._game_idx}:H{self.session_stats.hands} {street_s} P={p_str} B={b_str} pot={pot if pot is not None else '-'} call={call_s}"
        launch_sig = (tuple(p_cards[:2]), len(b_cards))
        self._last_click_launch_sig = launch_sig
        self._active_click_is_replay = ('Rejouer' in action_desc)
        self._stale_cancel_reason = None
        self._click_not_my_turn_hits = 0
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
            self._result_queue.put(
                ('click_done', (ok, msg, action_desc, executed_action, duration_s, launch_ctx, launch_sig))
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _manual_click_action(self):
        res = self._last_ui_res
        if res:
            replay_btn = res.get('buttons', {}).get('replay')
            if replay_btn and replay_btn.get('enabled'):
                excluded = self._get_own_window_rects()
                self._run_click_async(
                    lambda: self.automator.click_button(
                        replay_btn,
                        excluded_rects=excluded,
                        abort_event=self._abort_event,
                    ),
                    "Clic Rejouer",
                )
                return
        dec = self._last_decision
        if not res or not dec or not dec.get('action'):
            self.auto_status_label.config(text="Aucune décision active", fg='#fca5a5')
            return
        if not res.get('is_my_turn'):
            self.auto_status_label.config(text="Ce n'est pas votre tour", fg='#fca5a5')
            return
        buttons = res.get('buttons', {})
        excluded = self._get_own_window_rects()
        act = dec['action']
        allow_all_in = bool(self._strategy_cfg.get('allow_all_in', False))
        allow_ss_push = bool(dec.get('short_stack_push', False))
        self._run_click_async(
            lambda: self.automator.execute_action(
                action=act,
                buttons=buttons,
                pot=res.get('pot'),
                player_stack=res.get('player_stack'),
                to_call=res.get('to_call'),
                allow_all_in=allow_all_in,
                recommended_preset=dec.get('recommended_preset'),
                excluded_rects=excluded,
                abort_event=self._abort_event,
                allow_short_stack_push=allow_ss_push,
            ),
            f"Clic {act}",
            executed_action=act,
        )

    @staticmethod
    def _action_lock_key(state):
        """Clé de verrouillage insensible aux micro-fluctuations OCR de opp_stacks."""
        if isinstance(state, tuple) and len(state) >= 7:
            return (tuple(state[0][:2]), len(state[1]), state[3], state[5], state[6])
        return state

    @staticmethod
    def _has_enabled_button_for_action(action: str | None, buttons: dict) -> bool:
        """Vérifie si le bouton cible (ou repli sûr) est actuellement actif."""
        if not buttons or not action:
            return False
        if action == 'FOLD':
            return bool(buttons.get('fold', {}).get('enabled') or buttons.get('check', {}).get('enabled'))
        if action == 'CHECK':
            return bool(buttons.get('check', {}).get('enabled'))
        if action == 'CALL':
            return any(buttons.get(k, {}).get('enabled') for k in ('call', 'all_in_call', 'check'))
        if action in ('RAISE', 'RAISE FORT', 'ALL-IN'):
            return any(buttons.get(k, {}).get('enabled') for k in ('raise', 'call', 'all_in_call', 'check'))
        return False

    def _maybe_run_auto_play(self, expected_state, dec: dict | None):
        if not self._auto_play or self._click_busy or not self._auto_running:
            return
        if is_escape_pressed():
            self._set_auto_play(False, "Arrêt d'urgence (ESC)")
            return
        if (time.monotonic() - self._last_click_ts) * 1000.0 < self._action_cooldown_ms:
            return
        res = self._last_ui_res
        if not res or not res.get('is_my_turn') or not dec or not dec.get('action'):
            return
        lock_key = self._action_lock_key(expected_state)
        if expected_state is None or lock_key == self._last_acted_key:
            return

        buttons = res.get('buttons', {})
        act = dec['action']
        if not self._has_enabled_button_for_action(act, buttons):
            return

        self._last_acted_key = lock_key
        excluded = self._get_own_window_rects()
        allow_all_in = bool(self._strategy_cfg.get('allow_all_in', False))
        allow_ss_push = bool(dec.get('short_stack_push', False))
        self._run_click_async(
            lambda: self.automator.execute_action(
                action=act,
                buttons=buttons,
                pot=res.get('pot'),
                player_stack=res.get('player_stack'),
                to_call=res.get('to_call'),
                allow_all_in=allow_all_in,
                recommended_preset=dec.get('recommended_preset'),
                excluded_rects=excluded,
                abort_event=self._abort_event,
                allow_short_stack_push=allow_ss_push,
            ),
            f"Auto {act}",
            executed_action=act,
        )

    def _get_safe_num_opponents(self) -> int:
        try:
            return max(1, min(8, int(self.num_opponents.get())))
        except (tk.TclError, ValueError):
            return 1

    def _on_num_opponents_changed(self):
        self.auto_opponents.set(False)
        num_opp = self._get_safe_num_opponents()
        self.num_opponents.set(num_opp)
        self._trigger_reanalysis_with_opponents(num_opp)

    def _on_auto_opponents_toggled(self):
        if self.auto_opponents.get() and self.detector._last_opponents >= 1:
            num_opp = max(1, min(8, self.detector._last_opponents))
            self.num_opponents.set(num_opp)
            self._trigger_reanalysis_with_opponents(num_opp)

    def _trigger_reanalysis_with_opponents(self, num_opp: int):
        p_cards, b_cards, conf = self._last_detected_cards
        pot, can_check, to_call, p_stack, opp_stacks = self._last_detected_context
        if len(p_cards) >= 2:
            street = 0 if len(b_cards) < 3 else (1 if len(b_cards) == 3 else (2 if len(b_cards) == 4 else 3))
            called_prev_streets = sum(1 for s in self._hand_bet_streets if 1 <= s < street)
            faced_raise_on_street = bool(
                street >= 0
                and street in self._hand_bet_streets
                and can_check is False
                and to_call is not None
                and to_call > 0
            )
            prior_aggression = self._compute_prior_aggression(street, can_check, to_call)
            if called_prev_streets >= 2:
                prior_aggression = max(prior_aggression, 1)
            if faced_raise_on_street:
                prior_aggression = max(prior_aggression, min(3, 1 + called_prev_streets))
            preflop_raised = (0 in self._hand_aggression_streets)
            hero_preflop_aggressor = (0 in self._hand_bet_streets)
            prev_street_checked = bool(street >= 2 and (street - 1) not in self._hand_aggression_streets)
            max_callable_pot = self._compute_max_callable_pot(num_opp, can_check, to_call, p_stack)
        else:
            prior_aggression = 0
            preflop_raised = False
            hero_preflop_aggressor = False
            prev_street_checked = False
            max_callable_pot = None
            faced_raise_on_street = False
        is_my_turn = bool(self._last_ui_res.get('is_my_turn', False)) if self._last_ui_res else False
        state = (
            tuple(p_cards), tuple(b_cards), num_opp, can_check, pot, to_call,
            p_stack, tuple(opp_stacks), prior_aggression, preflop_raised,
            prev_street_checked, max_callable_pot, faced_raise_on_street, is_my_turn,
            hero_preflop_aggressor,
        )
        self._pending_state = state
        self._pending_count = 2
        if len(p_cards) >= 2:
            self._last_applied_state = state
            threading.Thread(
                target=self._run_poker_analysis,
                args=(
                    list(p_cards[:2]), list(b_cards[:5]), num_opp, conf, state,
                    pot, to_call, can_check, p_stack, list(opp_stacks),
                    prior_aggression, preflop_raised, prev_street_checked, max_callable_pot,
                    faced_raise_on_street, hero_preflop_aggressor,
                ),
                daemon=True,
            ).start()
        else:
            self._last_applied_state = None
            self._set_action_display("--", 0.0, "--", None)

    def _handle_extra_result(self, kind: str, payload):
        if kind == 'analysis':
            expected_state, action_text, wr, hand_desc, color_key, sizing_override, effective_wr, dec = payload
            if expected_state is None or self._last_applied_state == expected_state:
                self._last_decision = dec
                self._set_action_display(
                    action_text, wr, hand_desc, color_key, sizing_override, effective_wr=effective_wr
                )
                self._maybe_run_auto_play(expected_state, dec)
        elif kind == 'click_done':
            if len(payload) >= 7:
                ok, msg, action_desc, executed_action, duration_s, launch_ctx, launch_sig = payload[:7]
            else:
                ok, msg, action_desc, executed_action = payload
                duration_s, launch_ctx, launch_sig = None, "", None
            self._click_busy = False
            now = time.monotonic()
            self._last_click_ts = now
            if ok and 'Rejouer' in action_desc:
                self._last_replay_click_ts = now
            if ok and executed_action:
                self.session_stats.record_action(executed_action)
                if executed_action in ('RAISE', 'RAISE FORT', 'ALL-IN') and self._current_street is not None:
                    self._hand_bet_streets.add(self._current_street)
            stale_reason = self._stale_cancel_reason
            self._stale_cancel_reason = None
            self._active_click_is_replay = False
            self._click_not_my_turn_hits = 0
            is_stale_abort = bool(
                (not ok) and stale_reason and ('ESC' not in msg) and ('coin' not in msg)
            )
            if is_stale_abort:
                self._abort_event.clear()
                msg = stale_reason
            if self.root.winfo_exists():
                self.session_label.config(text=self.session_stats.format_summary())
            stale_note = "STALE_ABORT" if is_stale_abort else ""
            if not stale_note and launch_sig is not None and 'Rejouer' not in action_desc:
                cur_res = self._last_ui_res or {}
                cur_p = tuple((cur_res.get('player_cards') or [])[:2])
                cur_blen = len(cur_res.get('board_cards') or [])
                if cur_p and (cur_p, cur_blen) != launch_sig:
                    stale_note = f"STALE({_street_label(launch_sig[1])}->{_street_label(cur_blen)})"
            log_automation(
                self._log_file,
                action_desc,
                ok,
                msg,
                duration_s=duration_s,
                context=launch_ctx,
                profit=self.session_stats.session_profit,
                stale_note=stale_note,
                max_lines=getattr(self, '_log_max_lines', 5000),
            )
            if self.detector is not None:
                self.detector.reset_cache()
            if not ok and (is_stale_abort or not ('Arrêt' in msg or 'ESC' in msg)):
                # Libérer le verrou d'état pour reprendre dès le prochain scan sans attendre
                self._last_acted_key = None
                self._last_applied_state = None
            if self.root.winfo_exists():
                if not ok and not is_stale_abort and ('Arrêt' in msg or 'ESC' in msg):
                    self._set_auto_play(False, msg)
                else:
                    fg = '#86efac' if ok else ('#fef08a' if is_stale_abort else '#fca5a5')
                    self.auto_status_label.config(text=msg, fg=fg)

    def _format_stacks_line(
        self,
        pot: int | None,
        player_stack: int | None,
        opponent_stacks: list[int],
    ) -> str:
        stack_info = analyze_stacks(pot, None, player_stack, opponent_stacks)
        parts: list[str] = []
        if pot is not None:
            parts.append(f"Pot: {pot:,}".replace(",", " "))
        if stack_info['player_stack'] is not None:
            parts.append(f"Mon tapis: {stack_info['player_stack']:,}".replace(",", " "))
        if stack_info['opponent_stacks']:
            top_opp = sorted(stack_info['opponent_stacks'], reverse=True)[:3]
            opp_fmt = " / ".join(f"{v:,}".replace(",", " ") for v in top_opp)
            parts.append(f"Adv: {opp_fmt}")
        if stack_info['spr'] is not None:
            parts.append(f"SPR: {stack_info['spr']:.1f}")
        return " | ".join(parts)

    def _handle_detection_result(self, res, err=None):
        self._auto_scan_busy = False
        if not self.root.winfo_exists() or err is not None or not res:
            return

        player_cards = res.get('player_cards') or [(r, '?') for r in res.get('player', [])]
        board_cards = res.get('board_cards') or [(r, '?') for r in res.get('board', [])]
        detected_opp = int(res.get('detected_opponents', 0) or 0)
        pot = res.get('pot')
        can_check = res.get('can_check')
        to_call = res.get('to_call')
        p_stack = res.get('player_stack')
        opp_stacks = list(res.get('opponent_stacks') or [])
        conf = float(res.get('conf', 0.0) or 0.0)
        is_my_turn = bool(res.get('is_my_turn', False))
        game_over = bool(res.get('game_over', False))
        buttons = res.get('buttons', {})
        money = res.get('money', {})
        session_profit = money.get('session_profit')

        self._last_ui_res = res
        self.session_stats.update_profit(session_profit)
        if p_stack is not None:
            self._last_known_p_stack = int(p_stack)
        if opp_stacks:
            self._last_known_opp_stacks = list(opp_stacks)
        if len(player_cards) >= 2 and not game_over and 'replay' not in buttons:
            if self._game_logged_over:
                self._game_idx += 1
                self._game_logged_over = False
                self._game_start_profit = self.session_stats.session_profit
            elif self._game_start_profit is None and self.session_stats.session_profit is not None:
                self._game_start_profit = self.session_stats.session_profit
            self.session_stats.record_hand(tuple(player_cards[:2]))
        if len(player_cards) >= 2 and is_my_turn:
            self._last_replay_click_ts = 0.0
        if self.root.winfo_exists():
            self.session_label.config(text=self.session_stats.format_summary())
            if game_over or 'replay' in buttons:
                turn_s = "Fin de partie"
                btn_keys = ('replay',) if 'replay' in buttons else ('fold', 'check', 'call', 'all_in_call', 'raise')
            else:
                turn_s = "\u25b6 À vous" if is_my_turn else "En attente"
                btn_keys = ('fold', 'check', 'call', 'all_in_call', 'raise')
            btn_parts = []
            for k in btn_keys:
                if k in buttons:
                    mark = "\u2713" if buttons[k].get('enabled') else "\u2717"
                    amt = buttons[k].get('amount')
                    lbl = _POKER_BTN_LABELS.get(k, k)
                    if amt is not None:
                        lbl = f"{lbl} {amt}"
                    btn_parts.append(f"{lbl} {mark}")
            btn_str = " · ".join(btn_parts) if btn_parts else "--"
            self.ui_buttons_label.config(text=f"{turn_s} | {btn_str}")

        replay_btn = buttons.get('replay')
        replay_enabled = bool(replay_btn and replay_btn.get('enabled'))

        # Annulation immédiate d'un clic en cours si la situation change pendant le délai 2..5 s
        if self._click_busy and not self._active_click_is_replay and self._stale_cancel_reason is None:
            if game_over or replay_enabled:
                self._stale_cancel_reason = "Clic annulé (fin de partie)"
                self._abort_event.set()
            elif (
                self._last_click_launch_sig is not None
                and len(board_cards) not in (1, 2)
                and len(player_cards) >= 2
            ):
                cur_sig = (tuple(player_cards[:2]), len(board_cards))
                if cur_sig != self._last_click_launch_sig:
                    self._stale_cancel_reason = (
                        f"Clic annulé ({_street_label(self._last_click_launch_sig[1])}"
                        f"->{_street_label(len(board_cards))})"
                    )
                    self._abort_event.set()
                elif not is_my_turn:
                    self._click_not_my_turn_hits += 1
                    if self._click_not_my_turn_hits >= 4:
                        self._stale_cancel_reason = "Clic annulé (tour terminé)"
                        self._abort_event.set()
                else:
                    self._click_not_my_turn_hits = 0
            elif not is_my_turn:
                self._click_not_my_turn_hits += 1
                if self._click_not_my_turn_hits >= 4:
                    self._stale_cancel_reason = "Clic annulé (tour terminé)"
                    self._abort_event.set()
            else:
                self._click_not_my_turn_hits = 0

        self._game_over_hits = (self._game_over_hits + 1) if (game_over and len(player_cards) == 0) else 0
        if replay_enabled or self._game_over_hits >= 4:
            if not self._game_logged_over:
                game_delta = (
                    (session_profit - self._game_start_profit)
                    if (session_profit is not None and self._game_start_profit is not None)
                    else None
                )
                if (game_delta is not None and game_delta > 0) or (
                    self._last_known_p_stack is not None
                    and self._last_known_p_stack >= 1350
                    and (not self._last_known_opp_stacks or max(self._last_known_opp_stacks) <= 150)
                ):
                    outcome = "WIN"
                elif (
                    (game_delta is not None and game_delta < 0)
                    or (
                        bool(self._last_known_opp_stacks)
                        and (max(self._last_known_opp_stacks) >= 1000 or sum(self._last_known_opp_stacks) >= 1200)
                    )
                    or (self._last_known_p_stack in (None, 0) and bool(self._last_known_opp_stacks))
                ):
                    outcome = "LOSS"
                else:
                    outcome = "END"
                log_game_over(
                    self._log_file,
                    self._game_idx,
                    self.session_stats,
                    session_profit=session_profit,
                    game_delta=game_delta,
                    outcome=outcome,
                    last_p_stack=self._last_known_p_stack,
                    last_opp_stacks=self._last_known_opp_stacks,
                    max_lines=getattr(self, '_log_max_lines', 5000),
                )
                self._game_logged_over = True
                self._last_known_p_stack = None
                self._last_known_opp_stacks = []
        if replay_enabled:
            self._reset_detection_state()
            self._set_action_display("REJOUER", 0.0, "--", 'REJOUER')
            self._enforce_session_limits()
            if self._auto_play and not self._click_busy and self._auto_running:
                if is_escape_pressed():
                    self._set_auto_play(False, "Arrêt d'urgence (ESC)")
                    return
                now = time.monotonic()
                if (
                    (now - self._last_replay_click_ts) * 1000.0 >= self._replay_cooldown_ms
                    and (now - self._last_click_ts) * 1000.0 >= self._action_cooldown_ms
                ):
                    self._last_replay_click_ts = now
                    excluded = self._get_own_window_rects()
                    self._run_click_async(
                        lambda: self.automator.click_button(
                            replay_btn,
                            excluded_rects=excluded,
                            abort_event=self._abort_event,
                        ),
                        "Auto Rejouer",
                    )
            return

        if self.auto_opponents.get() and detected_opp >= 1:
            clamped = max(1, min(8, detected_opp))
            if self._get_safe_num_opponents() != clamped:
                self.num_opponents.set(clamped)

        num_opp = self._get_safe_num_opponents()
        self._last_detected_cards = (list(player_cards), list(board_cards), conf)
        self._last_detected_context = (pot, can_check, to_call, p_stack, list(opp_stacks))

        if not player_cards and not board_cards and detected_opp == 0:
            self._empty_count += 1
            if self._empty_count >= 3:
                self._reset_detection_state()
                self._set_action_display("--", 0.0, "--", None)
                self.stacks_label.config(text="")
                self.info_label.config(text="")
            return

        self._empty_count = 0
        if not player_cards:
            self._last_decision = None

        # Ignorer les boards partiels (1-2 cartes) pendant l'animation du flop
        if len(board_cards) in (1, 2):
            return

        if len(player_cards) >= 2:
            hand_key = tuple(player_cards[:2])
            if hand_key != self._hand_key:
                self._hand_key = hand_key
                self._hand_board_len = 0
                self._board_drop_count = 0
                self._hand_aggression_streets = set()
                self._hand_bet_streets = set()
                self._current_street = None
                self._street_pot_ref = None
                self._street_pstack_ref = None

            if len(board_cards) < self._hand_board_len:
                self._board_drop_count += 1
                if self._board_drop_count < 4:
                    return
                self._hand_board_len = len(board_cards)
                self._board_drop_count = 0
                self._hand_aggression_streets = set()
                self._hand_bet_streets = set()
                self._current_street = None
                self._street_pot_ref = None
                self._street_pstack_ref = None
            else:
                self._board_drop_count = 0
                if len(board_cards) >= 3:
                    self._hand_board_len = max(self._hand_board_len, len(board_cards))

            street = (
                0
                if len(board_cards) < 3
                else (1 if len(board_cards) == 3 else (2 if len(board_cards) == 4 else 3))
            )
            if street != self._current_street:
                self._current_street = street
                self._street_pot_ref = pot if (can_check is True and pot is not None) else None
                self._street_pstack_ref = p_stack if (can_check is True and p_stack is not None) else None
            elif can_check is True and pot is not None and p_stack is not None:
                if self._street_pot_ref is None:
                    self._street_pot_ref = pot
                    self._street_pstack_ref = p_stack
                elif street == 0 and pot <= self._street_pot_ref + max(20, int(0.35 * p_stack)):
                    # Préflop : accepte les limps/blindes mais protège contre un tapis adverse transitoire
                    self._street_pot_ref = pot
                    self._street_pstack_ref = p_stack

            if (
                street >= 1
                and self._street_pstack_ref is not None
                and p_stack is not None
                and p_stack < self._street_pstack_ref
            ):
                self._hand_bet_streets.add(street)

            if can_check is False and to_call is not None and to_call > 0:
                if street >= 1 or self._is_meaningful_preflop_raise(pot, to_call, p_stack):
                    self._hand_aggression_streets.add(street)
            called_prev_streets = sum(1 for s in self._hand_bet_streets if 1 <= s < street)
            faced_raise_on_street = bool(
                street >= 0
                and street in self._hand_bet_streets
                and can_check is False
                and to_call is not None
                and to_call > 0
            )
            prior_aggression = self._compute_prior_aggression(street, can_check, to_call)
            if called_prev_streets >= 2:
                prior_aggression = max(prior_aggression, 1)
            if faced_raise_on_street:
                prior_aggression = max(prior_aggression, min(3, 1 + called_prev_streets))
            preflop_raised = (0 in self._hand_aggression_streets)
            hero_preflop_aggressor = (0 in self._hand_bet_streets)
            prev_street_checked = bool(street >= 2 and (street - 1) not in self._hand_aggression_streets)
            max_callable_pot = self._compute_max_callable_pot(num_opp, can_check, to_call, p_stack)
        else:
            prior_aggression = 0
            preflop_raised = False
            hero_preflop_aggressor = False
            prev_street_checked = False
            max_callable_pot = None
            faced_raise_on_street = False

        state = (
            tuple(player_cards), tuple(board_cards), num_opp, can_check, pot, to_call,
            p_stack, tuple(opp_stacks), prior_aggression, preflop_raised,
            prev_street_checked, max_callable_pot, faced_raise_on_street, is_my_turn,
            hero_preflop_aggressor,
        )
        if state == self._pending_state:
            self._pending_count += 1
        else:
            self._pending_state = state
            self._pending_count = 1

        self.stacks_label.config(text=self._format_stacks_line(pot, p_stack, opp_stacks))

        info_parts = []
        if player_cards:
            info_parts.append("Joueur: " + " ".join(f"{r}{s if s != '?' else ''}" for r, s in player_cards[:2]))
        else:
            info_parts.append("Joueur: ? (\U0001f3af)")
        if board_cards:
            info_parts.append("Board: " + " ".join(f"{r}{s if s != '?' else ''}" for r, s in board_cards[:5]))
        if can_check is True:
            info_parts.append("Parole")
        elif can_check is False:
            info_parts.append(f"Suivre: {to_call}" if to_call is not None else "Mise adverse")
        info_parts.append(f"Adv: {num_opp}" + (" (auto)" if self.auto_opponents.get() and detected_opp >= 1 else ""))
        self.info_label.config(text=" | ".join(info_parts))

        cards_key = (tuple(player_cards), tuple(board_cards))
        suits_known = all(s != '?' for _, s in (player_cards[:2] + board_cards[:5]))
        required_count = (
            1
            if (
                cards_key == self._confirmed_cards
                or (conf >= 0.88 and len(player_cards) >= 2 and suits_known)
            )
            else 2
        )

        if self._pending_count >= required_count and state != self._last_applied_state:
            self._confirmed_cards = cards_key
            self._last_applied_state = state
            if len(player_cards) >= 2:
                threading.Thread(
                    target=self._run_poker_analysis,
                    args=(
                        list(player_cards[:2]), list(board_cards[:5]), num_opp, conf, state,
                        pot, to_call, can_check, p_stack, list(opp_stacks),
                        prior_aggression, preflop_raised, prev_street_checked, max_callable_pot,
                        faced_raise_on_street, hero_preflop_aggressor,
                        is_my_turn, _format_poker_buttons(buttons),
                        session_profit, self._game_idx, self.session_stats.hands,
                    ),
                    daemon=True,
                ).start()
            else:
                self._set_action_display("--", 0.0, "--", None)
        elif (
            state == self._last_applied_state
            and len(player_cards) >= 2
            and is_my_turn
            and self._auto_play
            and not self._click_busy
            and self._last_decision is not None
        ):
            lock_key = self._action_lock_key(state)
            if self._last_acted_key == lock_key and (time.monotonic() - self._last_click_ts) * 1000.0 >= 5500.0:
                self._last_acted_key = None
            if self._last_acted_key != lock_key:
                self._maybe_run_auto_play(state, self._last_decision)

    def _run_poker_analysis(
        self,
        player_cards: list[tuple[str, str]],
        board_cards: list[tuple[str, str]],
        num_opp: int,
        conf: float = 0.0,
        expected_state=None,
        pot: int | None = None,
        to_call: int | None = None,
        can_check: bool | None = None,
        player_stack: int | None = None,
        opponent_stacks: list[int] | None = None,
        prior_aggression: int = 0,
        preflop_raised: bool = False,
        prev_street_checked: bool = False,
        max_callable_pot: int | None = None,
        faced_raise_on_street: bool = False,
        hero_preflop_aggressor: bool = False,
        is_my_turn: bool | None = None,
        buttons_summary: str = "",
        session_profit: int | None = None,
        game_idx: int | None = None,
        hand_idx: int | None = None,
    ):
        """Simulation Monte Carlo vectorisée dans un thread."""
        dec = recommend_poker_decision(
            hole_cards=player_cards,
            board=board_cards,
            num_opponents=num_opp,
            pot=pot,
            to_call=to_call,
            can_check=can_check,
            player_stack=player_stack,
            opponent_stacks=opponent_stacks,
            n_sims=self._n_sims,
            strategy_cfg=self._strategy_cfg,
            prior_aggression=prior_aggression,
            preflop_raised=preflop_raised,
            prev_street_checked=prev_street_checked,
            max_callable_pot=max_callable_pot,
            faced_raise_on_street=faced_raise_on_street,
            hero_preflop_aggressor=hero_preflop_aggressor,
        )
        action = dec['action']
        wr = dec['wr']
        effective_wr = dec['effective_wr']
        hand_desc = dec['hand_desc']
        sizing_override = dec['sizing_hint'] or None

        if action is None:
            color_key = None
            action_text = "--"
        else:
            color_key = action
            action_text = action

        # Pousser vers l'UI avant l'écriture disque du log pour un affichage instantané
        self._result_queue.put(
            ('analysis', (expected_state, action_text, wr, hand_desc, color_key, sizing_override, effective_wr, dec))
        )

        if action is not None:
            norm = _normalize_visible_cards(player_cards + board_cards)
            norm_player = norm[:len(player_cards)]
            norm_board = norm[len(player_cards):]
            flags: list[str] = []
            if preflop_raised:
                flags.append("pf_raised")
            if hero_preflop_aggressor:
                flags.append("hero_pfa")
            if prev_street_checked:
                flags.append("prev_chk")
            if faced_raise_on_street:
                flags.append("faced_raise")
            if max_callable_pot is not None:
                flags.append(f"cap_pot={max_callable_pot}")
            if dec.get('call_is_all_in'):
                flags.append("call_ai")
            s_info = dec.get('stack_info') or {}
            log_detection(
                self._log_file,
                norm_player,
                norm_board,
                num_opp,
                conf,
                action,
                wr,
                pot=pot,
                to_call=to_call,
                can_check=can_check,
                player_stack=player_stack,
                opponent_stacks=opponent_stacks,
                spr=s_info.get('spr'),
                effective_wr=effective_wr,
                prior_aggression=prior_aggression,
                game_idx=game_idx,
                hand_idx=hand_idx,
                is_my_turn=is_my_turn,
                hand_desc=hand_desc or "",
                pot_odds=dec.get('pot_odds'),
                eff_stack=s_info.get('effective_stack'),
                bet_to_pot=s_info.get('bet_to_pot'),
                recommended_preset=dec.get('recommended_preset'),
                short_stack_push=bool(dec.get('short_stack_push', False)),
                flags=flags,
                buttons_summary=buttons_summary,
                session_profit=session_profit,
                reason=dec.get('sizing_hint') or dec.get('risk_note') or "",
                max_lines=getattr(self, '_log_max_lines', 5000),
            )


if __name__ == '__main__':
    PokerPopupApp().run()
