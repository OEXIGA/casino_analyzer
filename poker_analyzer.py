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

from overlay_base import (
    OverlayApp,
    append_log,
    build_zone_specs,
    load_config,
    load_zones_from_file,
    save_zones_to_file,
)
from poker_engine import (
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
) -> None:
    """Journalise chaque main stabilisée dans detections.log (max 500 lignes)."""
    p_str = ",".join(f"{r}{s}" for r, s in player_cards)
    b_str = ",".join(f"{r}{s}" for r, s in board_cards) or "-"
    pot_str = str(pot) if pot is not None else "-"
    call_str = "check" if can_check else (str(to_call) if to_call is not None else "-")
    ps_str = str(player_stack) if player_stack is not None else "-"
    os_str = ",".join(str(s) for s in (opponent_stacks or [])) or "-"
    spr_str = f"{spr:.1f}" if spr is not None else "-"
    eff_part = f" | eff={effective_wr:.1f}%" if effective_wr is not None else ""
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | P={p_str} | B={b_str} | "
        f"opp={num_opponents} | pot={pot_str} | call={call_str} | "
        f"p_stack={ps_str} | opp_stacks={os_str} | spr={spr_str} | "
        f"conf={conf:.2f} | action={action} | wr={wr:.1f}%{eff_part} | agg={prior_aggression}\n"
    )
    append_log(log_file, line)


class PokerPopupApp(OverlayApp):
    """Application pop-up flottante pour l'analyse Texas Hold'em en temps réel."""

    ACTION_DISPLAY = {
        'ALL-IN': ("TAPIS (ALL-IN)", "Main monstrueuse / pot engagé"),
        'RAISE FORT': ("MISE FORTE", "Mise : 2/3 – 3/4 Pot (très forte valeur)"),
        'RAISE': ("RELANCER", "Mise : 1/3 – 1/2 Pot (bonne valeur)"),
        'CALL': ("SUIVRE", "Suivre / contrôle de pot"),
        'CHECK': ("PAROLE", "Check gratuit — aucun risque"),
        'FOLD': ("SE COUCHER", "Trop risqué / main trop faible"),
        None: ("--", ""),
    }

    def __init__(self):
        cfg = load_config()
        pk_cfg = cfg.get('poker', {})
        colors = cfg.get('colors', {})

        self._log_file = os.path.join(BASE_DIR, pk_cfg.get('log_file', 'detections.log'))
        self._zones_file = os.path.join(BASE_DIR, pk_cfg.get('capture_zones_file', 'poker_capture_zones.json'))
        self._n_sims = int(pk_cfg.get('n_sims', 2500))
        self._strategy_cfg = {
            'risk_profile': pk_cfg.get('risk_profile', 'prudent'),
            'allow_all_in': pk_cfg.get('allow_all_in', True),
            'all_in_min_equity': pk_cfg.get('all_in_min_equity', 88.0),
            'all_in_max_spr': pk_cfg.get('all_in_max_spr', 1.8),
        }

        action_colors = {
            'ALL-IN': colors.get('all_in', '#9333ea'),
            'RAISE FORT': colors.get('raise_fort', '#15803d'),
            'RAISE': colors.get('raise', '#b45309'),
            'CALL': colors.get('call', '#1d4ed8'),
            'CHECK': colors.get('check', '#0f766e'),
            'FOLD': colors.get('fold', '#991b1b'),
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

        ocr_thr = float(self._config.get('ocr_confidence_threshold', 0.45))
        suit_thr = float(self._config.get('suit_match_threshold', 0.38))
        self.detector = PokerVisionDetector(
            ocr_conf_threshold=ocr_thr,
            suit_match_threshold=suit_thr,
        )
        self.zones = load_zones_from_file(self._zones_file, list(BASE_ZONE_SPECS.keys()))

        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._confirmed_cards = None
        self._empty_count = 0
        self._hand_key: tuple[tuple[str, str], ...] | None = None
        self._hand_board_len: int = 0
        self._board_drop_count: int = 0
        self._hand_aggression_streets: set[int] = set()
        self._current_street: int | None = None
        self._street_pot_ref: int | None = None
        self._street_pstack_ref: int | None = None
        self._last_detected_cards: tuple[list[tuple[str, str]], list[tuple[str, str]], float] = ([], [], 0.0)
        self._last_detected_context: tuple[int | None, bool | None, int | None, int | None, list[int]] = (
            None, None, None, None, []
        )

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
        for btn in (self.pause_btn, self.cal_btn, self.close_btn):
            btn.config(bg=bg, activebackground=bg)

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._confirmed_cards = None
        self._empty_count = 0
        self._hand_key = None
        self._hand_board_len = 0
        self._board_drop_count = 0
        self._hand_aggression_streets = set()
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
            num_opp == 1
            and can_check is False
            and to_call is not None
            and to_call > 0
            and p_stack is not None
            and p_stack > 0
            and to_call >= p_stack
            and self._street_pot_ref is not None
            and self._street_pstack_ref is not None
        ):
            my_street_bet = max(0, self._street_pstack_ref - p_stack)
            return self._street_pot_ref + 2 * my_street_bet + to_call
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
            prior_aggression = self._compute_prior_aggression(street, can_check, to_call)
            preflop_raised = (0 in self._hand_aggression_streets)
            prev_street_checked = bool(street >= 2 and (street - 1) not in self._hand_aggression_streets)
            max_callable_pot = self._compute_max_callable_pot(num_opp, can_check, to_call, p_stack)
        else:
            prior_aggression = 0
            preflop_raised = False
            prev_street_checked = False
            max_callable_pot = None
        state = (
            tuple(p_cards), tuple(b_cards), num_opp, can_check, pot, to_call,
            p_stack, tuple(opp_stacks), prior_aggression, preflop_raised,
            prev_street_checked, max_callable_pot,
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
                ),
                daemon=True,
            ).start()
        else:
            self._last_applied_state = None
            self._set_action_display("--", 0.0, "--", None)

    def _handle_extra_result(self, kind: str, payload):
        if kind == 'analysis':
            expected_state, action_text, wr, hand_desc, color_key, sizing_override, effective_wr = payload
            if expected_state is None or self._last_applied_state == expected_state:
                self._set_action_display(
                    action_text, wr, hand_desc, color_key, sizing_override, effective_wr=effective_wr
                )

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
                if street == 0 or self._street_pot_ref is None:
                    self._street_pot_ref = pot
                    self._street_pstack_ref = p_stack

            if can_check is False and to_call is not None and to_call > 0:
                if street >= 1 or self._is_meaningful_preflop_raise(pot, to_call, p_stack):
                    self._hand_aggression_streets.add(street)
            prior_aggression = self._compute_prior_aggression(street, can_check, to_call)
            preflop_raised = (0 in self._hand_aggression_streets)
            prev_street_checked = bool(street >= 2 and (street - 1) not in self._hand_aggression_streets)
            max_callable_pot = self._compute_max_callable_pot(num_opp, can_check, to_call, p_stack)
        else:
            prior_aggression = 0
            preflop_raised = False
            prev_street_checked = False
            max_callable_pot = None

        state = (
            tuple(player_cards), tuple(board_cards), num_opp, can_check, pot, to_call,
            p_stack, tuple(opp_stacks), prior_aggression, preflop_raised,
            prev_street_checked, max_callable_pot,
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
                    ),
                    daemon=True,
                ).start()
            else:
                self._set_action_display("--", 0.0, "--", None)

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
            ('analysis', (expected_state, action_text, wr, hand_desc, color_key, sizing_override, effective_wr))
        )

        if action is not None:
            norm = _normalize_visible_cards(player_cards + board_cards)
            norm_player = norm[:len(player_cards)]
            norm_board = norm[len(player_cards):]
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
                spr=dec['stack_info'].get('spr'),
                effective_wr=effective_wr,
                prior_aggression=prior_aggression,
            )


if __name__ == '__main__':
    PokerPopupApp().run()
