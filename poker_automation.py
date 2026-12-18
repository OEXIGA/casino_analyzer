"""
poker_automation.py — Automatisation sécurisée des clics Poker (mode prudent sans all-in volontaire).

Réutilise les primitives Windows SendInput, mouvements non linéaires et garde-fous
(ESC, coin écran, exclusions) de mouse_automation.py.
"""

import threading
import time

from mouse_automation import (
    _native_left_click,
    humanized_move_and_wait,
    is_corner_failsafe,
    is_escape_pressed,
    pick_click_point,
    point_in_any_rect,
)

_SAFE_RAISE_PRESETS = ('size_min', 'size_half', 'size_pot')


class PokerAutomator:
    """Orchestrateur de clics Poker avec garde-fous contre tout all-in volontaire."""

    def __init__(
        self,
        click_delay_ms: int = 150,
        preset_delay_ms: int = 180,
        click_fn=None,
        use_os_failsafe: bool | None = None,
        pre_click_delay_ms: int | None = None,
        random_mouse_move: bool | None = None,
        move_fn=None,
        pre_click_delay_max_ms: int | None = None,
    ):
        self.click_delay_ms = max(20, int(click_delay_ms))
        self.preset_delay_ms = max(20, int(preset_delay_ms))
        self._click_fn = click_fn or _native_left_click
        self._use_os_failsafe = (click_fn is None) if use_os_failsafe is None else bool(use_os_failsafe)
        if click_fn is None:
            self.pre_click_delay_ms = 2000 if pre_click_delay_ms is None else max(0, int(pre_click_delay_ms))
            default_max = 5000 if pre_click_delay_ms is None else self.pre_click_delay_ms
            self.pre_click_delay_max_ms = (
                default_max
                if pre_click_delay_max_ms is None
                else max(self.pre_click_delay_ms, int(pre_click_delay_max_ms))
            )
            self.random_mouse_move = True if random_mouse_move is None else bool(random_mouse_move)
        else:
            self.pre_click_delay_ms = 0 if pre_click_delay_ms is None else max(0, int(pre_click_delay_ms))
            self.pre_click_delay_max_ms = (
                self.pre_click_delay_ms
                if pre_click_delay_max_ms is None
                else max(self.pre_click_delay_ms, int(pre_click_delay_max_ms))
            )
            self.random_mouse_move = (move_fn is not None) if random_mouse_move is None else bool(random_mouse_move)
        self._move_fn = move_fn

    def _check_abort(self, abort_event: threading.Event | None) -> str | None:
        if abort_event is not None and abort_event.is_set():
            return "Arrêt demandé"
        if self._use_os_failsafe:
            if is_escape_pressed():
                if abort_event is not None:
                    abort_event.set()
                return "Arrêt d'urgence (ESC)"
            if is_corner_failsafe():
                if abort_event is not None:
                    abort_event.set()
                return "Arrêt d'urgence (coin écran)"
        return None

    def _sleep_interruptible(self, delay_ms: int, abort_event: threading.Event | None) -> str | None:
        remaining = max(0.0, float(delay_ms) / 1000.0)
        while remaining > 0.0:
            reason = self._check_abort(abort_event)
            if reason is not None:
                return reason
            step = min(0.02, remaining)
            time.sleep(step)
            remaining -= step
        return self._check_abort(abort_event)

    def click_point(
        self,
        x: int,
        y: int,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
        wait_ms: int | None = None,
        fast_mode: bool = False,
    ) -> tuple[bool, str]:
        """Clique en (x, y) après vérification des garde-fous et des zones exclues."""
        reason = self._check_abort(abort_event)
        if reason is not None:
            return False, reason

        ix, iy = int(round(x)), int(round(y))
        if ix < 0 or iy < 0:
            return False, f"Coordonnées invalides ({ix}, {iy})"
        if point_in_any_rect(ix, iy, excluded_rects):
            return False, f"Clic refusé sur l'overlay ({ix}, {iy})"

        if self.pre_click_delay_ms > 0 or self.pre_click_delay_max_ms > 0 or self.random_mouse_move:
            ok, reason = humanized_move_and_wait(
                ix,
                iy,
                pre_click_delay_ms=self.pre_click_delay_ms,
                random_mouse_move=self.random_mouse_move,
                move_fn=self._move_fn,
                abort_event=abort_event,
                use_os_failsafe=self._use_os_failsafe,
                pre_click_delay_max_ms=self.pre_click_delay_max_ms,
                fast_mode=fast_mode,
            )
            if not ok:
                return False, reason

        try:
            self._click_fn(ix, iy)
        except Exception as exc:
            return False, f"Erreur clic ({ix}, {iy}) : {exc}"

        delay = self.click_delay_ms if wait_ms is None else int(wait_ms)
        reason = self._sleep_interruptible(delay, abort_event)
        if reason is not None:
            return False, reason
        return True, f"Clic ({ix}, {iy})"

    def click_button(
        self,
        button_info: dict | None,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
        wait_ms: int | None = None,
        fast_mode: bool = False,
    ) -> tuple[bool, str]:
        """Clique au centre d'un bouton Poker activé."""
        if not button_info or not button_info.get('center'):
            return False, "Bouton introuvable"
        if not button_info.get('enabled', True):
            return False, f"Bouton '{button_info.get('label', '?')}' désactivé"
        pt = pick_click_point(button_info, randomize=self.random_mouse_move)
        if pt is None:
            return False, "Bouton introuvable"
        cx, cy = pt
        ok, msg = self.click_point(
            cx,
            cy,
            excluded_rects=excluded_rects,
            abort_event=abort_event,
            wait_ms=wait_ms,
            fast_mode=fast_mode,
        )
        if not ok:
            return False, msg
        return True, f"Bouton '{button_info.get('label', '?')}' cliqué"

    def _select_safe_preset(
        self,
        recommended_preset: str | None,
        buttons: dict[str, dict],
        pot: int | None,
        player_stack: int | None,
        allow_all_in: bool,
    ) -> str | None:
        """Choisit un préréglage sûr (jamais 'size_max' quand allow_all_in=False)."""
        preset = recommended_preset if recommended_preset in _SAFE_RAISE_PRESETS else 'size_half'
        if not allow_all_in and player_stack is not None and player_stack > 0 and pot is not None:
            if preset == 'size_pot' and pot >= 0.85 * player_stack:
                preset = 'size_half'
            if preset == 'size_half' and 0.5 * pot >= 0.85 * player_stack:
                preset = 'size_min'

        # Cherche le préréglage activé le plus sûr sans jamais monter au-dessus du choix prudent
        order = {
            'size_pot': ('size_pot', 'size_half', 'size_min'),
            'size_half': ('size_half', 'size_min'),
            'size_min': ('size_min',),
        }[preset]
        for key in order:
            btn = buttons.get(key)
            if btn and btn.get('center') and btn.get('enabled'):
                return key
        return None

    def execute_action(
        self,
        action: str | None,
        buttons: dict[str, dict],
        pot: int | None = None,
        player_stack: int | None = None,
        to_call: int | None = None,
        allow_all_in: bool = False,
        recommended_preset: str | None = None,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
        allow_short_stack_push: bool = False,
    ) -> tuple[bool, str]:
        """Exécute l'action Poker recommandée en respectant le mode prudent sans all-in volontaire."""
        if not action:
            return False, "Aucune action recommandée"
        if not buttons:
            return False, "Boutons introuvables"

        can_shove = bool(allow_all_in or allow_short_stack_push)
        act = str(action).upper().strip()
        if act == 'ALL-IN' and not can_shove:
            act = 'RAISE FORT'

        check_btn = buttons.get('check')
        fold_btn = buttons.get('fold')
        call_btn = buttons.get('call')
        all_in_call_btn = buttons.get('all_in_call')
        raise_btn = buttons.get('raise')

        # Ne jamais se coucher quand Parole est gratuit
        if act == 'FOLD' and check_btn and check_btn.get('enabled') and to_call in (None, 0):
            act = 'CHECK'

        if act == 'FOLD':
            return self.click_button(fold_btn, excluded_rects=excluded_rects, abort_event=abort_event)

        if act == 'CHECK':
            return self.click_button(check_btn, excluded_rects=excluded_rects, abort_event=abort_event)

        if act == 'CALL':
            if call_btn and call_btn.get('enabled'):
                return self.click_button(call_btn, excluded_rects=excluded_rects, abort_event=abort_event)
            if all_in_call_btn and all_in_call_btn.get('enabled'):
                return self.click_button(all_in_call_btn, excluded_rects=excluded_rects, abort_event=abort_event)
            if check_btn and check_btn.get('enabled'):
                return self.click_button(check_btn, excluded_rects=excluded_rects, abort_event=abort_event)
            return False, "Bouton Suivre indisponible"

        if act == 'ALL-IN' and can_shove:
            if raise_btn and raise_btn.get('enabled'):
                max_btn = buttons.get('size_max')
                has_max = bool(max_btn and max_btn.get('center') and max_btn.get('enabled'))
                if has_max:
                    p_ok, p_msg = self.click_button(
                        max_btn,
                        excluded_rects=excluded_rects,
                        abort_event=abort_event,
                        wait_ms=self.preset_delay_ms,
                    )
                    if not p_ok:
                        return False, p_msg
                r_ok, r_msg = self.click_button(
                    raise_btn,
                    excluded_rects=excluded_rects,
                    abort_event=abort_event,
                    fast_mode=has_max,
                )
                if not r_ok:
                    return False, r_msg
                return (True, f"Push/Fold Max → {r_msg}") if has_max else (True, r_msg)
            if all_in_call_btn and all_in_call_btn.get('enabled'):
                return self.click_button(all_in_call_btn, excluded_rects=excluded_rects, abort_event=abort_event)
            if call_btn and call_btn.get('enabled'):
                return self.click_button(call_btn, excluded_rects=excluded_rects, abort_event=abort_event)
            return False, "Bouton Tapis indisponible"

        if act in ('RAISE', 'RAISE FORT'):
            if raise_btn and raise_btn.get('enabled'):
                preset_key = self._select_safe_preset(
                    recommended_preset,
                    buttons,
                    pot=pot,
                    player_stack=player_stack,
                    allow_all_in=allow_all_in,
                )
                raise_amt = raise_btn.get('amount')
                too_big_without_preset = (
                    not allow_all_in
                    and player_stack is not None
                    and player_stack > 0
                    and raise_amt is not None
                    and raise_amt >= 0.85 * player_stack
                    and preset_key is None
                )
                min_is_all_in = (
                    not allow_all_in
                    and player_stack is not None
                    and player_stack > 0
                    and to_call is not None
                    and to_call >= 0.85 * player_stack
                )
                if too_big_without_preset or min_is_all_in:
                    if check_btn and check_btn.get('enabled'):
                        return self.click_button(check_btn, excluded_rects=excluded_rects, abort_event=abort_event)
                    if call_btn and call_btn.get('enabled'):
                        return self.click_button(call_btn, excluded_rects=excluded_rects, abort_event=abort_event)
                    return False, "Relance bloquée (risque all-in)"

                if preset_key is not None:
                    p_ok, p_msg = self.click_button(
                        buttons[preset_key],
                        excluded_rects=excluded_rects,
                        abort_event=abort_event,
                        wait_ms=self.preset_delay_ms,
                    )
                    if not p_ok:
                        return False, p_msg

                r_ok, r_msg = self.click_button(
                    raise_btn,
                    excluded_rects=excluded_rects,
                    abort_event=abort_event,
                    fast_mode=(preset_key is not None),
                )
                if not r_ok:
                    return False, r_msg
                if preset_key is not None:
                    return True, f"Préréglage '{buttons[preset_key]['label']}' → {r_msg}"
                return True, r_msg

            # Repli si Relancer indisponible
            if call_btn and call_btn.get('enabled'):
                return self.click_button(call_btn, excluded_rects=excluded_rects, abort_event=abort_event)
            if all_in_call_btn and all_in_call_btn.get('enabled'):
                return self.click_button(all_in_call_btn, excluded_rects=excluded_rects, abort_event=abort_event)
            if check_btn and check_btn.get('enabled'):
                return self.click_button(check_btn, excluded_rects=excluded_rects, abort_event=abort_event)
            return False, "Bouton Relancer indisponible"

        return False, f"Action inconnue : {act}"
