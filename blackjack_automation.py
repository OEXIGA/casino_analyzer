"""
blackjack_automation.py — Automatisation sécurisée des clics Blackjack.

Réutilise les primitives Windows SendInput, mouvements non linéaires et garde-fous
partagés de mouse_automation.py (et les réexporte par rétrocompatibilité).
"""

import threading
import time

from blackjack_engine import decompose_bet_into_chips
from mouse_automation import (
    _check_failsafe_state,
    _get_screen_size,
    _native_left_click,
    _native_move_cursor,
    get_cursor_pos,
    humanized_move_and_wait,
    is_corner_failsafe,
    is_escape_pressed,
    pick_click_point,
    point_in_any_rect,
)


class BlackjackAutomator:
    """Orchestrateur de clics et de placement de mise en jetons pour le Blackjack."""

    def __init__(
        self,
        click_delay_ms: int = 140,
        chip_select_delay_ms: int = 120,
        chip_place_delay_ms: int = 110,
        clear_delay_ms: int = 200,
        click_fn=None,
        use_os_failsafe: bool | None = None,
        pre_click_delay_ms: int | None = None,
        random_mouse_move: bool | None = None,
        move_fn=None,
        pre_click_delay_max_ms: int | None = None,
    ):
        self.click_delay_ms = max(20, int(click_delay_ms))
        self.chip_select_delay_ms = max(20, int(chip_select_delay_ms))
        self.chip_place_delay_ms = max(20, int(chip_place_delay_ms))
        self.clear_delay_ms = max(20, int(clear_delay_ms))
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
        """Clique au centre d'un bouton détecté."""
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

    def place_bet(
        self,
        target_bet: int,
        current_bet: int,
        chips: dict[int, dict],
        bet_spot: dict | None,
        clear_btn: dict | None = None,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Place la mise cible sur `MISE` en sélectionnant les jetons nécessaires."""
        target = int(target_bet)
        cur = max(0, int(current_bet or 0))
        if target <= 0:
            return False, "Mise cible nulle"
        if cur == target:
            return True, f"Mise déjà à {target}"
        if bet_spot is None or not bet_spot.get('center'):
            return False, "Zone MISE introuvable"
        if not chips:
            return False, "Jetons introuvables"

        denoms = sorted(int(k) for k in chips.keys() if int(k) > 0)
        clear_available = bool(clear_btn and clear_btn.get('center') and clear_btn.get('enabled', False))

        need_clear = False
        needed = target - cur

        if cur > target:
            if not clear_available:
                return False, "Bouton Effacer indisponible"
            need_clear = True
            needed = target
        elif 0 < cur < target:
            plan_delta = decompose_bet_into_chips(target - cur, denoms)
            sum_delta = sum(v * c for v, c in plan_delta)
            clicks_delta = sum(c for _, c in plan_delta) + len(plan_delta)

            plan_full = decompose_bet_into_chips(target, denoms)
            sum_full = sum(v * c for v, c in plan_full)
            clicks_full = 1 + sum(c for _, c in plan_full) + len(plan_full)

            if clear_available and ((sum_delta != (target - cur) and sum_full == target) or (clicks_full < clicks_delta)):
                need_clear = True
                needed = target

        if need_clear:
            ok, msg = self.click_button(
                clear_btn,
                excluded_rects=excluded_rects,
                abort_event=abort_event,
                wait_ms=self.clear_delay_ms,
                fast_mode=True,
            )
            if not ok:
                return False, msg

        plan = decompose_bet_into_chips(needed, denoms)
        if not plan:
            return False, "Impossible de décomposer la mise en jetons"

        desc_parts: list[str] = []
        for chip_val, count in plan:
            chip_info = chips.get(chip_val)
            chip_pt = pick_click_point(chip_info, randomize=self.random_mouse_move)
            if chip_pt is None:
                return False, f"Jeton {chip_val} introuvable"
            cx, cy = chip_pt
            ok, msg = self.click_point(
                cx,
                cy,
                excluded_rects=excluded_rects,
                abort_event=abort_event,
                wait_ms=self.chip_select_delay_ms,
                fast_mode=True,
            )
            if not ok:
                return False, msg

            for _ in range(count):
                spot_pt = pick_click_point(bet_spot, randomize=self.random_mouse_move)
                if spot_pt is None:
                    return False, "Zone MISE introuvable"
                spot_x, spot_y = spot_pt
                ok, msg = self.click_point(
                    spot_x,
                    spot_y,
                    excluded_rects=excluded_rects,
                    abort_event=abort_event,
                    wait_ms=self.chip_place_delay_ms,
                    fast_mode=True,
                )
                if not ok:
                    return False, msg
            desc_parts.append(f"{count}x{chip_val}")

        desc = " + ".join(desc_parts)
        return True, f"Mise {target} placée ({desc})"

    def place_bet_and_deal(
        self,
        target_bet: int,
        current_bet: int,
        chips: dict[int, dict],
        bet_spot: dict | None,
        deal_btn: dict | None,
        clear_btn: dict | None = None,
        deal_delay_ms: int = 300,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Place la mise cible puis clique sur le bouton Distribuer."""
        placed_new_chips = int(current_bet or 0) != int(target_bet)
        ok, bet_msg = self.place_bet(
            target_bet=target_bet,
            current_bet=current_bet,
            chips=chips,
            bet_spot=bet_spot,
            clear_btn=clear_btn,
            excluded_rects=excluded_rects,
            abort_event=abort_event,
        )
        if not ok:
            return False, bet_msg
        if deal_btn is None or not deal_btn.get('center'):
            return False, f"{bet_msg} (bouton Distribuer introuvable)"

        reason = self._sleep_interruptible(deal_delay_ms, abort_event)
        if reason is not None:
            return False, reason

        deal_pt = pick_click_point(deal_btn, randomize=self.random_mouse_move)
        if deal_pt is None:
            return False, f"{bet_msg} (bouton Distribuer introuvable)"
        dx, dy = deal_pt
        deal_ok, deal_msg = self.click_point(
            dx,
            dy,
            excluded_rects=excluded_rects,
            abort_event=abort_event,
            fast_mode=placed_new_chips,
        )
        if not deal_ok:
            return False, f"{bet_msg} ; échec Distribuer : {deal_msg}"
        return True, f"{bet_msg} \u2192 Distribuer cliqué"
