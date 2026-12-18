"""
draw_poker_automation.py — Automatisation sécurisée des clics Draw Poker.

Règles métier & sécurité :
  • N'interagit JAMAIS avec la mise (champ texte MISE, ½, 2×, Max, Manuel, Auto).
  • Ne clique sur une carte que si son état HOLD actuel diffère de keep_flags[i]
    (afin de ne jamais décocher par erreur une carte déjà sélectionnée).
  • Garde-fous complets : arrêt d'urgence via ESC, coin (0..5, 0..5), abort_event
    et exclusion des fenêtres de l'overlay.
"""

import threading
import time

from blackjack_automation import (
    _native_left_click,
    humanized_move_and_wait,
    is_corner_failsafe,
    is_escape_pressed,
    pick_click_point,
    point_in_any_rect,
)


class DrawPokerAutomator:
    """Orchestrateur de clics pour le Draw Poker (Deal + sélection HOLD + Draw)."""

    def __init__(
        self,
        click_delay_ms: int = 130,
        card_click_delay_ms: int = 110,
        draw_delay_ms: int = 220,
        dry_run: bool = False,
        click_fn=None,
        use_os_failsafe: bool | None = None,
        pre_click_delay_ms: int | None = None,
        random_mouse_move: bool | None = None,
        move_fn=None,
        pre_click_delay_max_ms: int | None = None,
    ):
        self.click_delay_ms = max(20, int(click_delay_ms))
        self.card_click_delay_ms = max(20, int(card_click_delay_ms))
        self.draw_delay_ms = max(40, int(draw_delay_ms))
        self.dry_run = bool(dry_run)
        self.recorded_clicks: list[tuple[int, int]] = []
        self.recorded_moves: list[tuple[int, int]] = []
        if click_fn is not None:
            self._click_fn = click_fn
        elif self.dry_run:
            self._click_fn = self._record_dry_click
        else:
            self._click_fn = _native_left_click

        is_live = (not self.dry_run) and (click_fn is None)
        self._use_os_failsafe = is_live if use_os_failsafe is None else bool(use_os_failsafe)
        if is_live:
            self.pre_click_delay_ms = 2000 if pre_click_delay_ms is None else max(0, int(pre_click_delay_ms))
            default_max = 5000 if pre_click_delay_ms is None else self.pre_click_delay_ms
            self.pre_click_delay_max_ms = (
                default_max
                if pre_click_delay_max_ms is None
                else max(self.pre_click_delay_ms, int(pre_click_delay_max_ms))
            )
            self.random_mouse_move = True if random_mouse_move is None else bool(random_mouse_move)
            self._move_fn = move_fn
        else:
            self.pre_click_delay_ms = 0 if pre_click_delay_ms is None else max(0, int(pre_click_delay_ms))
            self.pre_click_delay_max_ms = (
                self.pre_click_delay_ms
                if pre_click_delay_max_ms is None
                else max(self.pre_click_delay_ms, int(pre_click_delay_max_ms))
            )
            self.random_mouse_move = (move_fn is not None) if random_mouse_move is None else bool(random_mouse_move)
            self._move_fn = move_fn if move_fn is not None else (
                self._record_dry_move if self.dry_run else None
            )

    def _record_dry_click(self, x: int, y: int) -> None:
        self.recorded_clicks.append((int(x), int(y)))

    def _record_dry_move(self, x: int, y: int) -> None:
        self.recorded_moves.append((int(x), int(y)))

    def _check_safe(self, abort_event: threading.Event | None = None) -> tuple[bool, str]:
        if abort_event is not None and abort_event.is_set():
            return False, "Arrêt demandé"
        if self._use_os_failsafe:
            if is_escape_pressed():
                if abort_event is not None:
                    abort_event.set()
                return False, "Arrêt d'urgence (ESC)"
            if is_corner_failsafe():
                if abort_event is not None:
                    abort_event.set()
                return False, "Arrêt d'urgence (coin écran)"
        return True, ""

    def _sleep_safe(self, ms: int, abort_event: threading.Event | None = None) -> tuple[bool, str]:
        remaining = max(0.0, float(ms) / 1000.0)
        while remaining > 0.0:
            ok, reason = self._check_safe(abort_event)
            if not ok:
                return False, reason
            step = min(0.025, remaining)
            time.sleep(step)
            remaining -= step
        return self._check_safe(abort_event)

    def click_point(
        self,
        x: int,
        y: int,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
        delay_after_ms: int | None = None,
        fast_mode: bool = False,
    ) -> tuple[bool, str]:
        """Clique en (x, y) après validation des garde-fous et exclusion de l'overlay."""
        ok, reason = self._check_safe(abort_event)
        if not ok:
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

        wait_ms = self.click_delay_ms if delay_after_ms is None else int(delay_after_ms)
        ok, reason = self._sleep_safe(wait_ms, abort_event)
        if not ok:
            return False, reason
        return True, f"Clic ({ix}, {iy})"

    def click_button(
        self,
        button_info: dict | None,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
        delay_after_ms: int | None = None,
        fast_mode: bool = False,
    ) -> tuple[bool, str]:
        """Clique au centre d'un bouton détecté et actif."""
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
            delay_after_ms=delay_after_ms,
            fast_mode=fast_mode,
        )
        if not ok:
            return False, msg
        return True, f"Bouton '{button_info.get('label', '?')}' cliqué"

    def click_deal(
        self,
        deal_btn: dict | None,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
    ) -> tuple[bool, str]:
        """Clique sur le bouton Distribuer (Deal) sans jamais modifier la mise."""
        return self.click_button(
            deal_btn,
            excluded_rects=excluded_rects,
            abort_event=abort_event,
            delay_after_ms=self.click_delay_ms,
        )

    def play_draw_hand(
        self,
        keep_flags: tuple[bool, ...] | list[bool],
        card_boxes: list[dict],
        draw_btn: dict | None,
        excluded_rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] = (),
        abort_event: threading.Event | None = None,
    ) -> tuple[bool, str, dict]:
        """
        Ajuste les sélections HOLD des 5 cartes pour correspondre à keep_flags,
        puis clique sur Tirer les cartes (Draw).
        """
        meta = {'toggled_cards': [], 'draw_clicked': False}
        if len(keep_flags) != 5 or len(card_boxes) != 5:
            return False, "5 cartes requises pour le tirage", meta
        if not draw_btn or not draw_btn.get('center'):
            return False, "Bouton Draw introuvable", meta
        if not draw_btn.get('enabled', True):
            return False, "Bouton Draw désactivé", meta

        first_click_done = False
        for idx in range(5):
            card_pt = pick_click_point(card_boxes[idx], randomize=self.random_mouse_move)
            if card_pt is None:
                return False, f"Centre carte #{idx + 1} introuvable", meta
            want_hold = bool(keep_flags[idx])
            is_held = bool(card_boxes[idx].get('held', False))
            if is_held != want_hold:
                ok, msg = self.click_point(
                    card_pt[0],
                    card_pt[1],
                    excluded_rects=excluded_rects,
                    abort_event=abort_event,
                    delay_after_ms=self.card_click_delay_ms,
                    fast_mode=first_click_done,
                )
                if not ok:
                    return False, msg, meta
                first_click_done = True
                meta['toggled_cards'].append(idx + 1)

        pre_draw_wait = self.draw_delay_ms if meta['toggled_cards'] else min(80, self.draw_delay_ms)
        ok, reason = self._sleep_safe(pre_draw_wait, abort_event)
        if not ok:
            return False, reason, meta

        ok, msg = self.click_button(
            draw_btn,
            excluded_rects=excluded_rects,
            abort_event=abort_event,
            delay_after_ms=self.click_delay_ms,
            fast_mode=first_click_done,
        )
        if not ok:
            return False, msg, meta
        meta['draw_clicked'] = True

        toggled_txt = ",".join(f"#{i}" for i in meta['toggled_cards']) if meta['toggled_cards'] else "aucune"
        kept_txt = ",".join(f"#{i + 1}" for i, k in enumerate(keep_flags) if k) or "aucune"
        return True, f"Draw OK (gardées: {kept_txt} | cliquées: {toggled_txt})", meta
