"""
blackjack_automation.py — Primitives Windows (SendInput) et automatisation sécurisée des clics Blackjack.

Aucune dépendance externe : utilise uniquement ctypes (user32.dll) et la stdlib.
Inclut des garde-fous : arrêt d'urgence via touche Échap (ESC), coin haut-gauche (0..5, 0..5),
événement d'annulation thread-safe et exclusion des rectangles de l'overlay.
"""

import ctypes
from ctypes import wintypes
import random
import threading
import time

from blackjack_engine import decompose_bet_into_chips

_INPUT_MOUSE = 0
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_VK_ESCAPE = 0x1B

_ULONG_PTR = ctypes.c_size_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


def _native_move_cursor(x: int, y: int) -> None:
    """Déplace le curseur souris Windows sans cliquer."""
    ctypes.windll.user32.SetCursorPos(int(x), int(y))


def _get_screen_size() -> tuple[int, int]:
    """Retourne les dimensions de l'écran principal (largeur, hauteur)."""
    try:
        user32 = ctypes.windll.user32
        w = int(user32.GetSystemMetrics(0))
        h = int(user32.GetSystemMetrics(1))
        if w >= 320 and h >= 240:
            return w, h
    except Exception:
        pass
    return 1920, 1080


def _check_failsafe_state(
    abort_event: threading.Event | None = None,
    use_os_failsafe: bool = True,
) -> str | None:
    """Vérifie événement d'arrêt, touche ESC et coin haut-gauche."""
    if abort_event is not None and abort_event.is_set():
        return "Arrêt demandé"
    if use_os_failsafe:
        if is_escape_pressed():
            if abort_event is not None:
                abort_event.set()
            return "Arrêt d'urgence (ESC)"
        if is_corner_failsafe():
            if abort_event is not None:
                abort_event.set()
            return "Arrêt d'urgence (coin écran)"
    return None


def humanized_move_and_wait(
    target_x: int,
    target_y: int,
    pre_click_delay_ms: int = 2000,
    random_mouse_move: bool = True,
    move_fn=None,
    abort_event: threading.Event | None = None,
    use_os_failsafe: bool = True,
) -> tuple[bool, str]:
    """
    Effectue des mouvements aléatoires fluides (courbes de Bézier) sans entrer
    dans le coin (0..5, 0..5), puis attend la fin du délai total avant le clic.
    """
    reason = _check_failsafe_state(abort_event, use_os_failsafe)
    if reason is not None:
        return False, reason

    tx, ty = int(round(target_x)), int(round(target_y))
    total_sec = max(0.0, float(pre_click_delay_ms) / 1000.0)
    if not random_mouse_move and total_sec <= 0.0:
        return True, ""

    t_start = time.monotonic()

    if random_mouse_move:
        mover = move_fn or _native_move_cursor
        sw, sh = _get_screen_size()
        min_x, min_y = 40, 40
        max_x, max_y = max(41, sw - 40), max(41, sh - 40)

        def _clamp(px: float, py: float) -> tuple[int, int]:
            return (
                max(min_x, min(max_x, int(round(px)))),
                max(min_y, min(max_y, int(round(py)))),
            )

        if move_fn is None:
            try:
                sx, sy = get_cursor_pos()
            except Exception:
                sx, sy = tx - random.randint(45, 160), ty - random.randint(35, 120)
        else:
            sx = tx - random.randint(45, 160)
            sy = ty - random.randint(35, 120)
        sx, sy = _clamp(sx, sy)

        n_waypoints = random.choice((1, 2))
        waypoints: list[tuple[int, int]] = []
        for idx in range(n_waypoints):
            frac = (idx + 1) / (n_waypoints + 1)
            bx = sx + (tx - sx) * frac
            by = sy + (ty - sy) * frac
            waypoints.append(_clamp(bx + random.randint(-180, 180), by + random.randint(-120, 120)))

        anchors = [(sx, sy)] + waypoints + [(tx, ty)]
        n_segs = len(anchors) - 1
        move_sec = total_sec * random.uniform(0.65, 0.80) if total_sec > 0.0 else 0.16

        for seg_idx in range(n_segs):
            p0x, p0y = anchors[seg_idx]
            p2x, p2y = anchors[seg_idx + 1]
            cx, cy = _clamp(
                0.5 * (p0x + p2x) + random.randint(-100, 100),
                0.5 * (p0y + p2y) + random.randint(-80, 80),
            )
            seg_sec = move_sec / n_segs
            steps = max(8, min(40, int(round(seg_sec / 0.02))))
            step_sec = seg_sec / steps
            is_last_seg = (seg_idx == n_segs - 1)

            for s in range(1, steps + 1):
                reason = _check_failsafe_state(abort_event, use_os_failsafe)
                if reason is not None:
                    return False, reason

                u = s / steps
                e = u * u * (3.0 - 2.0 * u)
                inv = 1.0 - e
                bx = inv * inv * p0x + 2.0 * inv * e * cx + e * e * p2x
                by = inv * inv * p0y + 2.0 * inv * e * cy + e * e * p2y

                if is_last_seg and s == steps:
                    px, py = tx, ty
                else:
                    px, py = _clamp(bx + random.randint(-2, 2), by + random.randint(-2, 2))

                try:
                    mover(px, py)
                except Exception as exc:
                    return False, f"Erreur mouvement souris ({px}, {py}) : {exc}"

                rem_step = step_sec
                while rem_step > 0.0:
                    reason = _check_failsafe_state(abort_event, use_os_failsafe)
                    if reason is not None:
                        return False, reason
                    chunk = min(0.02, rem_step)
                    time.sleep(chunk)
                    rem_step -= chunk

        reason = _check_failsafe_state(abort_event, use_os_failsafe)
        if reason is not None:
            return False, reason
        try:
            mover(tx, ty)
        except Exception as exc:
            return False, f"Erreur mouvement final ({tx}, {ty}) : {exc}"

    while True:
        reason = _check_failsafe_state(abort_event, use_os_failsafe)
        if reason is not None:
            return False, reason
        rem = total_sec - (time.monotonic() - t_start)
        if rem <= 0.0:
            break
        time.sleep(min(0.02, rem))

    return True, ""


def _native_left_click(x: int, y: int) -> None:
    """Déplace le curseur en (x, y) et envoie un clic gauche Windows via SendInput."""
    user32 = ctypes.windll.user32
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.015)

    down = _INPUT(
        type=_INPUT_MOUSE,
        union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTDOWN, 0, 0)),
    )
    up = _INPUT(
        type=_INPUT_MOUSE,
        union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTUP, 0, 0)),
    )
    arr = (_INPUT * 2)(down, up)
    sent = user32.SendInput(2, arr, ctypes.sizeof(_INPUT))
    if sent != 2:
        raise OSError(f"SendInput n'a envoyé que {sent}/2 événements")


def is_escape_pressed() -> bool:
    """Retourne True si la touche Échap (ESC) est actuellement enfoncée."""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(_VK_ESCAPE) & 0x8000)
    except Exception:
        return False


def get_cursor_pos() -> tuple[int, int]:
    """Retourne la position actuelle du curseur écran (x, y)."""
    pt = wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def is_corner_failsafe() -> bool:
    """Garde-fou coin haut-gauche : retourne True si la souris est dans (0..5, 0..5)."""
    try:
        x, y = get_cursor_pos()
        return x <= 5 and y <= 5
    except Exception:
        return False


def point_in_any_rect(
    x: int,
    y: int,
    rects: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...],
) -> bool:
    """Vérifie si le point (x, y) tombe dans l'un des rectangles d'exclusion."""
    for x0, y0, x1, y1 in (rects or ()):
        if int(x0) <= x <= int(x1) and int(y0) <= y <= int(y1):
            return True
    return False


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
    ):
        self.click_delay_ms = max(20, int(click_delay_ms))
        self.chip_select_delay_ms = max(20, int(chip_select_delay_ms))
        self.chip_place_delay_ms = max(20, int(chip_place_delay_ms))
        self.clear_delay_ms = max(20, int(clear_delay_ms))
        self._click_fn = click_fn or _native_left_click
        self._use_os_failsafe = (click_fn is None) if use_os_failsafe is None else bool(use_os_failsafe)
        if click_fn is None:
            self.pre_click_delay_ms = 2000 if pre_click_delay_ms is None else max(0, int(pre_click_delay_ms))
            self.random_mouse_move = True if random_mouse_move is None else bool(random_mouse_move)
        else:
            self.pre_click_delay_ms = 0 if pre_click_delay_ms is None else max(0, int(pre_click_delay_ms))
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

        if self.pre_click_delay_ms > 0 or self.random_mouse_move:
            ok, reason = humanized_move_and_wait(
                ix,
                iy,
                pre_click_delay_ms=self.pre_click_delay_ms,
                random_mouse_move=self.random_mouse_move,
                move_fn=self._move_fn,
                abort_event=abort_event,
                use_os_failsafe=self._use_os_failsafe,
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
    ) -> tuple[bool, str]:
        """Clique au centre d'un bouton détecté."""
        if not button_info or not button_info.get('center'):
            return False, "Bouton introuvable"
        if not button_info.get('enabled', True):
            return False, f"Bouton '{button_info.get('label', '?')}' désactivé"
        cx, cy = button_info['center']
        ok, msg = self.click_point(cx, cy, excluded_rects=excluded_rects, abort_event=abort_event, wait_ms=wait_ms)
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
            )
            if not ok:
                return False, msg

        plan = decompose_bet_into_chips(needed, denoms)
        if not plan:
            return False, "Impossible de décomposer la mise en jetons"

        spot_x, spot_y = bet_spot['center']
        desc_parts: list[str] = []
        for chip_val, count in plan:
            chip_info = chips.get(chip_val)
            if not chip_info or not chip_info.get('center'):
                return False, f"Jeton {chip_val} introuvable"
            cx, cy = chip_info['center']
            ok, msg = self.click_point(
                cx,
                cy,
                excluded_rects=excluded_rects,
                abort_event=abort_event,
                wait_ms=self.chip_select_delay_ms,
            )
            if not ok:
                return False, msg

            for _ in range(count):
                ok, msg = self.click_point(
                    spot_x,
                    spot_y,
                    excluded_rects=excluded_rects,
                    abort_event=abort_event,
                    wait_ms=self.chip_place_delay_ms,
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

        dx, dy = deal_btn['center']
        deal_ok, deal_msg = self.click_point(
            dx,
            dy,
            excluded_rects=excluded_rects,
            abort_event=abort_event,
        )
        if not deal_ok:
            return False, f"{bet_msg} ; échec Distribuer : {deal_msg}"
        return True, f"{bet_msg} \u2192 Distribuer cliqué"
