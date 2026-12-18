"""
mouse_automation.py — Primitives Windows SendInput, garde-fous et mouvements souris non linéaires.

Partagé entre Blackjack, Poker et Draw Poker :
  • Déplacements fluides sur courbes de Bézier cubiques (~60-70 FPS) avec décalage perpendiculaire
    et dérive sinusoïdale (jamais linéaires, y compris sur les trajets rapides ou < 6 px).
  • Sélection aléatoire du point de clic à l'intérieur des éléments détectés.
  • Garde-fous : touche Échap (ESC), coin haut-gauche (0..5, 0..5), abort_event, exclusions overlay.
"""

import ctypes
from ctypes import wintypes
import math
import random
import threading
import time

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


def pick_click_point(
    target_info: dict | None,
    randomize: bool = True,
    inset_ratio: float | None = None,
) -> tuple[int, int] | None:
    """
    Choisit un point de clic à l'intérieur d'un élément détecté (bouton, carte, jeton).
    Lorsque randomize=True, élargit la zone de variation selon le type d'élément.
    """
    if not target_info:
        return None
    bbox = target_info.get('bbox')
    center = target_info.get('center')
    if center is None and bbox is not None and len(bbox) == 4:
        center = (
            int(round(0.5 * (bbox[0] + bbox[2]))),
            int(round(0.5 * (bbox[1] + bbox[3]))),
        )
    if center is None:
        return None

    cx, cy = int(round(center[0])), int(round(center[1]))
    if not randomize:
        return cx, cy

    if bbox is not None and len(bbox) == 4:
        x0 = int(round(bbox[0]))
        y0 = int(round(bbox[1]))
        x1 = int(round(bbox[2]))
        y1 = int(round(bbox[3]))
        bw = x1 - x0
        bh = y1 - y0
        if bw >= 4 and bh >= 4:
            is_chip_or_bet = bool(
                'value' in target_info
                or 'mise' in str(target_info.get('label', '')).lower()
            )
            if inset_ratio is not None:
                eff_inset = float(inset_ratio)
            elif is_chip_or_bet:
                eff_inset = 0.22
            elif 'held' in target_info:
                eff_inset = 0.14
            elif 'label' in target_info:
                # La bbox OCR ne couvre que le texte au cœur du bouton : élargir légèrement dans le bouton
                pad_x = min(10, int(round(bw * 0.18)))
                pad_y = min(5, int(round(bh * 0.30)))
                lo_x = max(0, x0 - pad_x)
                hi_x = max(lo_x, x1 + pad_x)
                lo_y = max(0, y0 - pad_y)
                hi_y = max(lo_y, y1 + pad_y)
                return random.randint(lo_x, hi_x), random.randint(lo_y, hi_y)
            else:
                eff_inset = 0.16

            mx = max(1, int(round(bw * eff_inset)))
            my = max(1, int(round(bh * eff_inset)))
            lo_x, hi_x = x0 + mx, x1 - mx
            lo_y, hi_y = y0 + my, y1 - my
            if lo_x > hi_x:
                rx = max(1, min(2, bw // 4))
                lo_x, hi_x = max(x0, cx - rx), min(x1, cx + rx)
            if lo_y > hi_y:
                ry = max(1, min(2, bh // 4))
                lo_y, hi_y = max(y0, cy - ry), min(y1, cy + ry)
            lo_x, hi_x = max(0, min(lo_x, hi_x)), max(0, max(lo_x, hi_x))
            lo_y, hi_y = max(0, min(lo_y, hi_y)), max(0, max(lo_y, hi_y))
            return random.randint(lo_x, hi_x), random.randint(lo_y, hi_y)

    return max(0, cx + random.randint(-5, 5)), max(0, cy + random.randint(-5, 5))


def humanized_move_and_wait(
    target_x: int,
    target_y: int,
    pre_click_delay_ms: int = 2000,
    random_mouse_move: bool = True,
    move_fn=None,
    abort_event: threading.Event | None = None,
    use_os_failsafe: bool = True,
    delay_jitter_ratio: float = 0.35,
    pre_click_delay_max_ms: int | None = None,
    fast_mode: bool = False,
) -> tuple[bool, str]:
    """
    Effectue un déplacement de souris fluide (~60-70 FPS) avant clic :
      - fast_mode=False : 2 à 4 mouvements aléatoires + pauses naturelles sur 2s..5s.
      - fast_mode=True  : trajet direct fluide (180..420 ms) pour les clics de mise.
    """
    reason = _check_failsafe_state(abort_event, use_os_failsafe)
    if reason is not None:
        return False, reason

    tx, ty = int(round(target_x)), int(round(target_y))
    lo_sec = max(0.0, float(pre_click_delay_ms) / 1000.0)
    hi_sec = (
        max(lo_sec, float(pre_click_delay_max_ms) / 1000.0)
        if pre_click_delay_max_ms is not None
        else lo_sec
    )
    if not random_mouse_move and lo_sec <= 0.0 and hi_sec <= 0.0:
        return True, ""

    if fast_mode:
        if lo_sec > 0.0 or hi_sec > 0.0:
            cap = hi_sec if hi_sec > 0.0 else lo_sec
            total_sec = min(cap, random.uniform(0.18, 0.42))
        else:
            total_sec = 0.0
    elif hi_sec > lo_sec:
        total_sec = random.uniform(lo_sec, hi_sec)
    elif lo_sec > 0.0 and random_mouse_move and pre_click_delay_max_ms is None:
        jitter = max(0.0, min(0.60, float(delay_jitter_ratio)))
        total_sec = lo_sec * random.uniform(1.0 - jitter, 1.0 + jitter)
    else:
        total_sec = lo_sec

    t_start = time.monotonic()
    deadline = t_start + total_sec

    def _sleep_until(end_time: float) -> str | None:
        while True:
            err = _check_failsafe_state(abort_event, use_os_failsafe)
            if err is not None:
                return err
            rem = end_time - time.monotonic()
            if rem <= 0.0:
                return None
            time.sleep(min(0.008, rem))

    timer_set = False
    winmm = None
    if total_sec > 0.0:
        try:
            winmm = ctypes.windll.winmm
            timer_set = (winmm.timeBeginPeriod(1) == 0)
        except Exception:
            winmm = None
            timer_set = False

    try:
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
                    sx, sy = tx - random.randint(50, 140), ty - random.randint(35, 110)
            else:
                sx = tx - random.randint(50, 140)
                sy = ty - random.randint(35, 110)
            sx, sy = _clamp(sx, sy)

            # 1. Construction des points de passage (direct si fast_mode, sinon 2 à 4 mouvements)
            waypoints: list[tuple[int, int]] = [(sx, sy)]
            if not fast_mode:
                n_segments = random.randint(2, 4) if total_sec >= 0.5 else 2
                for seg_idx in range(n_segments - 1):
                    px_prev, py_prev = waypoints[-1]
                    progress = (seg_idx + 1) / float(n_segments)
                    cand_x, cand_y = _clamp(
                        px_prev + (tx - px_prev) * 0.5 + random.uniform(-120.0, 120.0),
                        py_prev + (ty - py_prev) * 0.5 + random.uniform(-120.0, 120.0),
                    )
                    direct_d = math.hypot(tx - px_prev, ty - py_prev)
                    for _ in range(8):
                        blend = random.uniform(0.15, 0.85) * (0.6 + 0.4 * progress)
                        ax = px_prev + (tx - px_prev) * blend
                        ay = py_prev + (ty - py_prev) * blend
                        radius = random.uniform(75.0, 220.0)
                        angle = random.uniform(0.0, 2.0 * math.pi)
                        wx, wy = _clamp(ax + math.cos(angle) * radius, ay + math.sin(angle) * radius)
                        d_prev = math.hypot(wx - px_prev, wy - py_prev)
                        d_targ = math.hypot(tx - wx, ty - wy)
                        if d_prev >= 45.0 and d_targ >= 45.0:
                            if n_segments > 2 or (d_prev + d_targ) >= 1.35 * max(40.0, direct_d):
                                cand_x, cand_y = wx, wy
                                break
                            cand_x, cand_y = wx, wy
                    waypoints.append((cand_x, cand_y))

                if total_sec >= 1.0 and random.random() < 0.5:
                    adj_ang = random.uniform(0.0, 2.0 * math.pi)
                    adj_rad = random.uniform(14.0, 36.0)
                    ax, ay = _clamp(tx + math.cos(adj_ang) * adj_rad, ty + math.sin(adj_ang) * adj_rad)
                    if (ax, ay) != waypoints[-1] and (ax, ay) != (tx, ty):
                        waypoints.append((ax, ay))
            waypoints.append((tx, ty))

            num_segs = len(waypoints) - 1
            num_pauses = max(0, num_segs - 1)
            seg_dists = [
                math.hypot(waypoints[i + 1][0] - waypoints[i][0], waypoints[i + 1][1] - waypoints[i][1])
                for i in range(num_segs)
            ]

            if total_sec > 0.0:
                if fast_mode:
                    initial_pause = 0.0
                    final_settle = total_sec * random.uniform(0.08, 0.18)
                    seg_durations = [max(0.08, total_sec - final_settle)]
                    pause_budget = 0.0
                else:
                    initial_pause = total_sec * random.uniform(0.08, 0.16)
                    final_settle = total_sec * random.uniform(0.06, 0.14)
                    active_budget = max(0.30, total_sec - initial_pause - final_settle)
                    raw_seg_durs = [
                        random.uniform(0.10, 0.18)
                        if d < 45.0
                        else max(0.16, min(0.44, 0.14 + (d / 650.0) * random.uniform(0.75, 1.30)))
                        for d in seg_dists
                    ]
                    raw_sum = sum(raw_seg_durs) or 1.0
                    max_move_budget = active_budget * 0.58
                    if raw_sum > max_move_budget:
                        scale = max_move_budget / raw_sum
                        seg_durations = [dur * scale for dur in raw_seg_durs]
                    else:
                        seg_durations = raw_seg_durs
                    pause_budget = max(0.0, active_budget - sum(seg_durations))
            else:
                initial_pause = 0.0
                seg_durations = [0.05 / float(max(1, num_segs))] * num_segs
                pause_budget = 0.0

            if num_pauses > 0 and pause_budget > 0.0:
                p_weights = [random.uniform(0.45, 1.55) for _ in range(num_pauses)]
                p_sum = sum(p_weights)
                inter_pauses = [pause_budget * (w / p_sum) for w in p_weights]
            else:
                inter_pauses = [0.0] * num_pauses

            # 2. Petite pause initiale avant le premier mouvement
            if initial_pause > 0.0:
                err = _sleep_until(min(t_start + initial_pause, deadline - 0.02))
                if err is not None:
                    return False, err

            # 3. Exécution fluide (~60-70 FPS) de chaque mouvement avec pauses entre segments
            last_pos = (sx, sy)
            for seg_idx in range(num_segs):
                ax, ay = waypoints[seg_idx]
                bx, by = waypoints[seg_idx + 1]
                dx = float(bx - ax)
                dy = float(by - ay)
                dist = math.hypot(dx, dy)
                if dist >= 6.0:
                    nx, ny = -dy / dist, dx / dist
                    t1 = random.uniform(0.22, 0.42)
                    t2 = random.uniform(0.58, 0.78)
                    side = random.choice((-1.0, 1.0))
                    min_b1 = max(16.0, min(28.0, dist * 0.14)) if fast_mode else max(16.0, min(36.0, dist * 0.13))
                    max_b1 = (
                        max(min_b1 + 8.0, min(40.0, dist * 0.26))
                        if fast_mode
                        else max(min_b1 + 10.0, min(55.0, dist * 0.30))
                    )
                    if random.random() < 0.75:
                        b1 = side * random.uniform(min_b1, max_b1)
                        b2 = side * random.uniform(min_b1 * 0.75, max_b1 * 0.95)
                    else:
                        b1 = side * random.uniform(min_b1 * 1.35, max_b1 + 6.0)
                        b2 = -side * random.uniform(min_b1 * 0.20, abs(b1) * 0.35)
                    c1x, c1y = _clamp(ax + dx * t1 + nx * b1, ay + dy * t1 + ny * b1)
                    c2x, c2y = _clamp(ax + dx * t2 + nx * b2, ay + dy * t2 + ny * b2)
                else:
                    side = random.choice((-1.0, 1.0))
                    if dist >= 1.0:
                        nx, ny = -dy / dist, dx / dist
                        b1 = side * random.uniform(12.0, 20.0)
                        b2 = side * random.uniform(12.0, 20.0)
                        c1x, c1y = _clamp(ax + dx * 0.33 + nx * b1, ay + dy * 0.33 + ny * b1)
                        c2x, c2y = _clamp(ax + dx * 0.67 + nx * b2, ay + dy * 0.67 + ny * b2)
                    else:
                        ang1 = random.uniform(0.0, 2.0 * math.pi)
                        ang2 = ang1 + side * random.uniform(0.8, 1.4)
                        rad1 = random.uniform(12.0, 20.0)
                        rad2 = random.uniform(12.0, 20.0)
                        nx, ny = math.cos(ang1), math.sin(ang1)
                        c1x, c1y = _clamp(ax + math.cos(ang1) * rad1, ay + math.sin(ang1) * rad1)
                        c2x, c2y = _clamp(ax + math.cos(ang2) * rad2, ay + math.sin(ang2) * rad2)

                seg_move_sec = seg_durations[seg_idx]
                if total_sec > 0.0:
                    if fast_mode:
                        steps = max(10, min(28, int(round(seg_move_sec / 0.014))))
                    else:
                        steps = max(14, min(42, int(round(seg_move_sec / 0.014))))
                else:
                    steps = 8
                pace_a = random.uniform(1.6, 2.3)
                pace_b = random.uniform(1.9, 2.8)
                drift_amp = random.uniform(0.5, 2.0) if fast_mode else random.uniform(1.5, 4.5)
                drift_freq = random.uniform(1.5, 2.8)
                drift_phase = random.uniform(0.0, 2.0 * math.pi)
                seg_start_t = time.monotonic()

                for s in range(1, steps + 1):
                    err = _check_failsafe_state(abort_event, use_os_failsafe)
                    if err is not None:
                        return False, err

                    u = s / float(steps)
                    if s == steps:
                        px, py = bx, by
                    else:
                        ua = u ** pace_a
                        ub = (1.0 - u) ** pace_b
                        e = ua / (ua + ub)
                        inv = 1.0 - e
                        inv2 = inv * inv
                        e2 = e * e
                        qx = inv2 * inv * ax + 3.0 * inv2 * e * c1x + 3.0 * inv * e2 * c2x + e2 * e * bx
                        qy = inv2 * inv * ay + 3.0 * inv2 * e * c1y + 3.0 * inv * e2 * c2y + e2 * e * by
                        drift = math.sin(math.pi * u * drift_freq + drift_phase) * drift_amp * math.sin(math.pi * u)
                        qx += nx * drift
                        qy += ny * drift
                        px, py = _clamp(qx, qy)

                    try:
                        mover(px, py)
                        last_pos = (px, py)
                    except Exception as exc:
                        return False, f"Erreur mouvement souris ({px}, {py}) : {exc}"

                    target_t = seg_start_t + seg_move_sec * u
                    if total_sec > 0.0:
                        target_t = min(target_t, deadline - 0.02)
                    err = _sleep_until(target_t)
                    if err is not None:
                        return False, err

                if seg_idx < num_pauses and inter_pauses[seg_idx] > 0.0:
                    pause_end = time.monotonic() + inter_pauses[seg_idx]
                    if total_sec > 0.0:
                        pause_end = min(pause_end, deadline - 0.02)
                    err = _sleep_until(pause_end)
                    if err is not None:
                        return False, err

            err = _check_failsafe_state(abort_event, use_os_failsafe)
            if err is not None:
                return False, err
            if last_pos != (tx, ty):
                try:
                    mover(tx, ty)
                except Exception as exc:
                    return False, f"Erreur mouvement final ({tx}, {ty}) : {exc}"

        # 4. Repos immobile sur la cible jusqu'à la fin du délai aléatoire pré-clic
        if total_sec > 0.0:
            err = _sleep_until(deadline)
            if err is not None:
                return False, err
    finally:
        if timer_set and winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass

    return True, ""


def _native_left_click(x: int, y: int) -> None:
    """Déplace le curseur en (x, y) et envoie un clic gauche réaliste via SendInput."""
    user32 = ctypes.windll.user32
    user32.SetCursorPos(int(x), int(y))
    time.sleep(random.uniform(0.012, 0.028))

    down = _INPUT(
        type=_INPUT_MOUSE,
        union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTDOWN, 0, 0)),
    )
    up = _INPUT(
        type=_INPUT_MOUSE,
        union=_INPUT_UNION(mi=_MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTUP, 0, 0)),
    )
    if user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_INPUT)) != 1:
        raise OSError("SendInput LEFTDOWN a échoué")
    time.sleep(random.uniform(0.035, 0.090))
    if user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT)) != 1:
        raise OSError("SendInput LEFTUP a échoué")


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
