"""
Blackjack Analyzer - Pop-up flottante avec auto-analyse continue de l'ecran.
"""

import ctypes
from functools import lru_cache
import json
import os
import random
import re
import threading
import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw, ImageGrab, ImageTk


def _enable_dpi_awareness() -> None:
    """Active le mode DPI natif Windows (pixels physiques 1:1)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_enable_dpi_awareness()


# ==============================================================================
# 1. MOTEUR DE PROBABILITES BLACKJACK (Exact par PD + Monte Carlo 2 mains Split)
# ==============================================================================

RANK_VALUES = {
    'A': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7,
    '8': 8, '9': 9, '10': 10, 'J': 10, 'Q': 10, 'K': 10,
}
DRAW_POOL = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10)
DRAW_WEIGHTS = tuple((v, 4 / 13 if v == 10 else 1 / 13) for v in range(1, 11))


def hand_value(cards: list[int] | tuple[int, ...]) -> tuple[int, bool]:
    """Retourne (meilleur total, est_soft) pour une main d'entiers (As = 1)."""
    total = sum(cards)
    if 1 in cards and total + 10 <= 21:
        return total + 10, True
    return total, False


def _add_card(total: int, is_soft: bool, card: int) -> tuple[int, bool]:
    """Ajoute une carte (1..10) a un etat (total, is_soft) en gerant les As."""
    if card == 1 and total + 11 <= 21:
        return total + 11, True
    new_total = total + card
    if new_total > 21 and is_soft:
        return new_total - 10, False
    return new_total, is_soft


@lru_cache(maxsize=None)
def dealer_outcomes(total: int, is_soft: bool, hit_soft_17: bool = False) -> tuple[float, ...]:
    """Distribution exacte du croupier : (P(17), P(18), P(19), P(20), P(21), P(bust))."""
    if total > 21:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    if total >= 17 and not (hit_soft_17 and total == 17 and is_soft):
        idx = total - 17
        return tuple(1.0 if i == idx else 0.0 for i in range(6))
    dist = [0.0] * 6
    for card, weight in DRAW_WEIGHTS:
        nt, ns = _add_card(total, is_soft, card)
        sub = dealer_outcomes(nt, ns, hit_soft_17)
        for i in range(6):
            dist[i] += weight * sub[i]
    return tuple(dist)


@lru_cache(maxsize=None)
def ev_stand(pv: int, dealer_up: int, hit_soft_17: bool = False) -> float:
    """Esperance exacte de Stand pour une valeur joueur pv contre dealer_up."""
    if pv > 21:
        return -1.0
    dt, ds = (11, True) if dealer_up == 1 else (dealer_up, False)
    outcomes = dealer_outcomes(dt, ds, hit_soft_17)
    ev = outcomes[5]
    for i in range(5):
        dv = 17 + i
        if pv > dv:
            ev += outcomes[i]
        elif pv < dv:
            ev -= outcomes[i]
    return ev


@lru_cache(maxsize=None)
def ev_hit(total: int, is_soft: bool, dealer_up: int, hit_soft_17: bool = False) -> float:
    """Esperance exacte de Hit avec continuation optimale."""
    if total > 21:
        return -1.0
    if total == 21 and not is_soft:
        return -1.0
    ev = 0.0
    for card, weight in DRAW_WEIGHTS:
        nt, ns = _add_card(total, is_soft, card)
        if nt > 21:
            ev -= weight
        else:
            ev += weight * ev_optimal_hit_or_stand(nt, ns, dealer_up, hit_soft_17)
    return ev


@lru_cache(maxsize=None)
def ev_optimal_hit_or_stand(total: int, is_soft: bool, dealer_up: int, hit_soft_17: bool = False) -> float:
    """Esperance optimale (max entre Stand et Hit) a partir d'un etat donne."""
    if total > 21:
        return -1.0
    if total == 21:
        return ev_stand(21, dealer_up, hit_soft_17)
    return max(ev_stand(total, dealer_up, hit_soft_17), ev_hit(total, is_soft, dealer_up, hit_soft_17))


@lru_cache(maxsize=None)
def ev_double(total: int, is_soft: bool, dealer_up: int, hit_soft_17: bool = False) -> float:
    """Esperance exacte de Double (1 carte tiree, mise x2)."""
    ev = 0.0
    for card, weight in DRAW_WEIGHTS:
        nt, _ = _add_card(total, is_soft, card)
        ev += weight * (2.0 * (-1.0 if nt > 21 else ev_stand(nt, dealer_up, hit_soft_17)))
    return ev


@lru_cache(maxsize=None)
def ev_split(pair_val: int, dealer_up: int, hit_soft_17: bool = False, das: bool = True) -> float:
    """Esperance exacte de Split des 2 mains (1 carte pour les As, DAS optionnel)."""
    start_t, start_s = (11, True) if pair_val == 1 else (pair_val, False)
    single_hand_ev = 0.0
    for card, weight in DRAW_WEIGHTS:
        nt, ns = _add_card(start_t, start_s, card)
        if pair_val == 1:
            single_hand_ev += weight * ev_stand(nt, dealer_up, hit_soft_17)
        else:
            best = ev_optimal_hit_or_stand(nt, ns, dealer_up, hit_soft_17)
            if das:
                best = max(best, ev_double(nt, ns, dealer_up, hit_soft_17))
            single_hand_ev += weight * best
    return 2.0 * single_hand_ev


def should_hit(cards: list[int], dealer_up: int, hit_soft_17: bool = False) -> bool:
    """Politique optimale exacte pour savoir s'il faut continuer a tirer."""
    pv, is_soft = hand_value(cards)
    if pv >= 21:
        return False
    return ev_hit(pv, is_soft, dealer_up, hit_soft_17) > ev_stand(pv, dealer_up, hit_soft_17)


def simulate_action(action: str, player_vals: list[int], dealer_up: int, hit_soft_17: bool = False) -> int:
    """Simule une manche aleatoire (simule les 2 mains separement en cas de Split)."""
    def play_dealer() -> int:
        dh = [dealer_up]
        while True:
            dv, dsoft = hand_value(dh)
            if dv >= 17 and not (hit_soft_17 and dv == 17 and dsoft):
                return dv
            dh.append(random.choice(DRAW_POOL))

    def score_hand(pv: int, dv: int) -> int:
        if pv > 21:
            return -1
        if dv > 21 or pv > dv:
            return 1
        return -1 if pv < dv else 0

    if action == 'split':
        hands = [[player_vals[0], random.choice(DRAW_POOL)], [player_vals[1], random.choice(DRAW_POOL)]]
        if player_vals[0] != 1:
            for h in hands:
                while should_hit(h, dealer_up, hit_soft_17):
                    h.append(random.choice(DRAW_POOL))
        dv = play_dealer()
        return sum(score_hand(hand_value(h)[0], dv) for h in hands)

    if action == 'stand':
        ph = list(player_vals)
    elif action == 'double':
        ph = list(player_vals) + [random.choice(DRAW_POOL)]
    elif action == 'hit':
        ph = list(player_vals) + [random.choice(DRAW_POOL)]
        while should_hit(ph, dealer_up, hit_soft_17):
            ph.append(random.choice(DRAW_POOL))
    else:
        raise ValueError(f"Action inconnue : {action}")

    pv, _ = hand_value(ph)
    if pv > 21:
        return -2 if action == 'double' else -1
    res = score_hand(pv, play_dealer())
    return res * 2 if action == 'double' else res


def monte_carlo_evs(player_ranks: list[str], dealer_rank: str, n: int = 10000, hit_soft_17: bool = False) -> dict[str, float]:
    """Estime les EV via n=10000 simulations Monte Carlo independantes."""
    player_vals = [RANK_VALUES[r] for r in player_ranks]
    dealer_up = RANK_VALUES[dealer_rank]
    actions = ['hit', 'stand']
    if len(player_vals) == 2:
        actions.append('double')
        if player_vals[0] == player_vals[1]:
            actions.append('split')
    return {
        act: sum(simulate_action(act, player_vals, dealer_up, hit_soft_17) for _ in range(n)) / n
        for act in actions
    }


def action_evs(player_ranks: list[str], dealer_rank: str, hit_soft_17: bool = False, das: bool = True) -> dict[str, float]:
    """Calcule l'esperance exacte (0 variance) de chaque action legale."""
    player_vals = [RANK_VALUES[r] for r in player_ranks]
    dealer_up = RANK_VALUES[dealer_rank]
    pv, is_soft = hand_value(player_vals)
    evs = {
        'stand': ev_stand(pv, dealer_up, hit_soft_17),
        'hit': ev_hit(pv, is_soft, dealer_up, hit_soft_17),
    }
    if len(player_vals) == 2:
        evs['double'] = ev_double(pv, is_soft, dealer_up, hit_soft_17)
        if player_vals[0] == player_vals[1]:
            evs['split'] = ev_split(player_vals[0], dealer_up, hit_soft_17, das)
    return evs


def recommend_action(
    player_ranks: list[str],
    dealer_ranks: list[str],
    hit_soft_17: bool = False,
    das: bool = True,
) -> tuple[str | None, dict[str, float]]:
    """Retourne (meilleure_action, evs), ou (None, {}) si la lecture de table est incomplete."""
    if len(dealer_ranks) < 1 or len(player_ranks) < 2:
        return None, {}
    pv, _ = hand_value([RANK_VALUES[r] for r in player_ranks])
    if pv > 21:
        return 'bust', {}
    evs = action_evs(player_ranks, dealer_ranks[0], hit_soft_17=hit_soft_17, das=das)
    best = max(evs, key=evs.__getitem__)
    return best, evs


# ==============================================================================
# 2. DETECTION OCR LOCALE, ZONES DE CAPTURE & JOURNALISATION (RapidOCR)
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZONES_FILE = os.path.join(BASE_DIR, "capture_zones.json")
LOG_FILE = os.path.join(BASE_DIR, "detections.log")
_NON_ALNUM_RE = re.compile(r'[^A-Za-z0-9]+')
ZONE_SPECS = {
    'dealer': ('Croupier', '#f5c518', (0.15, 0.10, 0.85, 0.48)),
    'player': ('Joueur', '#0f9b0f', (0.15, 0.50, 0.85, 0.90)),
}


def load_zones() -> dict:
    """Charge les zones croupier/joueur sauvegardees depuis capture_zones.json."""
    default = {'dealer': None, 'player': None}
    if not os.path.exists(ZONES_FILE):
        return default
    try:
        with open(ZONES_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {
            key: (tuple(int(v) for v in data[key])
                  if isinstance(data.get(key), (list, tuple)) and len(data[key]) == 4 else None)
            for key in ('dealer', 'player')
        }
    except (OSError, ValueError, TypeError):
        return default


def save_zones(zones: dict) -> None:
    """Sauvegarde les zones croupier/joueur dans capture_zones.json."""
    payload = {key: list(zones[key]) if zones.get(key) else None for key in ('dealer', 'player')}
    try:
        with open(ZONES_FILE, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
    except OSError:
        pass


def log_detection(dealer: list[str], player: list[str], conf: float, action: str, evs: dict[str, float]) -> None:
    """Journalise chaque main detectee et la decision dans detections.log (max 500 lignes)."""
    ev_str = " ".join(f"{k}={v:+.3f}" for k, v in evs.items())
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | D={','.join(dealer)} | "
        f"P={','.join(player)} | conf={conf:.2f} | action={action.upper()} | {ev_str}\n"
    )
    try:
        lines = []
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        lines.append(line)
        if len(lines) > 500:
            lines = lines[-500:]
        with open(LOG_FILE, 'w', encoding='utf-8') as f:
            f.writelines(lines)
    except OSError:
        pass


def parse_rank(text: str) -> str | None:
    """Normalise un token OCR en rang de Blackjack valide, ou None si parasite."""
    if not text:
        return None
    raw = str(text).strip()
    if any(sym in raw for sym in ('$', '\u20ac', '\u00a3')):
        return None
    cleaned = _NON_ALNUM_RE.sub('', raw)
    if not cleaned:
        return None
    if cleaned in ('10', 'IO', 'l0', '1O', 'I0', 'T', 't'):
        return '10'
    upper = cleaned.upper()
    if upper == 'B':
        return '8'
    return upper if upper in RANK_VALUES else None


def _is_on_white_card(arr: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
    """Verifie si une detection OCR repose sur le fond blanc lumineux d'une carte."""
    h, w = arr.shape[:2]
    px0, py0 = max(0, int(x0) - 4), max(0, int(y0) - 4)
    px1, py1 = min(w, int(x1) + 4), min(h, int(y1) + 4)
    if px1 <= px0 or py1 <= py0:
        return False
    patch = arr[py0:py1, px0:px1]
    lum = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
    p75 = float(np.percentile(lum, 75))
    white_frac = float(np.mean(lum > 200))
    return p75 >= 170 and white_frac >= 0.30


def deduplicate_corners(detections: list[dict], img_h: int) -> list[str]:
    """Supprime le coin bas-droite d'une carte selon la taille reelle de police (bh)."""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: (d['cx'], d['cy']))
    kept: list[dict] = []
    paired: set[int] = set()

    for det in ordered:
        is_dup = False
        for idx, prev in enumerate(kept):
            if idx in paired or prev['rank'] != det['rank']:
                continue
            ratio_h = det['bh'] / prev['bh']
            if not (0.5 <= ratio_h <= 2.0):
                continue
            ref_h = max(prev['bh'], det['bh'])
            dy = det['cy'] - prev['cy']
            dx = det['cx'] - prev['cx']
            if 1.1 * ref_h <= dy <= max(8.5 * ref_h, img_h * 0.85) and -0.4 * ref_h <= dx <= 6.5 * ref_h:
                paired.add(idx)
                is_dup = True
                break
        if not is_dup:
            kept.append(det)
    return [d['rank'] for d in kept]


def _crop_box(full_img: Image.Image, box, default_fracs) -> Image.Image:
    w, h = full_img.size
    if box is not None:
        x0, y0, x1, y1 = box
    else:
        x0, y0, x1, y1 = (w * default_fracs[0], h * default_fracs[1],
                          w * default_fracs[2], h * default_fracs[3])
    x0 = max(0, min(w - 1, int(x0)))
    y0 = max(0, min(h - 1, int(y0)))
    x1 = max(x0 + 1, min(w, int(x1)))
    y1 = max(y0 + 1, min(h, int(y1)))
    return full_img.crop((x0, y0, x1, y1))


class CardScreenDetector:
    """Detecteur local de rangs de cartes 2D via RapidOCR."""

    def __init__(self):
        self._ocr = None
        self._prev_thumbs: dict[str, np.ndarray] = {}
        self._last_results: dict[str, list[str]] = {'dealer': [], 'player': []}
        self._last_conf: float = 0.0
        self._recheck_next: dict[str, bool] = {'dealer': False, 'player': False}

    def _get_ocr(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
        return self._ocr

    def reset_cache(self):
        self._prev_thumbs.clear()
        self._last_results = {'dealer': [], 'player': []}
        self._last_conf = 0.0
        self._recheck_next = {'dealer': False, 'player': False}

    def has_changed(self, pil_img: Image.Image, key: str) -> bool:
        thumb = np.asarray(pil_img.convert('L').resize((64, 32), Image.BILINEAR), dtype=np.float32)
        prev = self._prev_thumbs.get(key)
        if prev is None:
            self._prev_thumbs[key] = thumb
            return True
        abs_diff = np.abs(thumb - prev)
        if float(np.percentile(abs_diff, 95)) >= 7.5 or float(np.mean(abs_diff)) >= 2.2:
            self._prev_thumbs[key] = thumb
            return True
        return False

    def _run_ocr_pass(self, work_img: Image.Image) -> tuple[list[str], float]:
        arr = np.asarray(work_img)
        ocr_res, _ = self._get_ocr()(arr)
        if not ocr_res:
            return [], 0.0

        detections: list[dict] = []
        for item in ocr_res:
            if not item or len(item) < 3:
                continue
            box, text, score = item[0], item[1], item[2]
            try:
                conf = float(score)
            except (TypeError, ValueError):
                continue
            if conf < 0.45:
                continue

            tokens = str(text).strip().split()
            if len(tokens) >= 2 and any(len(_NON_ALNUM_RE.sub('', t)) >= 3 for t in tokens):
                continue

            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            x0, x1 = float(min(xs)), float(max(xs))
            y0, y1 = float(min(ys)), float(max(ys))
            cy = (y0 + y1) / 2.0
            bh = max(8.0, y1 - y0)

            span_w = max(1.0, x1 - x0)
            for idx, tok in enumerate(tokens):
                rank = parse_rank(tok)
                if rank is not None:
                    tx0 = x0 + span_w * idx / len(tokens)
                    tx1 = x0 + span_w * (idx + 1) / len(tokens)
                    cx = (tx0 + tx1) / 2.0
                    on_card = _is_on_white_card(arr, tx0, y0, tx1, y1)
                    detections.append({
                        'rank': rank, 'cx': cx, 'cy': cy, 'bh': bh,
                        'conf': conf, 'on_card': on_card,
                    })

        if any(d['on_card'] for d in detections):
            detections = [d for d in detections if d['on_card']]

        avg_conf = (sum(d['conf'] for d in detections) / len(detections)) if detections else 0.0
        return deduplicate_corners(detections, work_img.height), avg_conf

    def detect_ranks(self, pil_img: Image.Image, min_cards: int = 1) -> tuple[list[str], float]:
        if pil_img.width < 10 or pil_img.height < 10:
            return [], 0.0
        rgb_img = pil_img.convert('RGB')
        work_img = rgb_img
        if work_img.height < 260 or work_img.width < 320:
            scale = min(3.0, max(260.0 / work_img.height, 320.0 / work_img.width))
            work_img = work_img.resize(
                (max(1, int(work_img.width * scale)), max(1, int(work_img.height * scale))),
                Image.LANCZOS,
            )

        ranks, avg_conf = self._run_ocr_pass(work_img)
        if len(ranks) < min_cards:
            gray_img = rgb_img.resize((rgb_img.width * 2, rgb_img.height * 2), Image.LANCZOS).convert('L').convert('RGB')
            ranks2, conf2 = self._run_ocr_pass(gray_img)
            if len(ranks2) > len(ranks):
                return ranks2, conf2
        return ranks, avg_conf

    def analyze_screenshot(self, full_img: Image.Image, zones: dict, force: bool = False) -> dict:
        crops = {
            key: _crop_box(full_img, zones.get(key), ZONE_SPECS[key][2])
            for key in ('dealer', 'player')
        }
        changed = {key: self.has_changed(crops[key], key) for key in ('dealer', 'player')}
        min_cards = {'dealer': 1, 'player': 2}
        need_ocr = {
            key: (force or changed[key] or self._recheck_next[key]
                  or len(self._last_results[key]) < min_cards[key])
            for key in ('dealer', 'player')
        }
        self._recheck_next = dict(changed)

        if not need_ocr['dealer'] and not need_ocr['player']:
            return {
                'changed': False,
                'dealer': list(self._last_results['dealer']),
                'player': list(self._last_results['player']),
                'conf': self._last_conf,
            }

        confs: list[float] = []
        for key in ('dealer', 'player'):
            if need_ocr[key]:
                ranks, conf = self.detect_ranks(crops[key], min_cards=min_cards[key])
                self._last_results[key] = ranks
                if conf > 0:
                    confs.append(conf)

        if confs:
            self._last_conf = sum(confs) / len(confs)

        return {
            'changed': True,
            'dealer': list(self._last_results['dealer']),
            'player': list(self._last_results['player']),
            'conf': self._last_conf,
        }


# ==============================================================================
# 3. CALIBRATION DES ZONES SUR INSTANTANE FIGE
# ==============================================================================

def exclude_from_capture(win) -> bool:
    """Rend une fenetre invisible pour la capture d'ecran Windows (WDA_EXCLUDEFROMCAPTURE)."""
    try:
        win.update_idletasks()
        wid = win.winfo_id()
        if not wid:
            return False
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(wid) or wid
        return bool(user32.SetWindowDisplayAffinity(hwnd, 0x00000011))
    except Exception:
        return False


class ZoneCalibrationWindow(tk.Toplevel):
    """Fenetre de calibration ponctuelle sur un instantane unique sans boucle miroir."""

    def __init__(self, parent_app):
        super().__init__(parent_app.root)
        self.app = parent_app
        self.title("Calibration des zones - Blackjack")
        self.configure(bg='#0d1117')
        self.geometry("1040x700")
        self.zones = dict(parent_app.zones)
        self._was_running = parent_app._auto_running
        parent_app._set_running(False)

        self._draw_mode = None
        self._drag_start = None
        self._drag_rect_id = None
        self._capture_ratio = 1.0
        self._screen_size = (1, 1)
        self._raw_screenshot = None
        self._photo = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(40, self._take_clean_snapshot)

    def _build_ui(self):
        toolbar = tk.Frame(self, bg='#16213e')
        toolbar.pack(fill=tk.X, padx=5, pady=5)
        self.status_label = tk.Label(toolbar, text="Instantane fige : tracez les zones puis Validez",
                                      font=('Segoe UI', 9, 'bold'), fg='#f5c518', bg='#16213e')
        self.status_label.pack(side=tk.LEFT, padx=8)

        tk.Button(toolbar, text="\u2714 Valider & Fermer", command=self._validate_and_close,
                  bg='#0f9b0f', fg='white', font=('Segoe UI', 9, 'bold')).pack(side=tk.RIGHT, padx=3)
        tk.Button(toolbar, text="\U0001f504 Actualiser", command=self._take_clean_snapshot,
                  bg='#2a4a6a', fg='white', font=('Segoe UI', 9)).pack(side=tk.RIGHT, padx=2)
        tk.Button(toolbar, text="Effacer zones", command=self._clear_zones,
                  bg='#444', fg='white', font=('Segoe UI', 9)).pack(side=tk.RIGHT, padx=2)
        tk.Button(toolbar, text="Zone Joueur", command=lambda: self._begin_zone_draw('player'),
                  bg='#1b5e20', fg='white', font=('Segoe UI', 9, 'bold')).pack(side=tk.RIGHT, padx=2)
        tk.Button(toolbar, text="Zone Croupier", command=lambda: self._begin_zone_draw('dealer'),
                  bg='#7a6200', fg='white', font=('Segoe UI', 9, 'bold')).pack(side=tk.RIGHT, padx=2)

        self.canvas = tk.Canvas(self, bg='#0d1117', cursor='crosshair',
                                highlightthickness=1, highlightbackground='#333')
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))
        self.canvas.bind('<ButtonPress-1>', self._on_canvas_press)
        self.canvas.bind('<B1-Motion>', self._on_canvas_drag)
        self.canvas.bind('<ButtonRelease-1>', self._on_canvas_release)

    def _begin_zone_draw(self, mode: str):
        self._draw_mode = mode
        self.status_label.config(text=f"Tracez le rectangle {ZONE_SPECS[mode][0]}...", fg='#f5c518')

    def _clear_zones(self):
        self.zones = {'dealer': None, 'player': None}
        self._sync_zones()
        self.status_label.config(text="Zones reinitialisees (mode auto)", fg='#0f9b0f')

    def _sync_zones(self):
        self.app.zones = dict(self.zones)
        save_zones(self.zones)
        self.app.detector.reset_cache()
        self._render_frozen_snapshot()

    def _on_canvas_press(self, event):
        if self._draw_mode:
            self._drag_start = (event.x, event.y)

    def _on_canvas_drag(self, event):
        if not self._draw_mode or not self._drag_start:
            return
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
        self._drag_rect_id = self.canvas.create_rectangle(
            self._drag_start[0], self._drag_start[1], event.x, event.y,
            outline=ZONE_SPECS[self._draw_mode][1], width=2, dash=(4, 2),
        )

    def _on_canvas_release(self, event):
        if not self._draw_mode or not self._drag_start:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None
        if self._drag_rect_id:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None
        mode = self._draw_mode
        self._draw_mode = None
        if abs(x1 - x0) < 12 or abs(y1 - y0) < 12:
            return
        ratio = self._capture_ratio or 1.0
        sw, sh = self._screen_size
        self.zones[mode] = (
            max(0, min(sw - 1, int(min(x0, x1) / ratio))),
            max(0, min(sh - 1, int(min(y0, y1) / ratio))),
            max(1, min(sw, int(max(x0, x1) / ratio))),
            max(1, min(sh, int(max(y0, y1) / ratio))),
        )
        self._sync_zones()
        self.status_label.config(text=f"Zone {ZONE_SPECS[mode][0]} enregistree", fg='#0f9b0f')

    def _render_frozen_snapshot(self):
        if self._raw_screenshot is None:
            return
        w, h = self._raw_screenshot.size
        self._screen_size = (w, h)
        ratio = min(980 / w, 580 / h, 1.0)
        self._capture_ratio = ratio
        img = (self._raw_screenshot.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
               if ratio < 1.0 else self._raw_screenshot)
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self._photo)

        for key, (label, color, fracs) in ZONE_SPECS.items():
            box = self.zones.get(key)
            coords = [v * ratio for v in box] if box else [
                w * fracs[0] * ratio, h * fracs[1] * ratio,
                w * fracs[2] * ratio, h * fracs[3] * ratio,
            ]
            self.canvas.create_rectangle(*coords, outline=color, width=2, dash=() if box else (5, 4))
            self.canvas.create_text(coords[0] + 6, coords[1] + 10, text=label, anchor=tk.W,
                                    fill=color, font=('Segoe UI', 9, 'bold'))

    def _take_clean_snapshot(self):
        if not self.winfo_exists():
            return
        root_visible = False
        try:
            root_visible = (self.app.root.state() != 'withdrawn')
            self.withdraw()
            if root_visible:
                self.app.root.withdraw()
            self.app.root.update_idletasks()
            time.sleep(0.12)
            self._raw_screenshot = ImageGrab.grab()
        except Exception as e:
            self.status_label.config(text=f"Erreur capture : {e}", fg='#e94560')
        finally:
            if root_visible and self.app.root.winfo_exists():
                self.app.root.deiconify()
            if self.winfo_exists():
                self.deiconify()
                self.lift()
                self.app._apply_capture_exclusion()
        if self._raw_screenshot is not None and self.winfo_exists():
            self._render_frozen_snapshot()
            self.status_label.config(
                text=f"Instantane propre ({self._screen_size[0]}x{self._screen_size[1]}) - Tracez puis Validez",
                fg='#0f9b0f',
            )

    def _validate_and_close(self):
        self._sync_zones()
        self.app._reset_detection_state()
        self._on_close()

    def _on_close(self):
        try:
            self.app._on_calibration_closed(resume=self._was_running)
        except Exception:
            pass
        if self.winfo_exists():
            self.destroy()


# ==============================================================================
# 4. POP-UP FLOTTANTE PRINCIPALE (Action uniquement + Auto-Analyse)
# ==============================================================================

class BlackjackPopupApp:
    ACTION_COLORS = {
        'stand': '#15803d',
        'hit': '#1d4ed8',
        'double': '#b45309',
        'split': '#7e22ce',
        'bust': '#b91c1c',
        None: '#1e293b',
    }
    SCAN_INTERVAL_MS = 250

    def __init__(self):
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes('-topmost', True)
        self.root.attributes('-alpha', 0.93)
        self.root.geometry("+40+40")
        self._drag_offset = (0, 0)

        self.detector = CardScreenDetector()
        self.zones = load_zones()
        self.calibration_window: ZoneCalibrationWindow | None = None
        self._capture_excluded = False
        self._auto_running = True
        self._auto_scan_busy = False
        self._auto_after_id = None
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._apply_capture_exclusion)
        self.root.after(150, self._auto_capture_tick)

    def _build_ui(self):
        bg = self.ACTION_COLORS[None]
        self.root.configure(bg=bg)
        self.box = tk.Frame(self.root, bg=bg, bd=2, relief=tk.RIDGE,
                            highlightthickness=2, highlightbackground='#f5c518')
        self.box.pack(fill=tk.BOTH, expand=True)

        self.top_bar = tk.Frame(self.box, bg=bg)
        self.top_bar.pack(fill=tk.X, padx=4, pady=(2, 0))
        btn_cfg = dict(font=('Segoe UI', 8, 'bold'), bg=bg, fg='#e2e8f0',
                       bd=0, highlightthickness=0, activebackground=bg,
                       activeforeground='white', cursor='hand2')
        self.close_btn = tk.Button(self.top_bar, text='\u2715', command=self._on_close, **btn_cfg)
        self.close_btn.pack(side=tk.RIGHT, padx=(2, 0))
        self.cal_btn = tk.Button(self.top_bar, text='\U0001f3af', command=self._open_calibration, **btn_cfg)
        self.cal_btn.pack(side=tk.RIGHT, padx=2)
        self.pause_btn = tk.Button(self.top_bar, text='\u23f8',
                                   command=lambda: self._set_running(not self._auto_running), **btn_cfg)
        self.pause_btn.pack(side=tk.RIGHT, padx=2)

        self.action_label = tk.Label(self.box, text="--", font=('Segoe UI', 24, 'bold'),
                                     fg='white', bg=bg, padx=24, pady=10)
        self.action_label.pack()

        for widget in (self.box, self.top_bar, self.action_label):
            widget.bind('<ButtonPress-1>', self._start_drag)
            widget.bind('<B1-Motion>', self._on_drag)

    def _start_drag(self, event):
        self._drag_offset = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag(self, event):
        self.root.geometry(f"+{event.x_root - self._drag_offset[0]}+{event.y_root - self._drag_offset[1]}")

    def _apply_capture_exclusion(self):
        self._capture_excluded = exclude_from_capture(self.root)

    def _mask_own_windows(self, full_img: Image.Image) -> Image.Image:
        if self._capture_excluded:
            return full_img
        draw = ImageDraw.Draw(full_img)
        sw, sh = full_img.size
        for win in (self.root, self.calibration_window):
            try:
                if win is not None and win.winfo_exists() and win.winfo_viewable():
                    x0, y0 = max(0, win.winfo_rootx()), max(0, win.winfo_rooty())
                    x1, y1 = min(sw, x0 + win.winfo_width()), min(sh, y0 + win.winfo_height())
                    if x1 > x0 and y1 > y0:
                        draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
            except tk.TclError:
                pass
        return full_img

    def _set_action_display(self, text: str, action_key: str | None = None):
        if not self.root.winfo_exists():
            return
        bg = self.ACTION_COLORS.get(action_key, self.ACTION_COLORS[None])
        self.root.configure(bg=bg)
        self.box.config(bg=bg)
        self.top_bar.config(bg=bg)
        self.action_label.config(text=text, bg=bg)
        for btn in (self.pause_btn, self.cal_btn, self.close_btn):
            btn.config(bg=bg, activebackground=bg)

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

    def _set_running(self, running: bool):
        self._auto_running = running
        if not running and self._auto_after_id:
            try:
                self.root.after_cancel(self._auto_after_id)
            except tk.TclError:
                pass
            self._auto_after_id = None
        if self.root.winfo_exists():
            self.pause_btn.config(text='\u23f8' if running else '\u25b6')
            if running:
                self._auto_capture_tick()

    def _on_calibration_closed(self, resume: bool):
        self.calibration_window = None
        if resume and self.root.winfo_exists():
            self._set_running(True)

    def _open_calibration(self):
        if self.calibration_window and self.calibration_window.winfo_exists():
            self.calibration_window.deiconify()
            self.calibration_window.lift()
        else:
            self.calibration_window = ZoneCalibrationWindow(self)

    def _auto_capture_tick(self):
        if not self._auto_running or not self.root.winfo_exists():
            return
        if not self._auto_scan_busy:
            try:
                screenshot = self._mask_own_windows(ImageGrab.grab())
                self._auto_scan_busy = True
                threading.Thread(
                    target=self._run_detection_async,
                    args=(screenshot, dict(self.zones)),
                    daemon=True,
                ).start()
            except Exception:
                pass
        if self._auto_running:
            self._auto_after_id = self.root.after(self.SCAN_INTERVAL_MS, self._auto_capture_tick)

    def _run_detection_async(self, screenshot, zones):
        res = err = None
        try:
            res = self.detector.analyze_screenshot(screenshot, zones)
        except Exception as exc:
            err = exc
        try:
            if self.root.winfo_exists():
                self.root.after(0, lambda: self._handle_detection_result(res, err))
        except tk.TclError:
            pass

    def _handle_detection_result(self, res, err=None):
        self._auto_scan_busy = False
        if not self.root.winfo_exists() or err is not None or not res:
            return

        dealer, player = res.get('dealer', []), res.get('player', [])
        if len(dealer) < 1 or len(player) < 2:
            self._incomplete_count += 1
            if self._incomplete_count >= 3:
                self._reset_detection_state()
                self._set_action_display("--", None)
            return

        self._incomplete_count = 0
        state = (tuple(dealer), tuple(player))
        if state == self._pending_state:
            self._pending_count += 1
        else:
            self._pending_state = state
            self._pending_count = 1

        if self._pending_count >= 2 and state != self._last_applied_state:
            self._last_applied_state = state
            action, evs = recommend_action(player, dealer)
            if action is None:
                self._set_action_display("--", None)
            else:
                self._set_action_display(action.upper(), action)
                if evs:
                    log_detection(dealer, player, res.get('conf', 0.0), action, evs)

    def _on_close(self):
        self._set_running(False)
        if self.calibration_window and self.calibration_window.winfo_exists():
            self.calibration_window.destroy()
            self.calibration_window = None
        if self.root.winfo_exists():
            self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == '__main__':
    BlackjackPopupApp().run()
