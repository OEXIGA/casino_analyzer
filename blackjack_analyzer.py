"""
Blackjack Analyzer - Pop-up flottante avec auto-analyse continue de l'ecran.
"""

from functools import lru_cache
import os
import random
import re
import time

import numpy as np
from PIL import Image

from overlay_base import (
    OverlayApp, load_config, load_zones_from_file, save_zones_to_file, append_log,
)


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
_NON_ALNUM_RE = re.compile(r'[^A-Za-z0-9]+')
ZONE_SPECS = {
    'dealer': ('Croupier', '#f5c518', (0.15, 0.10, 0.85, 0.48)),
    'player': ('Joueur', '#0f9b0f', (0.15, 0.50, 0.85, 0.90)),
}


def log_detection(log_file: str, dealer: list[str], player: list[str], conf: float, action: str, evs: dict[str, float]) -> None:
    """Journalise chaque main detectee et la decision dans detections.log (max 500 lignes)."""
    ev_str = " ".join(f"{k}={v:+.3f}" for k, v in evs.items())
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | D={','.join(dealer)} | "
        f"P={','.join(player)} | conf={conf:.2f} | action={action.upper()} | {ev_str}\n"
    )
    append_log(log_file, line)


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
# 3. POP-UP FLOTTANTE PRINCIPALE (Action uniquement + Auto-Analyse)
# ==============================================================================

class BlackjackPopupApp(OverlayApp):
    ACTION_COLORS = {
        'stand': '#15803d',
        'hit': '#1d4ed8',
        'double': '#b45309',
        'split': '#7e22ce',
        'bust': '#b91c1c',
        None: '#1e293b',
    }

    def __init__(self):
        cfg = load_config()
        self._log_file = os.path.join(BASE_DIR, cfg.get('blackjack', {}).get('log_file', 'detections.log'))
        self._zones_file = os.path.join(BASE_DIR, cfg.get('blackjack', {}).get('capture_zones_file', 'blackjack_capture_zones.json'))
        super().__init__(
            config=cfg,
            zone_specs=ZONE_SPECS,
            action_colors=self.ACTION_COLORS,
            title="Blackjack Analyzer",
            window_size=(1040, 700),
        )
        self.detector = CardScreenDetector()
        self.zones = load_zones_from_file(self._zones_file, list(ZONE_SPECS.keys()))
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

    def _save_zones(self, zones: dict) -> None:
        save_zones_to_file(self._zones_file, zones, list(ZONE_SPECS.keys()))

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._incomplete_count = 0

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
                    log_detection(self._log_file, dealer, player, res.get('conf', 0.0), action, evs)


if __name__ == '__main__':
    BlackjackPopupApp().run()
