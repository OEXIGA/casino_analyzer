"""
Poker Analyzer - Analyseur Texas Hold'em avec pop-up flottante et auto-analyse continue de l'ecran.

Architecture : chaque joueur a 2 cartes privees, jusqu'a 5 cartes communes au tableau.
Les tirages sont independants sur le paquet complet de 52 cartes (hors cartes visibles).
"""

import ctypes
from functools import lru_cache
import json
import os
import queue
import random
import re
import threading
import time
import tkinter as tk
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageGrab, ImageOps, ImageTk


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
# 1. MOTEUR DE PROBABILITES POKER (Texas Hold'em - Tirage independant infini)
# ==============================================================================

RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
SUITS = ['♠', '♥', '♦', '♣']
RANK_ORDER = {r: i for i, r in enumerate(RANKS)}

DECK_POOL = [(r, s) for r in RANKS for s in SUITS]  # 52 cartes


def card_value(rank: str) -> int:
    """Valeur numerique d'un rang (0..12) pour le calcul de main."""
    return RANK_ORDER.get(rank, -1)


def _encode_tb(*vals: int) -> float:
    """Encode jusqu'a 5 valeurs de rangs en score lexicographique base 15."""
    score = 0
    for v in (list(vals) + [0] * 5)[:5]:
        score = score * 15 + int(v)
    return float(score)


def _best_straight_high(unique_vals: set[int]) -> int | None:
    """Retourne la valeur haute de la meilleure suite (>= 5 cartes consecutives) ou None."""
    for high in range(12, 3, -1):
        if all((high - offset) in unique_vals for offset in range(5)):
            return high
    if {12, 0, 1, 2, 3}.issubset(unique_vals):
        return 3
    return None


def evaluate_best_hand(all_cards: list[tuple[str, str]]) -> tuple[int, float, str]:
    """
    Evalue la meilleure main parmi all_cards (2 a 7+ cartes).
    Retourne (category, tiebreak_value, description).

    Categories :
        8 = Quinte Flush Royale
        7 = Quinte Flush
        6 = Carré
        5 = Full House
        4 = Couleur
        3 = Suite
        2 = Brelan
        1 = Double Paire
        0 = Paire
       -1 = Carte Haute
    """
    if not all_cards:
        return (-1, 0.0, "--")

    all_vals: list[int] = []
    counts_by_val: dict[int, int] = {}
    by_suit: dict[str, list[int]] = {}
    for rank, suit in all_cards:
        val = card_value(rank)
        if val < 0:
            continue
        all_vals.append(val)
        counts_by_val[val] = counts_by_val.get(val, 0) + 1
        by_suit.setdefault(suit, []).append(val)

    if not all_vals:
        return (-1, 0.0, "--")

    # 8 & 7 : Quinte Flush Royale / Quinte Flush
    best_sf_high = -1
    for vals in by_suit.values():
        if len(vals) >= 5:
            sf_high = _best_straight_high(set(vals))
            if sf_high is not None and sf_high > best_sf_high:
                best_sf_high = sf_high
    if best_sf_high >= 0:
        if best_sf_high == 12:
            return (8, _encode_tb(12), "Quinte Flush Royale")
        return (7, _encode_tb(best_sf_high), f"Quinte Flush ({RANKS[best_sf_high]})")

    # 6 : Carré
    quads = sorted((v for v, c in counts_by_val.items() if c >= 4), reverse=True)
    if quads:
        q_val = quads[0]
        kickers = sorted((v for v in all_vals if v != q_val), reverse=True)
        kicker = kickers[0] if kickers else 0
        return (6, _encode_tb(q_val, kicker), f"Carré de {RANKS[q_val]}")

    # 5 : Full House (brelan + au moins une paire distincte)
    trips = sorted((v for v, c in counts_by_val.items() if c >= 3), reverse=True)
    if trips:
        t_val = trips[0]
        pair_candidates = sorted(
            (v for v, c in counts_by_val.items() if c >= 2 and v != t_val), reverse=True
        )
        if pair_candidates:
            p_val = pair_candidates[0]
            return (5, _encode_tb(t_val, p_val), f"Full House ({RANKS[t_val]}+{RANKS[p_val]})")

    # 4 : Couleur
    best_flush: tuple[float, str] | None = None
    for suit, vals in by_suit.items():
        if len(vals) >= 5:
            top5 = sorted(vals, reverse=True)[:5]
            score = _encode_tb(*top5)
            if best_flush is None or score > best_flush[0]:
                best_flush = (score, suit)
    if best_flush is not None:
        return (4, best_flush[0], f"Couleur ({best_flush[1]})")

    # 3 : Suite
    st_high = _best_straight_high(set(all_vals))
    if st_high is not None:
        return (3, _encode_tb(st_high), f"Suite ({RANKS[st_high]})")

    # 2 : Brelan
    if trips:
        t_val = trips[0]
        kickers = sorted((v for v in all_vals if v != t_val), reverse=True)[:2]
        return (2, _encode_tb(t_val, *kickers), f"Brelan de {RANKS[t_val]}")

    # 1 & 0 : Double Paire / Paire
    pairs = sorted((v for v, c in counts_by_val.items() if c == 2), reverse=True)
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        kickers = sorted((v for v in all_vals if v not in (p1, p2)), reverse=True)[:1]
        return (1, _encode_tb(p1, p2, *kickers), f"Double Paire ({RANKS[p1]}+{RANKS[p2]})")
    if len(pairs) == 1:
        p1 = pairs[0]
        kickers = sorted((v for v in all_vals if v != p1), reverse=True)[:3]
        return (0, _encode_tb(p1, *kickers), f"Paire de {RANKS[p1]}")

    # -1 : Carte Haute
    top5 = sorted(all_vals, reverse=True)[:5]
    return (-1, _encode_tb(*top5), f"Carte Haute ({RANKS[top5[0]]})")


def _normalize_visible_cards(cards: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Garantit des enseignes valides dans SUITS sans doublons de cartes visibles."""
    used: set[tuple[str, str]] = set()
    normalized: list[tuple[str, str]] = []
    for rank, suit in cards:
        if suit in SUITS and (rank, suit) not in used:
            card = (rank, suit)
        else:
            card = next(((rank, s) for s in SUITS if (rank, s) not in used), (rank, SUITS[0]))
        used.add(card)
        normalized.append(card)
    return normalized


@lru_cache(maxsize=512)
def _simulate_holdem_cached(
    hole_key: tuple[tuple[str, str], ...],
    board_key: tuple[tuple[str, str], ...],
    num_opponents: int,
    n_sims: int,
) -> float:
    """Simulation Monte Carlo deterministe mise en cache."""
    seed = zlib.crc32(repr((hole_key, board_key, num_opponents, n_sims)).encode('utf-8'))
    rng = random.Random(seed)

    hole_list = list(hole_key)
    board_list = list(board_key)
    visible_set = set(hole_list) | set(board_list)
    missing_board = max(0, 5 - len(board_list))

    wins = 0
    ties = 0

    for _ in range(n_sims):
        hand_used = set(visible_set)
        full_board = list(board_list)
        for _ in range(missing_board):
            card = rng.choice(DECK_POOL)
            while card in hand_used:
                card = rng.choice(DECK_POOL)
            hand_used.add(card)
            full_board.append(card)

        player_best = evaluate_best_hand(hole_list + full_board)
        my_score = (player_best[0], player_best[1])

        lost_to_any = False
        tied_any = False
        for _ in range(num_opponents):
            opp_hole = []
            for _ in range(2):
                card = rng.choice(DECK_POOL)
                while card in hand_used:
                    card = rng.choice(DECK_POOL)
                hand_used.add(card)
                opp_hole.append(card)
            opp_best = evaluate_best_hand(opp_hole + full_board)
            opp_score = (opp_best[0], opp_best[1])
            if opp_score > my_score:
                lost_to_any = True
                break
            if opp_score == my_score:
                tied_any = True

        if not lost_to_any:
            if tied_any:
                ties += 1
            else:
                wins += 1

    win_pct = (wins + ties * 0.5) / n_sims * 100.0
    return round(win_pct, 1)


def simulate_holdem(
    hole_cards: list[tuple[str, str]],
    board: list[tuple[str, str]],
    num_opponents: int = 1,
    n_sims: int = 2500,
) -> float:
    """
    Simule une partie de Texas Hold'em de maniere deterministe pour un etat donne.
    hole_cards = les 2 cartes du joueur.
    board = les cartes communes (0 a 5).
    num_opponents = nombre d'adversaires actifs (1..8).
    """
    if len(hole_cards) < 2:
        return 0.0
    n_opp = max(1, int(num_opponents))
    norm = _normalize_visible_cards(list(hole_cards[:2]) + list(board[:5]))
    norm_hole = tuple(norm[:2])
    norm_board = tuple(norm[2:])
    return _simulate_holdem_cached(norm_hole, norm_board, n_opp, max(1, int(n_sims)))


def get_action_thresholds(num_opponents: int, board_len: int) -> dict[str, float]:
    """
    Calcule les seuils d'equite (%) pour CALL / RAISE / RAISE FORT
    selon la street (preflop vs flop/turn vs river) et le nombre d'adversaires.
    """
    n_opp = max(1, int(num_opponents))
    fair_eq = 100.0 / (n_opp + 1)

    if board_len < 3:
        t_call = max(fair_eq * 1.06, 100.0 * (0.53 ** (n_opp ** 0.72)))
        t_raise = max(t_call + 7.0, 100.0 * (0.615 ** (n_opp ** 0.73)))
        t_raise_fort = max(t_raise + 9.0, 100.0 * (0.73 ** (n_opp ** 0.73)))
    else:
        river_adj = 2.0 if board_len >= 5 else 0.0
        t_call = max(fair_eq * 0.92, 100.0 * (0.52 ** (n_opp ** 0.72)))
        t_raise = max(t_call + 10.0, 100.0 * (0.77 ** (n_opp ** 0.80)) + river_adj)
        t_raise_fort = max(t_raise + 10.0, 100.0 * (0.91 ** (n_opp ** 0.80)) + river_adj * 0.5)

    return {
        'call': round(t_call, 1),
        'raise': round(t_raise, 1),
        'raise_fort': round(t_raise_fort, 1),
    }


def calculate_pot_odds(pot: int | None, to_call: int | None) -> float | None:
    """Calcule la cote du pot (%) = to_call / (pot + to_call) * 100."""
    if to_call == 0:
        return 0.0
    if pot is not None and pot > 0 and to_call is not None and to_call > 0:
        return round(to_call / (pot + to_call) * 100.0, 1)
    return None


def recommend_poker_action(
    hole_cards: list[tuple[str, str]],
    board: list[tuple[str, str]],
    num_opponents: int = 1,
    pot: int | None = None,
    to_call: int | None = None,
    can_check: bool | None = None,
) -> tuple[str | None, float, str]:
    """
    Recommande une action de poker adaptee au nombre d'adversaires actifs,
    au pot en jeu et a la possibilite de Parole (check gratuit).
    Retourne (action_label, win_rate_pct, hand_description), ou (None, 0.0, '--') si < 2 cartes joueur.
    """
    if len(hole_cards) < 2:
        return None, 0.0, "--"

    n_opp = max(1, int(num_opponents))
    norm = _normalize_visible_cards(list(hole_cards[:2]) + list(board[:5]))
    norm_hole = norm[:2]
    norm_board = norm[2:]

    wr = simulate_holdem(norm_hole, norm_board, n_opp)
    _, _, hand_desc = evaluate_best_hand(norm_hole + norm_board)
    thresholds = get_action_thresholds(n_opp, len(norm_board))

    if can_check is True or to_call == 0:
        if wr >= thresholds['raise_fort']:
            action = "RAISE FORT"
        elif wr >= thresholds['raise']:
            action = "RAISE"
        else:
            action = "CHECK"
        return action, wr, hand_desc

    if pot is not None and pot > 0 and to_call is not None and to_call > 0:
        pot_odds = to_call / (pot + to_call) * 100.0
        effective_call = max(pot_odds + 4.0, min(thresholds['call'], pot_odds + 12.0))
        effective_raise = min(94.0, max(thresholds['raise'], effective_call + 8.0))
        effective_raise_fort = min(97.0, max(thresholds['raise_fort'], effective_raise + 8.0))
        if wr >= effective_raise_fort:
            action = "RAISE FORT"
        elif wr >= effective_raise:
            action = "RAISE"
        elif wr >= effective_call:
            action = "CALL"
        else:
            action = "FOLD"
        return action, wr, hand_desc

    if wr >= thresholds['raise_fort']:
        action = "RAISE FORT"
    elif wr >= thresholds['raise']:
        action = "RAISE"
    elif wr >= thresholds['call']:
        action = "CALL"
    else:
        action = "FOLD"

    return action, wr, hand_desc


# ==============================================================================
# 2. DETECTION OCR LOCALE, ENSEIGNES, ADVERSAIRES & JOURNALISATION (RapidOCR)
# ==============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZONES_FILE = os.path.join(BASE_DIR, "poker_capture_zones.json")
LOG_FILE = os.path.join(BASE_DIR, "detections.log")
_SUIT_RE = re.compile(r'[\u2660\u2665\u2666\u2663\u2664\u2661\u2662\u2667\s.,:;|`\'"]+')

ZONE_SPECS = {
    'player': ('Joueur (2 cartes)', '#0f9b0f', (0.24, 0.62, 0.70, 0.98)),
    'board': ('Tableau (5 cartes)', '#f5c518', (0.24, 0.32, 0.80, 0.60)),
    'opponents': ('Table Adversaires', '#e94560', (0.24, 0.02, 0.96, 0.45)),
    'pot': ('Pot', '#22c55e', (0.38, 0.22, 0.72, 0.36)),
    'actions': ('Boutons Action', '#38bdf8', (0.00, 0.02, 0.25, 0.16)),
}


def _resolve_zone_box(key: str, zones: dict, img_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Resout la zone (x0, y0, x1, y1), ou la derive depuis 'opponents'/'board' si non calibree."""
    w, h = img_size
    box = zones.get(key)
    if box is not None:
        x0, y0, x1, y1 = box
    elif key == 'pot' and zones.get('board') is not None:
        bx0, by0, bx1, by1 = zones['board']
        bw = max(1.0, float(bx1 - bx0))
        bh = max(1.0, float(by1 - by0))
        x0, y0, x1, y1 = (bx0 + 0.18 * bw, by0 - 0.45 * bh, bx1 - 0.18 * bw, by0 + 0.18 * bh)
        if zones.get('opponents') is not None:
            ox0, oy0, ox1, oy1 = zones['opponents']
            y0 = max(y0, oy0 + 0.20 * max(1.0, float(oy1 - oy0)))
    elif key == 'pot' and zones.get('opponents') is not None:
        ox0, oy0, ox1, oy1 = zones['opponents']
        tw = max(1.0, float(ox1 - ox0))
        th = max(tw * 0.70, float(oy1 - oy0) * 2.5)
        x0, y0, x1, y1 = (ox0 + 0.30 * tw, oy0 + 0.16 * th, ox0 + 0.68 * tw, oy0 + 0.34 * th)
    elif key == 'actions' and zones.get('opponents') is not None:
        ox0, oy0, ox1, oy1 = zones['opponents']
        x0, y0, x1, y1 = (0, max(0, oy0 - 60), max(120, ox0 - 20), oy0 + 170)
    elif key in ('board', 'player') and zones.get('opponents') is not None:
        ox0, oy0, ox1, oy1 = zones['opponents']
        tw = max(1.0, float(ox1 - ox0))
        th = max(tw * 0.70, float(oy1 - oy0) * 2.5)
        if key == 'board':
            x0, y0, x1, y1 = (ox0 + 0.16 * tw, oy0 + 0.30 * th, ox0 + 0.78 * tw, oy0 + 0.62 * th)
        else:
            x0, y0, x1, y1 = (ox0 + 0.16 * tw, oy0 + 0.65 * th, ox0 + 0.62 * tw, oy0 + 1.06 * th)
    else:
        fracs = ZONE_SPECS[key][2]
        x0, y0, x1, y1 = (w * fracs[0], h * fracs[1], w * fracs[2], h * fracs[3])
    x0 = max(0, min(w - 1, int(x0)))
    y0 = max(0, min(h - 1, int(y0)))
    x1 = max(x0 + 1, min(w, int(x1)))
    y1 = max(y0 + 1, min(h, int(y1)))
    return (x0, y0, x1, y1)


def load_zones() -> dict:
    """Charge les zones sauvegardees depuis poker_capture_zones.json."""
    default = {key: None for key in ZONE_SPECS}
    if not os.path.exists(ZONES_FILE):
        return default
    try:
        with open(ZONES_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {
            key: (
                tuple(int(v) for v in data[key])
                if isinstance(data.get(key), (list, tuple)) and len(data[key]) == 4
                else None
            )
            for key in ZONE_SPECS
        }
    except (OSError, ValueError, TypeError):
        return default


def save_zones(zones: dict) -> None:
    """Sauvegarde les zones dans poker_capture_zones.json."""
    payload = {key: list(zones[key]) if zones.get(key) else None for key in ZONE_SPECS}
    try:
        with open(ZONES_FILE, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
    except OSError:
        pass


def log_detection(
    player_cards: list[tuple[str, str]],
    board_cards: list[tuple[str, str]],
    num_opponents: int,
    conf: float,
    action: str,
    wr: float,
    pot: int | None = None,
    to_call: int | None = None,
    can_check: bool | None = None,
) -> None:
    """Journalise chaque main stabilisee dans detections.log (max 500 lignes)."""
    p_str = ",".join(f"{r}{s}" for r, s in player_cards)
    b_str = ",".join(f"{r}{s}" for r, s in board_cards) or "-"
    pot_str = str(pot) if pot is not None else "-"
    call_str = "check" if can_check else (str(to_call) if to_call is not None else "-")
    line = (
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} | P={p_str} | B={b_str} | "
        f"opp={num_opponents} | pot={pot_str} | call={call_str} | "
        f"conf={conf:.2f} | action={action} | wr={wr:.1f}%\n"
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


_ACCENT_TRANS = str.maketrans("àâäéèêëîïôöùûüç", "aaaeeeeiioouuuc")


def parse_pot_text(ocr_items) -> int | None:
    """Extrait le montant entier du pot depuis les detections OCR."""
    if not ocr_items:
        return None
    candidates: list[str] = []
    for item in ocr_items:
        if not item or len(item) < 3:
            continue
        txt, score = str(item[1]).strip(), item[2]
        try:
            if float(score) < 0.45:
                continue
        except (TypeError, ValueError):
            continue
        m = re.search(r'pot\s*[:.]?\s*([\d\s.,]+)', txt, re.IGNORECASE)
        if m:
            digits = re.sub(r'\D', '', m.group(1))
            if digits and int(digits) >= 1:
                return int(digits)
        candidates.append(txt)

    for txt in candidates:
        if any(c in txt for c in ('/', '-', 'x', 'X', '%')) or any(ch.isalpha() for ch in txt):
            continue
        digits = re.sub(r'[\s.,]', '', txt)
        if digits.isdigit() and int(digits) >= 1:
            return int(digits)
    return None


def parse_action_state(ocr_items) -> tuple[bool | None, int | None]:
    """
    Detecte depuis les boutons OCR si on peut Parole/Check gratuitement
    ou s'il faut Suivre/Call un montant. Retourne (can_check, to_call).
    """
    if not ocr_items:
        return None, None

    parsed_boxes: list[dict] = []
    for item in ocr_items:
        if not item or len(item) < 3:
            continue
        box, raw_txt, score = item[0], str(item[1]).strip(), item[2]
        try:
            if float(score) < 0.45:
                continue
        except (TypeError, ValueError):
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x0, x1 = float(min(xs)), float(max(xs))
        y0, y1 = float(min(ys)), float(max(ys))
        norm = raw_txt.lower().translate(_ACCENT_TRANS)
        parsed_boxes.append({
            'raw': raw_txt,
            'norm': norm,
            'cx': 0.5 * (x0 + x1),
            'cy': 0.5 * (y0 + y1),
            'bw': max(1.0, x1 - x0),
            'bh': max(1.0, y1 - y0),
        })

    for b in parsed_boxes:
        if any(k in b['norm'] for k in ('parole', 'parol', 'check', 'chek')):
            return True, 0

    for b in parsed_boxes:
        if any(k in b['norm'] for k in ('suivre', 'suivr', 'call', 'tapis', 'all-in', 'allin')):
            m = re.search(r'(\d[\d\s.,]*)', b['norm'])
            if m:
                digits = re.sub(r'\D', '', m.group(1))
                if digits and int(digits) >= 1:
                    return False, int(digits)
            for nb in parsed_boxes:
                if nb is b:
                    continue
                if any(c in nb['raw'] for c in ('/', '-', '%', 'x', 'X')) or any(ch.isalpha() for ch in nb['raw']):
                    continue
                digits = re.sub(r'[\s.,]', '', nb['raw'])
                if not digits.isdigit() or int(digits) < 1:
                    continue
                if (
                    abs(nb['cx'] - b['cx']) <= max(60.0, 1.2 * b['bw'])
                    and -10.0 <= (nb['cy'] - b['cy']) <= max(45.0, 2.0 * b['bh'])
                ):
                    return False, int(digits)
            return False, None

    return None, None


def parse_rank(text: str) -> str | None:
    """Normalise un token OCR en rang de Poker valide, ou None si parasite."""
    if not text:
        return None
    cleaned = _SUIT_RE.sub('', str(text).strip())
    if not cleaned:
        return None
    if cleaned in ('10', 'IO', 'l0', '1O', 'I0', 'T', 't'):
        return '10'
    upper = cleaned.upper()
    if upper == 'B':
        return '8'
    return upper if upper in RANK_ORDER else None


def _deduplicate_card_detections(detections: list[dict], img_h: int) -> list[dict]:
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
            prev_bh = prev.get('bh', 16.0)
            det_bh = det.get('bh', 16.0)
            ratio_h = det_bh / prev_bh
            if not (0.5 <= ratio_h <= 2.0):
                continue
            ref_h = max(prev_bh, det_bh)
            dy = det['cy'] - prev['cy']
            dx = det['cx'] - prev['cx']
            if 1.2 * ref_h <= dy <= 6.5 * ref_h and -0.35 * ref_h <= dx <= 2.2 * ref_h:
                paired.add(idx)
                is_dup = True
                break
        if not is_dup:
            kept.append(det)
    return kept


def deduplicate_corners(detections: list[dict], img_h: int) -> list[str]:
    """Supprime le coin bas-droite d'une carte deja detectee par son coin haut-gauche."""
    return [d['rank'] for d in _deduplicate_card_detections(detections, img_h)]


def _extract_pip_metrics(mask: np.ndarray) -> dict | None:
    """Extrait les descripteurs geometriques d'un symbole d'enseigne."""
    rs, cs = np.where(mask)
    if len(rs) < 10:
        return None
    sub = mask[rs.min():rs.max() + 1, cs.min():cs.max() + 1]
    sh, sw = sub.shape
    if sh < 5 or sw < 5:
        return None
    widths = [int(np.sum(row)) for row in sub]
    max_w = max(1, max(widths))

    def _w_at(frac: float) -> float:
        i0 = max(0, int(round(sh * (frac - 0.04))))
        i1 = min(sh, max(i0 + 1, int(round(sh * (frac + 0.04))) + 1))
        return float(np.mean(widths[i0:i1])) / max_w

    top_end = max(1, int(round(sh * 0.28)))
    top_w = float(np.mean(widths[:top_end])) / max_w
    w27 = _w_at(0.27)
    w46 = _w_at(0.46)
    return {
        'sh': sh,
        'sw': sw,
        'aspect': sw / sh,
        'top_w': top_w,
        'w27': w27,
        'w46': w46,
        'jump': w46 - w27,
    }


def _detect_card_suit(
    arr: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    ref_bh: float | None = None,
) -> str:
    """Detecte l'enseigne (♠ ♥ ♦ ♣) via petit pip sous le rang et grand pip central."""
    bh = max(8.0, float(ref_bh) if ref_bh is not None else (y1 - y0))
    H, W, _ = arr.shape
    cx = 0.5 * (x0 + x1)

    # 1. Petit pip juste sous le rang
    px0 = max(0, int(cx - 0.58 * bh))
    px1 = min(W, int(cx + 0.58 * bh))
    if (y1 - y0) > 1.75 * bh:
        py0 = max(0, int(y0 + 1.02 * bh))
    else:
        py0 = max(0, int(max(y1 + 2, y0 + 0.98 * bh)))
    py1 = min(H, int(y0 + 2.25 * bh))
    if px1 <= px0 or py1 <= py0:
        return '?'

    patch = arr[py0:py1, px0:px1]
    if patch.size == 0:
        return '?'

    rank_patch = arr[max(0, int(y0)):min(H, int(y1)), px0:px1]
    patch_red = float(np.max(patch[:, :, 0] - np.maximum(patch[:, :, 1], patch[:, :, 2])))
    rank_red = (
        float(np.max(rank_patch[:, :, 0] - np.maximum(rank_patch[:, :, 1], rank_patch[:, :, 2])))
        if rank_patch.size
        else 0.0
    )

    gray = patch.mean(axis=2)
    bg_level = float(np.percentile(gray, 85))
    fg_level = float(np.percentile(gray, 15))
    small_metrics = None
    if bg_level - fg_level >= 8.0:
        thr = fg_level + 0.45 * (bg_level - fg_level)
        small_metrics = _extract_pip_metrics(gray < thr)

    # 2. Grand pip en bas a droite sur les cartes blanches actives
    large_metrics = None
    large_red = 0.0
    lx0 = max(0, int(cx + 0.35 * bh))
    lx1 = min(W, int(cx + 2.65 * bh))
    ly0 = max(0, int(y0 + 1.75 * bh))
    ly1 = min(H, int(y0 + 4.10 * bh))
    if lx1 - lx0 >= 10 and ly1 - ly0 >= 10:
        lp = arr[ly0:ly1, lx0:lx1]
        is_card = (lp[:, :, 0] > 165) & (lp[:, :, 1] > 165) & (lp[:, :, 2] > 165)
        r_in = np.where(np.sum(is_card, axis=1) >= max(4, int(lp.shape[1] * 0.25)))[0]
        c_in = np.where(np.sum(is_card, axis=0) >= max(4, int(lp.shape[0] * 0.25)))[0]
        if len(r_in) >= 10 and len(c_in) >= 10:
            sub_lp = lp[r_in.min() + 1:r_in.max(), c_in.min() + 1:c_in.max()]
            if sub_lp.size > 0:
                large_red = float(np.max(sub_lp[:, :, 0] - np.maximum(sub_lp[:, :, 1], sub_lp[:, :, 2])))
                slg = sub_lp.mean(axis=2)
                lbg = float(np.percentile(slg, 85))
                lfg = float(np.percentile(slg, 10))
                if lbg >= 170.0 and lbg - lfg >= 40.0:
                    cand = _extract_pip_metrics(slg < (lfg + 0.45 * (lbg - lfg)))
                    if cand is not None and cand['sh'] >= 18 and cand['aspect'] <= 1.30:
                        large_metrics = cand

    redness = max(patch_red, rank_red, large_red)
    is_red = redness >= 35.0
    is_dimmed = bg_level < 160.0

    if small_metrics is None and large_metrics is None:
        return '♥' if is_red else '?'

    if is_red or is_dimmed:
        m = large_metrics if (not is_dimmed and large_metrics is not None) else small_metrics
        if m is None:
            return '♥' if is_red else '?'
        is_heart = (m['top_w'] >= 0.60) or (m['w27'] >= 0.88 and m['jump'] <= 0.02)
        return '♥' if is_heart else '♦'

    # Carte active noire : vote geometrique sur 3 descripteurs (jump, w27, aspect)
    def _club_votes(m: dict) -> int:
        return int(m['jump'] >= 0.30) + int(m['w27'] <= 0.64) + int(m['aspect'] >= 0.90)

    if small_metrics is not None and large_metrics is not None:
        total_votes = _club_votes(small_metrics) + _club_votes(large_metrics)
        return '♣' if total_votes >= 3 else '♠'
    m = large_metrics if large_metrics is not None else small_metrics
    return '♣' if _club_votes(m) >= 2 else '♠'


def _find_white_card_blocks(pil_img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Repere les blocs rectangulaires de cartes blanches actives (ignore badges et fond sombre)."""
    arr = np.asarray(pil_img, dtype=np.uint8)
    H, W, _ = arr.shape
    if H < 32 or W < 25:
        return []
    white = (arr[:, :, 0] > 180) & (arr[:, :, 1] > 180) & (arr[:, :, 2] > 180)
    col_has = np.sum(white, axis=0) >= 22

    blocks: list[tuple[int, int, int, int]] = []
    x = 0
    while x < W:
        if not col_has[x]:
            x += 1
            continue
        cx0 = x
        while x < W and col_has[x]:
            x += 1
        cx1 = x
        if cx1 - cx0 < 25:
            continue
        row_has = np.sum(white[:, cx0:cx1], axis=1) >= 15
        y = 0
        while y < H:
            if not row_has[y]:
                y += 1
                continue
            vy0 = y
            while y < H and row_has[y]:
                y += 1
            vy1 = y
            if vy1 - vy0 >= 32:
                blocks.append((cx0, vy0, cx1, vy1))
    return blocks


def _tight_crop_white_cards(pil_img: Image.Image) -> Image.Image:
    """Recadre autour des cartes blanches actives en ignorant les badges et le fond sombre."""
    blocks = _find_white_card_blocks(pil_img)
    if not blocks:
        return pil_img
    W, H = pil_img.size
    bx0 = max(0, min(b[0] for b in blocks) - 24)
    by0 = max(0, min(b[1] for b in blocks) - 24)
    bx1 = min(W, max(b[2] for b in blocks) + 24)
    by1 = min(H, max(b[3] for b in blocks) + 24)
    if bx1 - bx0 < 20 or by1 - by0 < 20:
        return pil_img
    return pil_img.crop((bx0, by0, bx1, by1))


def detect_active_opponents(crop_img: Image.Image) -> int:
    """
    Compte les adversaires actifs (cartes face cachee bleues + losange vert)
    dans la zone des adversaires. Les joueurs couches n'ont pas de cartes.
    """
    if crop_img.width < 20 or crop_img.height < 20:
        return 0

    work = crop_img.convert('RGB')
    if work.width != 720:
        new_h = max(20, int(round(work.height * (720.0 / work.width))))
        work = work.resize((720, new_h), Image.BILINEAR)

    arr = np.asarray(work, dtype=np.int16)
    H, W, _ = arr.shape

    green_diam = (arr[:, :, 1] - np.maximum(arr[:, :, 0], arr[:, :, 2]) > 55) & (arr[:, :, 1] > 135)
    blue_cb = (
        (arr[:, :, 0] < 70)
        & (arr[:, :, 1] >= 50)
        & (arr[:, :, 1] < 135)
        & (arr[:, :, 2] >= 80)
        & (arr[:, :, 2] - arr[:, :, 0] >= 38)
    )

    gys, gxs = np.where(green_diam)
    if len(gxs) == 0:
        return 0

    valid_pts: list[tuple[int, int]] = []
    for x, y in zip(gxs, gys):
        patch = blue_cb[max(0, y - 14):min(H, y + 15), max(0, x - 14):min(W, x + 15)]
        if int(np.sum(patch)) >= 70:
            valid_pts.append((int(x), int(y)))

    if not valid_pts:
        return 0

    # Regroupement spatial par composantes connexes (1 main de 2 cartes = 1 adversaire)
    max_dist_sq = max(45.0, W * 0.08) ** 2
    visited = [False] * len(valid_pts)
    opponents = 0

    for i in range(len(valid_pts)):
        if visited[i]:
            continue
        visited[i] = True
        stack = [valid_pts[i]]
        cluster_size = 0
        while stack:
            cx, cy = stack.pop()
            cluster_size += 1
            for j, (nx, ny) in enumerate(valid_pts):
                if not visited[j]:
                    if (nx - cx) ** 2 + (ny - cy) ** 2 <= max_dist_sq:
                        visited[j] = True
                        stack.append((nx, ny))
        if cluster_size >= 15:
            opponents += 1

    return opponents


def _crop_box(full_img: Image.Image, box, default_fracs) -> Image.Image:
    w, h = full_img.size
    if box is not None:
        x0, y0, x1, y1 = box
    else:
        x0, y0, x1, y1 = (
            w * default_fracs[0],
            h * default_fracs[1],
            w * default_fracs[2],
            h * default_fracs[3],
        )
    x0 = max(0, min(w - 1, int(x0)))
    y0 = max(0, min(h - 1, int(y0)))
    x1 = max(x0 + 1, min(w, int(x1)))
    y1 = max(y0 + 1, min(h, int(y1)))
    return full_img.crop((x0, y0, x1, y1))


class CardScreenDetector:
    """Detecteur local de cartes 2D (rangs + enseignes) et d'adversaires via RapidOCR."""

    def __init__(self):
        self._ocr = None
        self._prev_thumbs: dict[str, np.ndarray] = {}
        self._last_cards: dict[str, list[tuple[str, str]]] = {'player': [], 'board': []}
        self._last_opponents: int = 0
        self._last_pot: int | None = None
        self._last_can_check: bool | None = None
        self._last_to_call: int | None = None
        self._last_conf: float = 0.0

    def _get_ocr(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR
            self._ocr = RapidOCR()
        return self._ocr

    def reset_cache(self):
        self._prev_thumbs.clear()
        self._last_cards = {'player': [], 'board': []}
        self._last_opponents = 0
        self._last_pot = None
        self._last_can_check = None
        self._last_to_call = None
        self._last_conf = 0.0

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

    def _extract_ocr_detections(self, ocr_res, raw_arr: np.ndarray) -> tuple[list[dict], list[float]]:
        detections: list[dict] = []
        confs: list[float] = []
        for item in (ocr_res or []):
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
            parsed_ranks = [parse_rank(tok) for tok in tokens]
            if not parsed_ranks or any(r is None for r in parsed_ranks):
                continue

            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            x0, x1 = float(min(xs)), float(max(xs))
            y0, y1 = float(min(ys)), float(max(ys))
            cy = (y0 + y1) / 2.0
            bh = max(8.0, y1 - y0)

            rx0 = max(0, int(x0))
            ry0 = max(0, int(y0))
            rx1 = min(raw_arr.shape[1], max(rx0 + 2, int(x1)))
            ry1 = min(raw_arr.shape[0], max(ry0 + 2, int(y1)))
            rank_gray = raw_arr[ry0:ry1, rx0:rx1].mean(axis=2)
            if rank_gray.size > 0:
                bg_85 = float(np.percentile(rank_gray, 85))
                fg_15 = float(np.percentile(rank_gray, 15))
                if bg_85 < 75.0:
                    continue
                thr = fg_15 + 0.45 * (bg_85 - fg_15)
                if float(np.median(rank_gray)) < 65.0 or float(np.mean(rank_gray >= thr)) < 0.42:
                    continue

            span_w = max(1.0, x1 - x0)
            for idx, rank in enumerate(parsed_ranks):
                tx0 = x0 + span_w * idx / len(parsed_ranks)
                tx1 = x0 + span_w * (idx + 1) / len(parsed_ranks)
                cx = (tx0 + tx1) / 2.0
                detections.append({
                    'rank': rank,
                    'tx0': tx0,
                    'tx1': tx1,
                    'y0': y0,
                    'y1': y1,
                    'cx': cx,
                    'cy': cy,
                    'bh': bh,
                })
                confs.append(conf)
        return detections, confs

    def detect_cards(self, pil_img: Image.Image) -> tuple[list[tuple[str, str]], float]:
        if pil_img.width < 10 or pil_img.height < 10:
            return [], 0.0

        rgb_src = pil_img.convert('RGB')
        blocks = _find_white_card_blocks(rgb_src)
        if blocks:
            bx0 = max(0, min(b[0] for b in blocks) - 24)
            by0 = max(0, min(b[1] for b in blocks) - 24)
            bx1 = min(rgb_src.width, max(b[2] for b in blocks) + 24)
            by1 = min(rgb_src.height, max(b[3] for b in blocks) + 24)
            rgb_img = rgb_src.crop((bx0, by0, bx1, by1))
            local_blocks = [(b[0] - bx0, b[1] - by0, b[2] - bx0, b[3] - by0) for b in blocks]
        else:
            rgb_img = rgb_src
            local_blocks = []

        scale = 1.0
        if rgb_img.height < 220 or rgb_img.width < 320:
            scale = min(3.0, max(220.0 / rgb_img.height, 320.0 / rgb_img.width))
            rgb_img = rgb_img.resize(
                (max(1, int(rgb_img.width * scale)), max(1, int(rgb_img.height * scale))),
                Image.LANCZOS,
            )

        raw_arr = np.asarray(rgb_img, dtype=np.float32)
        work_img = rgb_img
        lo, hi = work_img.convert('L').getextrema()
        if hi - lo >= 12:
            work_img = ImageOps.autocontrast(work_img, cutoff=1)
        work_img = ImageEnhance.Sharpness(work_img).enhance(1.6)

        ocr_res, _ = self._get_ocr()(np.asarray(work_img))
        detections, confs = self._extract_ocr_detections(ocr_res, raw_arr)

        # Filet de securite : si une carte blanche isolee (ex. 'J') n'a recu aucune detection
        if len(local_blocks) >= 2:
            med_bw = float(np.median([b[2] - b[0] for b in local_blocks]))
            for lx0, ly0, lx1, ly1 in local_blocks:
                bw = lx1 - lx0
                bh_blk = ly1 - ly0
                if bw > 1.6 * med_bw:
                    continue
                sx0, sx1 = lx0 * scale - 4.0, lx1 * scale + 4.0
                if any(sx0 <= d['cx'] <= sx1 for d in detections):
                    continue
                cx_end = min(rgb_img.width, int((lx0 + bw * 0.65) * scale))
                cy_end = min(rgb_img.height, int((ly0 + bh_blk * 0.65) * scale))
                cx_start = max(0, int(lx0 * scale) - 2)
                cy_start = max(0, int(ly0 * scale) - 2)
                if cx_end - cx_start < 12 or cy_end - cy_start < 12:
                    continue
                corner = rgb_img.crop((cx_start, cy_start, cx_end, cy_end))
                c_scale = max(1.0, min(3.0, 160.0 / corner.height))
                corner_up = corner.resize(
                    (max(1, int(corner.width * c_scale)), max(1, int(corner.height * c_scale))),
                    Image.LANCZOS,
                )
                c_arr = np.asarray(corner_up, dtype=np.float32)
                c_work = ImageOps.autocontrast(corner_up, cutoff=1)
                c_res, _ = self._get_ocr()(np.asarray(c_work))
                c_dets, c_confs = self._extract_ocr_detections(c_res, c_arr)
                for cd, cc in zip(c_dets, c_confs):
                    cd['tx0'] = cx_start + cd['tx0'] / c_scale
                    cd['tx1'] = cx_start + cd['tx1'] / c_scale
                    cd['y0'] = cy_start + cd['y0'] / c_scale
                    cd['y1'] = cy_start + cd['y1'] / c_scale
                    cd['cx'] = cx_start + cd['cx'] / c_scale
                    cd['cy'] = cy_start + cd['cy'] / c_scale
                    cd['bh'] = cd['bh'] / c_scale
                    detections.append(cd)
                    confs.append(cc)

        if not detections:
            return [], 0.0

        ref_bh = max(14.0, float(np.median([d['bh'] for d in detections])))
        for det in detections:
            det['suit'] = _detect_card_suit(
                raw_arr, det['tx0'], det['y0'], det['tx1'], det['y1'], ref_bh=ref_bh
            )

        kept = _deduplicate_card_detections(detections, work_img.height)
        cards = [(d['rank'], d['suit']) for d in kept]
        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        return cards, avg_conf

    def detect_ranks(self, pil_img: Image.Image) -> list[str]:
        cards, _ = self.detect_cards(pil_img)
        return [r for r, _ in cards]

    def _run_ui_ocr(self, pil_img: Image.Image):
        if pil_img.width < 10 or pil_img.height < 10:
            return []
        work = pil_img.convert('RGB')
        if work.height < 160 or work.width < 240:
            work = work.resize((work.width * 2, work.height * 2), Image.LANCZOS)
        lo, hi = work.convert('L').getextrema()
        if hi - lo >= 12:
            work = ImageOps.autocontrast(work, cutoff=1)
        ocr_res, _ = self._get_ocr()(np.asarray(work))
        return ocr_res or []

    def detect_pot(self, pil_img: Image.Image) -> int | None:
        return parse_pot_text(self._run_ui_ocr(pil_img))

    def detect_action_state(self, pil_img: Image.Image) -> tuple[bool | None, int | None]:
        return parse_action_state(self._run_ui_ocr(pil_img))

    def analyze_screenshot(self, full_img: Image.Image, zones: dict, force: bool = False) -> dict:
        crops = {
            key: full_img.crop(_resolve_zone_box(key, zones, full_img.size))
            for key in ZONE_SPECS
        }
        changed = {key: self.has_changed(crops[key], key) for key in ZONE_SPECS}

        if not force and not any(changed.values()):
            return {
                'changed': False,
                'player': [r for r, _ in self._last_cards['player']],
                'board': [r for r, _ in self._last_cards['board']],
                'player_cards': list(self._last_cards['player']),
                'board_cards': list(self._last_cards['board']),
                'detected_opponents': self._last_opponents,
                'pot': self._last_pot,
                'can_check': self._last_can_check,
                'to_call': self._last_to_call,
                'conf': self._last_conf,
                'zones': {
                    'player': [r for r, _ in self._last_cards['player']],
                    'board': [r for r, _ in self._last_cards['board']],
                },
            }

        confs: list[float] = []
        for key in ('player', 'board'):
            if force or changed[key]:
                cards, conf = self.detect_cards(crops[key])
                self._last_cards[key] = cards
                if conf > 0:
                    confs.append(conf)

        if force or changed['opponents']:
            self._last_opponents = detect_active_opponents(crops['opponents'])
        if force or changed['pot']:
            self._last_pot = self.detect_pot(crops['pot'])
        if force or changed['actions']:
            self._last_can_check, self._last_to_call = self.detect_action_state(crops['actions'])

        if confs:
            self._last_conf = sum(confs) / len(confs)

        return {
            'changed': True,
            'player': [r for r, _ in self._last_cards['player']],
            'board': [r for r, _ in self._last_cards['board']],
            'player_cards': list(self._last_cards['player']),
            'board_cards': list(self._last_cards['board']),
            'detected_opponents': self._last_opponents,
            'pot': self._last_pot,
            'can_check': self._last_can_check,
            'to_call': self._last_to_call,
            'conf': self._last_conf,
            'zones': {
                'player': [r for r, _ in self._last_cards['player']],
                'board': [r for r, _ in self._last_cards['board']],
            },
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
        self.title("Calibration des zones - Poker")
        self.configure(bg='#0d1117')
        self.geometry("1100x720")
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
        self.status_label = tk.Label(
            toolbar,
            text="Instantane fige : tracez les zones puis Validez",
            font=('Segoe UI', 9, 'bold'),
            fg='#f5c518',
            bg='#16213e',
        )
        self.status_label.pack(side=tk.LEFT, padx=8)

        tk.Button(
            toolbar,
            text="\u2714 Valider & Fermer",
            command=self._validate_and_close,
            bg='#0f9b0f',
            fg='white',
            font=('Segoe UI', 9, 'bold'),
        ).pack(side=tk.RIGHT, padx=3)
        tk.Button(
            toolbar,
            text="\U0001f504 Actualiser",
            command=self._take_clean_snapshot,
            bg='#2a4a6a',
            fg='white',
            font=('Segoe UI', 9),
        ).pack(side=tk.RIGHT, padx=2)
        tk.Button(
            toolbar,
            text="Effacer zones",
            command=self._clear_zones,
            bg='#444',
            fg='white',
            font=('Segoe UI', 9),
        ).pack(side=tk.RIGHT, padx=2)

        zone_buttons = [
            ('actions', 'Actions', '#0284c7'),
            ('pot', 'Pot', '#16a34a'),
            ('opponents', 'Adversaires', '#8e2040'),
            ('board', 'Tableau', '#7a6200'),
            ('player', 'Joueur', '#1b5e20'),
        ]
        for key, label, color in zone_buttons:
            tk.Button(
                toolbar,
                text=label,
                command=lambda k=key: self._begin_zone_draw(k),
                bg=color,
                fg='white',
                font=('Segoe UI', 9, 'bold'),
            ).pack(side=tk.RIGHT, padx=2)

        self.canvas = tk.Canvas(
            self,
            bg='#0d1117',
            cursor='crosshair',
            highlightthickness=1,
            highlightbackground='#333',
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))
        self.canvas.bind('<ButtonPress-1>', self._on_canvas_press)
        self.canvas.bind('<B1-Motion>', self._on_canvas_drag)
        self.canvas.bind('<ButtonRelease-1>', self._on_canvas_release)

    def _begin_zone_draw(self, mode: str):
        self._draw_mode = mode
        self.status_label.config(text=f"Tracez le rectangle {ZONE_SPECS[mode][0]}...", fg='#f5c518')

    def _clear_zones(self):
        self.zones = {key: None for key in ZONE_SPECS}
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
            self._drag_start[0],
            self._drag_start[1],
            event.x,
            event.y,
            outline=ZONE_SPECS[self._draw_mode][1],
            width=2,
            dash=(4, 2),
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
        ratio = min(1040 / w, 620 / h, 1.0)
        self._capture_ratio = ratio
        img = (
            self._raw_screenshot.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
            if ratio < 1.0
            else self._raw_screenshot
        )
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self._photo)

        for key, (label, color, _fracs) in ZONE_SPECS.items():
            box = self.zones.get(key)
            rx0, ry0, rx1, ry1 = _resolve_zone_box(key, self.zones, (w, h))
            coords = [rx0 * ratio, ry0 * ratio, rx1 * ratio, ry1 * ratio]
            self.canvas.create_rectangle(*coords, outline=color, width=2, dash=() if box else (5, 4))
            self.canvas.create_text(
                coords[0] + 6,
                coords[1] + 10,
                text=label,
                anchor=tk.W,
                fill=color,
                font=('Segoe UI', 9, 'bold'),
            )

    def _take_clean_snapshot(self):
        if not self.winfo_exists():
            return
        root_visible = False
        try:
            root_visible = self.app.root.state() != 'withdrawn'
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
# 4. POP-UP FLOTTANTE PRINCIPALE (Analyse Poker + Auto-Analyse)
# ==============================================================================

class PokerPopupApp:
    ACTION_COLORS = {
        'RAISE FORT': '#15803d',
        'RAISE': '#b45309',
        'CALL': '#1d4ed8',
        'CHECK': '#0f766e',
        'FOLD': '#991b1b',
        None: '#1e293b',
    }
    ACTION_DISPLAY = {
        'RAISE FORT': ("RAISE FORT", "Mise : Pot / Max (main très forte)"),
        'RAISE': ("RAISE", "Mise : 1/2 Pot (bonne valeur)"),
        'CALL': ("SUIVRE", "Parole / Suivre (contrôle / tirage)"),
        'CHECK': ("PAROLE", "Check gratuit — aucun risque"),
        'FOLD': ("SE COUCHER", "Main trop faible"),
        None: ("--", ""),
    }
    SCAN_INTERVAL_MS = 250

    def __init__(self):
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes('-topmost', True)
        self.root.attributes('-alpha', 0.95)
        self.root.geometry("+40+40")
        self._drag_offset = (0, 0)

        self.detector = CardScreenDetector()
        self.zones = load_zones()
        self.calibration_window: ZoneCalibrationWindow | None = None
        self._capture_excluded = False
        self._auto_running = True
        self._auto_scan_busy = False
        self._auto_after_id = None
        self._poll_after_id = None
        self._result_queue: queue.SimpleQueue = queue.SimpleQueue()

        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._empty_count = 0
        self._last_detected_cards: tuple[list[tuple[str, str]], list[tuple[str, str]], float] = ([], [], 0.0)
        self._last_detected_context: tuple[int | None, bool | None, int | None] = (None, None, None)

        self.num_opponents = tk.IntVar(value=1)
        self.auto_opponents = tk.BooleanVar(value=True)

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._apply_capture_exclusion)
        self.root.after(150, self._auto_capture_tick)
        self._poll_after_id = self.root.after(40, self._drain_result_queue)

    def _build_ui(self):
        bg = self.ACTION_COLORS[None]
        self.root.configure(bg=bg)
        self.box = tk.Frame(
            self.root,
            bg=bg,
            bd=2,
            relief=tk.RIDGE,
            highlightthickness=2,
            highlightbackground='#f5c518',
        )
        self.box.pack(fill=tk.BOTH, expand=True)

        self.top_bar = tk.Frame(self.box, bg=bg)
        self.top_bar.pack(fill=tk.X, padx=4, pady=(2, 0))
        btn_cfg = dict(
            font=('Segoe UI', 8, 'bold'),
            bg=bg,
            fg='#e2e8f0',
            bd=0,
            highlightthickness=0,
            activebackground=bg,
            activeforeground='white',
            cursor='hand2',
        )
        self.close_btn = tk.Button(self.top_bar, text='\u2715', command=self._on_close, **btn_cfg)
        self.close_btn.pack(side=tk.RIGHT, padx=(2, 0))
        self.cal_btn = tk.Button(self.top_bar, text='\U0001f3af', command=self._open_calibration, **btn_cfg)
        self.cal_btn.pack(side=tk.RIGHT, padx=2)
        self.pause_btn = tk.Button(
            self.top_bar,
            text='\u23f8',
            command=lambda: self._set_running(not self._auto_running),
            **btn_cfg,
        )
        self.pause_btn.pack(side=tk.RIGHT, padx=2)

        self.action_frame = tk.Frame(self.box, bg=bg)
        self.action_frame.pack(padx=10, pady=(2, 4))

        self.action_label = tk.Label(
            self.action_frame,
            text="--",
            font=('Segoe UI', 24, 'bold'),
            fg='white',
            bg=bg,
            padx=20,
            pady=4,
        )
        self.action_label.grid(row=0, column=0, columnspan=3, sticky='ew')

        self.sizing_label = tk.Label(
            self.action_frame,
            text="",
            font=('Segoe UI', 9, 'bold'),
            fg='#fef08a',
            bg=bg,
            padx=8,
        )
        self.sizing_label.grid(row=1, column=0, columnspan=3, sticky='ew', pady=(0, 2))

        self.wr_label = tk.Label(
            self.action_frame,
            text="Win Rate: --",
            font=('Segoe UI', 10, 'bold'),
            fg='#e2e8f0',
            bg=bg,
            padx=8,
        )
        self.wr_label.grid(row=2, column=0, columnspan=2, sticky='w')

        self.hand_label = tk.Label(
            self.action_frame,
            text="Main: --",
            font=('Segoe UI', 10),
            fg='#cbd5e1',
            bg=bg,
            padx=8,
        )
        self.hand_label.grid(row=2, column=2, sticky='e')

        self.config_bar = tk.Frame(self.box, bg=bg)
        self.config_bar.pack(fill=tk.X, padx=6, pady=(0, 4))

        self.opp_title_label = tk.Label(
            self.config_bar,
            text="Adversaires:",
            font=('Segoe UI', 9),
            fg='#cbd5e1',
            bg=bg,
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

        self.info_label = tk.Label(
            self.box,
            text="",
            font=('Segoe UI', 8, 'italic'),
            fg='#94a3b8',
            bg=bg,
            padx=8,
            pady=2,
        )
        self.info_label.pack(fill=tk.X)

        for widget in (
            self.box,
            self.top_bar,
            self.action_frame,
            self.action_label,
            self.sizing_label,
            self.wr_label,
            self.hand_label,
            self.config_bar,
            self.info_label,
        ):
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

    def _set_action_display(
        self,
        action_text: str,
        wr: float,
        hand_desc: str,
        color_key: str | None,
        sizing_override: str | None = None,
    ):
        if not self.root.winfo_exists():
            return
        bg = self.ACTION_COLORS.get(color_key, self.ACTION_COLORS[None])
        disp_text, sizing_hint = self.ACTION_DISPLAY.get(color_key, (action_text, ""))
        if sizing_override is not None:
            sizing_hint = sizing_override
        self.root.configure(bg=bg)
        self.box.config(bg=bg)
        self.top_bar.config(bg=bg)
        self.action_frame.config(bg=bg)
        self.config_bar.config(bg=bg)
        self.opp_title_label.config(bg=bg)
        self.auto_opp_check.config(bg=bg, activebackground=bg)

        self.action_label.config(text=disp_text, bg=bg)
        self.sizing_label.config(text=sizing_hint, bg=bg)
        self.wr_label.config(
            text=f"Win Rate: {wr:.1f}%" if color_key is not None else "Win Rate: --",
            bg=bg,
        )
        self.hand_label.config(
            text=f"Main: {hand_desc}" if color_key is not None else "Main: --",
            bg=bg,
        )
        self.info_label.config(bg=bg, fg='#e2e8f0' if color_key is not None else '#94a3b8')
        for btn in (self.pause_btn, self.cal_btn, self.close_btn):
            btn.config(bg=bg, activebackground=bg)

    def _reset_detection_state(self):
        self._pending_state = None
        self._pending_count = 0
        self._last_applied_state = None
        self._empty_count = 0

    def _get_safe_num_opponents(self) -> int:
        try:
            return max(1, min(8, int(self.num_opponents.get())))
        except (tk.TclError, ValueError):
            return 1

    def _on_num_opponents_changed(self):
        """Appele quand l'utilisateur ajuste manuellement le Spinbox d'adversaires."""
        self.auto_opponents.set(False)
        num_opp = self._get_safe_num_opponents()
        self.num_opponents.set(num_opp)
        self._trigger_reanalysis_with_opponents(num_opp)

    def _on_auto_opponents_toggled(self):
        """Appele quand la case Auto adversaires est cochee/decochee."""
        if self.auto_opponents.get() and self.detector._last_opponents >= 1:
            num_opp = max(1, min(8, self.detector._last_opponents))
            self.num_opponents.set(num_opp)
            self._trigger_reanalysis_with_opponents(num_opp)

    def _trigger_reanalysis_with_opponents(self, num_opp: int):
        p_cards, b_cards, conf = self._last_detected_cards
        pot, can_check, to_call = self._last_detected_context
        state = (tuple(p_cards), tuple(b_cards), num_opp, can_check, pot, to_call)
        self._pending_state = state
        self._pending_count = 2
        if len(p_cards) >= 2:
            self._last_applied_state = state
            threading.Thread(
                target=self._run_poker_analysis,
                args=(list(p_cards[:2]), list(b_cards[:5]), num_opp, conf, state, pot, to_call, can_check),
                daemon=True,
            ).start()
        else:
            self._last_applied_state = None
            self._set_action_display("--", 0.0, "--", None)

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
                self._auto_scan_busy = False
        if self._auto_running:
            self._auto_after_id = self.root.after(self.SCAN_INTERVAL_MS, self._auto_capture_tick)

    def _drain_result_queue(self):
        if not self.root.winfo_exists():
            return
        while True:
            try:
                kind, payload = self._result_queue.get_nowait()
            except queue.Empty:
                break
            if kind == 'detection':
                res, err = payload
                self._handle_detection_result(res, err)
            elif kind == 'analysis':
                expected_state, action_text, wr, hand_desc, color_key, sizing_override = payload
                if expected_state is None or self._last_applied_state == expected_state:
                    self._set_action_display(action_text, wr, hand_desc, color_key, sizing_override)
        if self.root.winfo_exists():
            self._poll_after_id = self.root.after(40, self._drain_result_queue)

    def _run_detection_async(self, screenshot, zones):
        res = err = None
        try:
            res = self.detector.analyze_screenshot(screenshot, zones)
        except Exception as exc:
            err = exc
        self._result_queue.put(('detection', (res, err)))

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
        conf = float(res.get('conf', 0.0) or 0.0)

        if self.auto_opponents.get() and detected_opp >= 1:
            clamped = max(1, min(8, detected_opp))
            if self._get_safe_num_opponents() != clamped:
                self.num_opponents.set(clamped)

        num_opp = self._get_safe_num_opponents()
        self._last_detected_cards = (list(player_cards), list(board_cards), conf)
        self._last_detected_context = (pot, can_check, to_call)

        if not player_cards and not board_cards and detected_opp == 0:
            self._empty_count += 1
            if self._empty_count >= 3:
                self._reset_detection_state()
                self._set_action_display("--", 0.0, "--", None)
                self.info_label.config(text="")
            return

        self._empty_count = 0
        state = (tuple(player_cards), tuple(board_cards), num_opp, can_check, pot, to_call)
        if state == self._pending_state:
            self._pending_count += 1
        else:
            self._pending_state = state
            self._pending_count = 1

        info_parts = []
        if player_cards:
            info_parts.append("Joueur: " + " ".join(f"{r}{s if s != '?' else ''}" for r, s in player_cards[:2]))
        else:
            info_parts.append("Joueur: ? (\U0001f3af)")
        if board_cards:
            info_parts.append("Board: " + " ".join(f"{r}{s if s != '?' else ''}" for r, s in board_cards[:5]))
        if pot is not None:
            info_parts.append(f"Pot: {pot}")
        if can_check is True:
            info_parts.append("Parole")
        elif can_check is False:
            info_parts.append(f"Suivre: {to_call}" if to_call is not None else "Mise adverse")
        info_parts.append(f"Adv: {num_opp}" + (" (auto)" if self.auto_opponents.get() and detected_opp >= 1 else ""))
        self.info_label.config(text=" | ".join(info_parts))

        if self._pending_count >= 2 and state != self._last_applied_state:
            self._last_applied_state = state
            if len(player_cards) >= 2:
                threading.Thread(
                    target=self._run_poker_analysis,
                    args=(list(player_cards[:2]), list(board_cards[:5]), num_opp, conf, state, pot, to_call, can_check),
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
    ):
        """Simulation Monte Carlo dans un thread."""
        norm = _normalize_visible_cards(player_cards + board_cards)
        norm_player = norm[:len(player_cards)]
        norm_board = norm[len(player_cards):]

        action, wr, hand_desc = recommend_poker_action(
            norm_player, norm_board, num_opp, pot=pot, to_call=to_call, can_check=can_check
        )
        sizing_override: str | None = None
        if action is None:
            color_key = None
            action_text = "--"
        else:
            color_key = action
            action_text = action
            if can_check is True:
                if action == 'RAISE':
                    sizing_override = "Miser : 1/2 Pot (bonne valeur)"
                elif action == 'RAISE FORT':
                    sizing_override = "Miser : Pot / Max (main très forte)"
            elif pot is not None and pot > 0 and to_call is not None and to_call > 0:
                pot_odds = calculate_pot_odds(pot, to_call)
                if action == 'CALL':
                    sizing_override = f"Suivre {to_call} (cote du pot : {pot_odds:.0f}%)"
                elif action == 'FOLD':
                    sizing_override = f"Trop cher : {to_call} à suivre (cote : {pot_odds:.0f}%)"
                elif action == 'RAISE':
                    sizing_override = f"Relancer 1/2 Pot (à suivre : {to_call})"
                elif action == 'RAISE FORT':
                    sizing_override = f"Relancer Pot / Max (à suivre : {to_call})"
            log_detection(norm_player, norm_board, num_opp, conf, action, wr, pot=pot, to_call=to_call, can_check=can_check)

        self._result_queue.put(('analysis', (expected_state, action_text, wr, hand_desc, color_key, sizing_override)))

    def _on_close(self):
        self._set_running(False)
        if self._poll_after_id:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        if self.calibration_window and self.calibration_window.winfo_exists():
            self.calibration_window.destroy()
            self.calibration_window = None
        if self.root.winfo_exists():
            self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == '__main__':
    PokerPopupApp().run()
