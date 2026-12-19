"""
poker_engine.py — Moteur Texas Hold'em vectorisé NumPy, analyse des tapis/SPR et stratégie prudente.

Module pur sans dépendance graphique (Tkinter/PIL/OCR).
"""

from functools import lru_cache
import zlib

import numpy as np

RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
SUITS = ['♠', '♥', '♦', '♣']
RANK_ORDER = {r: i for i, r in enumerate(RANKS)}
SUIT_ORDER = {s: i for i, s in enumerate(SUITS)}

DECK_POOL = [(r, s) for r in RANKS for s in SUITS]  # 52 cartes

_BASE15_5 = 15 ** 5  # 759375


def card_value(rank: str) -> int:
    """Valeur numérique d'un rang (0..12) pour le calcul de main."""
    return RANK_ORDER.get(rank, -1)


def _encode_tb(*vals: int) -> float:
    """Encode jusqu'à 5 valeurs de rangs en score lexicographique base 15."""
    score = 0
    for v in (list(vals) + [0] * 5)[:5]:
        score = score * 15 + int(v)
    return float(score)


def _best_straight_high(unique_vals: set[int]) -> int | None:
    """Retourne la valeur haute de la meilleure suite (>= 5 cartes consécutives) ou None."""
    for high in range(12, 3, -1):
        if all((high - offset) in unique_vals for offset in range(5)):
            return high
    if {12, 0, 1, 2, 3}.issubset(unique_vals):
        return 3
    return None


def evaluate_best_hand(all_cards: list[tuple[str, str]]) -> tuple[int, float, str]:
    """
    Évalue la meilleure main parmi all_cards (2 à 7+ cartes).
    Retourne (category, tiebreak_value, description).

    Catégories :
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


# ==============================================================================
# Tables précalculées (8192 masques de 13 rangs) pour l'évaluateur NumPy vectorisé
# ==============================================================================

def _build_luts():
    straight_lut = np.full(8192, -1, dtype=np.int32)
    oesd_lut = np.zeros(8192, dtype=bool)
    bit_count_lut = np.zeros(8192, dtype=np.int8)
    top1_lut = np.zeros(8192, dtype=np.int32)
    top2_lut = np.zeros(8192, dtype=np.int32)
    top3_lut = np.zeros(8192, dtype=np.int32)
    top5_lut = np.zeros(8192, dtype=np.int64)

    straight_masks = [(high, sum(1 << (high - off) for off in range(5))) for high in range(12, 3, -1)]
    wheel_mask = (1 << 12) | (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
    oesd_masks = [sum(1 << (high - off) for off in range(4)) for high in range(12, 2, -1)]
    oesd_masks.append((1 << 12) | (1 << 0) | (1 << 1) | (1 << 2))

    for mask in range(8192):
        bits = [b for b in range(12, -1, -1) if (mask >> b) & 1]
        bit_count_lut[mask] = len(bits)
        if bits:
            top1_lut[mask] = bits[0]
            b2 = (bits + [0, 0])[:2]
            top2_lut[mask] = b2[0] * 15 + b2[1]
            b3 = (bits + [0, 0, 0])[:3]
            top3_lut[mask] = (b3[0] * 15 + b3[1]) * 15 + b3[2]
            b5 = (bits + [0, 0, 0, 0, 0])[:5]
            top5_lut[mask] = (((b5[0] * 15 + b5[1]) * 15 + b5[2]) * 15 + b5[3]) * 15 + b5[4]

        for high, sm in straight_masks:
            if (mask & sm) == sm:
                straight_lut[mask] = high
                break
        else:
            if (mask & wheel_mask) == wheel_mask:
                straight_lut[mask] = 3

        for om in oesd_masks:
            if (mask & om) == om:
                oesd_lut[mask] = True
                break

    return straight_lut, bit_count_lut, top1_lut, top2_lut, top3_lut, top5_lut, oesd_lut


def _build_preflop_strength_table() -> np.ndarray:
    """Construit la table (52, 52) des percentiles de force preflop (0.0..1.0)."""
    scores = np.zeros((52, 52), dtype=np.float32)
    rank_pts = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.5, 7.5, 8.5, 10.0]
    for c1 in range(52):
        r1, s1 = c1 // 4, c1 % 4
        for c2 in range(c1 + 1, 52):
            r2, s2 = c2 // 4, c2 % 4
            hi, lo = (r1, r2) if r1 >= r2 else (r2, r1)
            if hi == lo:
                sc = rank_pts[hi] * 2.0 + 4.5
            else:
                gap = hi - lo - 1
                sc = (
                    rank_pts[hi]
                    + 0.50 * rank_pts[lo]
                    + (1.5 if s1 == s2 else 0.0)
                    - min(2.0, gap * 0.35)
                )
            scores[c1, c2] = sc
            scores[c2, c1] = sc

    flat = np.sort(scores[np.triu_indices(52, 1)])
    pct_table = np.zeros((52, 52), dtype=np.float32)
    iu, ju = np.triu_indices(52, 1)
    idx = np.searchsorted(flat, scores[iu, ju], side='right')
    pcts = (idx / float(len(flat))).astype(np.float32)
    pct_table[iu, ju] = pcts
    pct_table[ju, iu] = pcts
    return pct_table


_STRAIGHT_LUT, _BIT_COUNT_LUT, _TOP1_LUT, _TOP2_LUT, _TOP3_LUT, _TOP5_LUT, _OESD_LUT = _build_luts()
_PREFLOP_STRENGTH_PCT = _build_preflop_strength_table()
_RANKS_13 = np.arange(13, dtype=np.int8)
_POW2_13 = (1 << np.arange(13, dtype=np.int32)).astype(np.int32)


def _evaluate_hands_batch(cards_int: np.ndarray) -> np.ndarray:
    """
    Évalue un lot de mains shape (M, N) d'entiers 0..51 (rank = c // 4, suit = c % 4).
    Retourne un score int64 strictement équivalent à (category + 1) * 15**5 + tiebreak.
    """
    ranks = cards_int // 4  # (M, N)
    suits = cards_int % 4   # (M, N)
    rank_bits = (1 << ranks).astype(np.int32)

    # Masque des rangs présents par enseigne : shape (M, 4)
    suit_masks = np.stack(
        [np.bitwise_or.reduce(np.where(suits == s, rank_bits, 0), axis=1) for s in range(4)],
        axis=1,
    )
    all_mask = (
        suit_masks[:, 0] | suit_masks[:, 1] | suit_masks[:, 2] | suit_masks[:, 3]
    )

    # Comptage des occurrences de chaque rang : shape (M, 13)
    counts = (ranks[:, :, None] == _RANKS_13).sum(axis=1)
    m4 = ((counts >= 4) @ _POW2_13).astype(np.int32)
    m3 = ((counts >= 3) @ _POW2_13).astype(np.int32)
    m2 = ((counts >= 2) @ _POW2_13).astype(np.int32)
    m_eq2 = ((counts == 2) @ _POW2_13).astype(np.int32)

    # 8 & 7 : Quinte Flush Royale / Quinte Flush
    sf_high = np.max(_STRAIGHT_LUT[suit_masks], axis=1)
    is_rf = sf_high == 12
    is_sf = (sf_high >= 0) & (~is_rf)

    # 6 : Carré
    is_quad = m4 > 0
    q_val = _TOP1_LUT[m4]
    q_kick = _TOP1_LUT[all_mask ^ np.where(is_quad, 1 << q_val, 0)]
    quad_tb = (q_val.astype(np.int64) * 15 + q_kick) * 3375

    # 5 : Full House
    t_val = _TOP1_LUT[m3]
    full_pair_mask = m2 ^ np.where(m3 > 0, 1 << t_val, 0)
    is_full = (m3 > 0) & (full_pair_mask > 0)
    p_full = _TOP1_LUT[full_pair_mask]
    full_tb = (t_val.astype(np.int64) * 15 + p_full) * 3375

    # 4 : Couleur
    fl_cnt = _BIT_COUNT_LUT[suit_masks] >= 5
    is_flush = np.any(fl_cnt, axis=1)
    flush_tb = np.max(np.where(fl_cnt, _TOP5_LUT[suit_masks], 0), axis=1)

    # 3 : Suite
    st_high = _STRAIGHT_LUT[all_mask]
    is_straight = st_high >= 0
    straight_tb = st_high.astype(np.int64) * 50625

    # 2 : Brelan
    is_trips = (m3 > 0) & (~is_full)
    t_kick_tb = _TOP2_LUT[all_mask ^ np.where(m3 > 0, 1 << t_val, 0)]
    trips_tb = (t_val.astype(np.int64) * 225 + t_kick_tb) * 225

    # 1 : Double Paire
    pair_cnt = _BIT_COUNT_LUT[m_eq2]
    is_two_pair = pair_cnt >= 2
    p1 = _TOP1_LUT[m_eq2]
    m_eq2_rem = m_eq2 ^ np.where(pair_cnt >= 1, 1 << p1, 0)
    p2 = _TOP1_LUT[m_eq2_rem]
    tp_kick = _TOP1_LUT[all_mask ^ np.where(is_two_pair, (1 << p1) | (1 << p2), 0)]
    two_pair_tb = ((p1.astype(np.int64) * 15 + p2) * 15 + tp_kick) * 225

    # 0 : Paire
    is_pair = pair_cnt == 1
    p_kick_tb = _TOP3_LUT[all_mask ^ np.where(is_pair, 1 << p1, 0)]
    pair_tb = (p1.astype(np.int64) * 3375 + p_kick_tb) * 15

    # -1 : Carte Haute
    high_tb = _TOP5_LUT[all_mask]

    # Combinaison par priorité décroissante
    scores = high_tb
    scores = np.where(is_pair, 1 * _BASE15_5 + pair_tb, scores)
    scores = np.where(is_two_pair, 2 * _BASE15_5 + two_pair_tb, scores)
    scores = np.where(is_trips, 3 * _BASE15_5 + trips_tb, scores)
    scores = np.where(is_straight, 4 * _BASE15_5 + straight_tb, scores)
    scores = np.where(is_flush, 5 * _BASE15_5 + flush_tb, scores)
    scores = np.where(is_full, 6 * _BASE15_5 + full_tb, scores)
    scores = np.where(is_quad, 7 * _BASE15_5 + quad_tb, scores)
    scores = np.where(is_sf, 8 * _BASE15_5 + sf_high.astype(np.int64) * 50625, scores)
    scores = np.where(is_rf, 9 * _BASE15_5 + 12 * 50625, scores)
    return scores


def _card_to_int(card: tuple[str, str]) -> int:
    return RANK_ORDER[card[0]] * 4 + SUIT_ORDER[card[1]]


def count_unknown_suits(cards: list[tuple[str, str]]) -> int:
    """Compte le nombre de cartes dont l'enseigne est inconnue ou invalide."""
    return sum(1 for _, s in cards if s not in SUITS)


def _normalize_visible_cards(cards: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """
    Garantit des enseignes valides dans SUITS sans doublons de cartes visibles.
    Pour les enseignes inconnues ('?'), choisit l'enseigne la moins fréquente
    afin de ne jamais créer artificiellement de fausses couleurs.
    """
    suit_counts = {s: 0 for s in SUITS}
    for rank, suit in cards:
        if suit in SUITS and rank in RANK_ORDER:
            suit_counts[suit] += 1

    used: set[tuple[str, str]] = set()
    normalized: list[tuple[str, str]] = []
    for rank, suit in cards:
        if suit in SUITS and (rank, suit) not in used:
            card = (rank, suit)
        else:
            candidates = [s for s in SUITS if (rank, s) not in used]
            if candidates:
                best_s = min(candidates, key=lambda s: (suit_counts[s], SUITS.index(s)))
                suit_counts[best_s] += 1
                card = (rank, best_s)
            else:
                card = (rank, SUITS[0])
        used.add(card)
        normalized.append(card)
    return normalized


@lru_cache(maxsize=1024)
def _simulate_holdem_range_cached(
    hole_key: tuple[tuple[str, str], ...],
    board_key: tuple[tuple[str, str], ...],
    num_opponents: int,
    n_sims: int,
    top_frac_pct: int = 100,
    bluff_w_pct: int = 100,
    preflop_top_pct: int = 100,
) -> tuple[float, float]:
    """Simulation Monte Carlo vectorisée NumPy avec pondération par range adverse sans biais de look-ahead."""
    seed = zlib.crc32(repr((hole_key, board_key, num_opponents, n_sims)).encode('utf-8'))
    rng = np.random.default_rng(seed)

    hole_ints = [_card_to_int(c) for c in hole_key]
    board_ints = [_card_to_int(c) for c in board_key]
    visible_set = set(hole_ints) | set(board_ints)
    remaining = np.array([c for c in range(52) if c not in visible_set], dtype=np.int32)
    r_len = len(remaining)

    missing_board = max(0, 5 - len(board_ints))
    k_draw = missing_board + 2 * num_opponents
    if k_draw > r_len:
        return 0.0, 0.0

    # Tirage sans remise vectorisé (Fisher-Yates partiel)
    deck = np.broadcast_to(remaining, (n_sims, r_len)).copy()
    rows = np.arange(n_sims)
    for k in range(k_draw):
        j = rng.integers(k, r_len, size=n_sims)
        tmp = deck[:, k].copy()
        deck[:, k] = deck[rows, j]
        deck[rows, j] = tmp
    drawn = deck[:, :k_draw]

    hole_arr = np.broadcast_to(np.array(hole_ints, dtype=np.int32), (n_sims, len(hole_ints)))
    if board_ints:
        known_board = np.broadcast_to(np.array(board_ints, dtype=np.int32), (n_sims, len(board_ints)))
        full_board = np.concatenate([known_board, drawn[:, :missing_board]], axis=1)
    else:
        known_board = None
        full_board = drawn[:, :missing_board]

    my_cards = np.concatenate([hole_arr, full_board], axis=1)
    my_scores = _evaluate_hands_batch(my_cards)

    opp_holes = drawn[:, missing_board:].reshape(n_sims, num_opponents, 2)
    opp_boards = np.broadcast_to(full_board[:, None, :], (n_sims, num_opponents, 5))
    opp_cards = np.concatenate([opp_holes, opp_boards], axis=2).reshape(n_sims * num_opponents, 7)
    opp_scores = _evaluate_hands_batch(opp_cards).reshape(n_sims, num_opponents)
    max_opp = opp_scores.max(axis=1)

    n_tied = 1 + np.sum(opp_scores == my_scores[:, None], axis=1)
    eq_vec = np.where(
        my_scores > max_opp,
        1.0,
        np.where(my_scores == max_opp, 1.0 / np.maximum(1, n_tied), 0.0),
    )
    raw_wr = round(float(np.mean(eq_vec)) * 100.0, 1)

    if top_frac_pct >= 100 and preflop_top_pct >= 100:
        return raw_wr, raw_wr

    top_frac = max(0.05, min(1.0, top_frac_pct / 100.0))
    bluff_w = max(0.0, min(1.0, bluff_w_pct / 100.0))

    if len(board_ints) < 3:
        bettor_pf = _PREFLOP_STRENGTH_PCT[opp_holes[:, 0, 0], opp_holes[:, 0, 1]]
        in_val = (bettor_pf >= (1.0 - top_frac)).astype(np.float64)
    else:
        bettor_curr = np.concatenate([opp_holes[:, 0, :], known_board], axis=1)
        bettor_curr_score = _evaluate_hands_batch(bettor_curr)
        if len(board_ints) < 5:
            b_suits = bettor_curr % 4
            has_fd = np.zeros(n_sims, dtype=bool)
            for s in range(4):
                has_fd |= (np.sum(b_suits == s, axis=1) >= 4)
            bettor_curr_score = np.where(
                has_fd & (bettor_curr_score < _BASE15_5 + 500_000),
                _BASE15_5 + 500_000,
                bettor_curr_score,
            )

            b_ranks = bettor_curr // 4
            b_rank_bits = (1 << b_ranks).astype(np.int32)
            bettor_all_mask = np.bitwise_or.reduce(b_rank_bits, axis=1)
            has_oesd = _OESD_LUT[bettor_all_mask]
            bettor_curr_score = np.where(
                has_oesd & (bettor_curr_score < _BASE15_5 + 300_000),
                _BASE15_5 + 300_000,
                bettor_curr_score,
            )

        if preflop_top_pct < 100:
            pf_frac = max(0.15, min(1.0, preflop_top_pct / 100.0))
            bettor_pf = _PREFLOP_STRENGTH_PCT[opp_holes[:, 0, 0], opp_holes[:, 0, 1]]
            pf_mask = bettor_pf >= (1.0 - pf_frac)
            if int(np.sum(pf_mask)) >= 20:
                q = float(np.quantile(bettor_curr_score[pf_mask], max(0.0, min(0.98, 1.0 - top_frac))))
                in_val = (pf_mask & (bettor_curr_score >= q)).astype(np.float64)
                bluff_pool = pf_mask.astype(np.float64)
                val_mean = max(1e-6, float(np.mean(in_val)))
                bluff_mean = max(1e-6, float(np.mean(bluff_pool)))
                weights = (1.0 - bluff_w) * (in_val / val_mean) + bluff_w * (bluff_pool / bluff_mean)
                range_wr = round(float(np.sum(eq_vec * weights) / np.sum(weights)) * 100.0, 1)
                return raw_wr, range_wr

        q = float(np.quantile(bettor_curr_score, max(0.0, min(0.98, 1.0 - top_frac))))
        in_val = (bettor_curr_score >= q).astype(np.float64)

    val_mean = max(0.05, float(np.mean(in_val)))
    weights = (1.0 - bluff_w) * (in_val / val_mean) + bluff_w
    range_wr = round(float(np.sum(eq_vec * weights) / np.sum(weights)) * 100.0, 1)
    return raw_wr, range_wr


@lru_cache(maxsize=512)
def _simulate_holdem_cached(
    hole_key: tuple[tuple[str, str], ...],
    board_key: tuple[tuple[str, str], ...],
    num_opponents: int,
    n_sims: int,
) -> float:
    """Simulation Monte Carlo vectorisée NumPy déterministe mise en cache."""
    return _simulate_holdem_range_cached(hole_key, board_key, num_opponents, n_sims, 100, 100)[0]


def simulate_holdem_equity(
    hole_cards: list[tuple[str, str]],
    board: list[tuple[str, str]],
    num_opponents: int = 1,
    n_sims: int = 2500,
    top_frac_pct: int = 100,
    bluff_w_pct: int = 100,
    preflop_top_pct: int = 100,
) -> tuple[float, float]:
    """Retourne (équité brute %, équité pondérée par range adverse %)."""
    if len(hole_cards) < 2:
        return 0.0, 0.0
    n_opp = max(1, int(num_opponents))
    norm = _normalize_visible_cards(list(hole_cards[:2]) + list(board[:5]))
    norm_hole = tuple(norm[:2])
    norm_board = tuple(norm[2:])
    return _simulate_holdem_range_cached(
        norm_hole,
        norm_board,
        n_opp,
        max(1, int(n_sims)),
        int(top_frac_pct),
        int(bluff_w_pct),
        int(preflop_top_pct),
    )


def simulate_holdem(
    hole_cards: list[tuple[str, str]],
    board: list[tuple[str, str]],
    num_opponents: int = 1,
    n_sims: int = 2500,
) -> float:
    """
    Simule une partie de Texas Hold'em de manière déterministe pour un état donné.
    hole_cards = les 2 cartes du joueur.
    board = les cartes communes (0 à 5).
    num_opponents = nombre d'adversaires actifs (1..8).
    """
    if len(hole_cards) < 2:
        return 0.0
    n_opp = max(1, int(num_opponents))
    norm = _normalize_visible_cards(list(hole_cards[:2]) + list(board[:5]))
    norm_hole = tuple(norm[:2])
    norm_board = tuple(norm[2:])
    return _simulate_holdem_cached(norm_hole, norm_board, n_opp, max(1, int(n_sims)))


# ==============================================================================
# Analyse des cotes du pot, des tapis (stacks) & Stratégie prudente
# ==============================================================================

def calculate_pot_odds(pot: int | None, to_call: int | None) -> float | None:
    """Calcule la cote du pot (%) = to_call / (pot + to_call) * 100."""
    if to_call == 0:
        return 0.0
    if pot is not None and pot > 0 and to_call is not None and to_call > 0:
        return round(to_call / (pot + to_call) * 100.0, 1)
    return None


def analyze_stacks(
    pot: int | None = None,
    to_call: int | None = None,
    player_stack: int | None = None,
    opponent_stacks: list[int] | None = None,
) -> dict:
    """
    Analyse les tapis (joueur et adversaires), le tapis effectif et le SPR (Stack-to-Pot Ratio).
    """
    valid_opp = [int(s) for s in (opponent_stacks or []) if s is not None and s > 0]
    max_opp = max(valid_opp) if valid_opp else None
    min_opp = min(valid_opp) if valid_opp else None
    avg_opp = int(round(sum(valid_opp) / len(valid_opp))) if valid_opp else None

    p_stack = int(player_stack) if player_stack is not None and player_stack > 0 else None
    if p_stack is not None and max_opp is not None:
        eff_stack = min(p_stack, max_opp)
    elif p_stack is not None:
        eff_stack = p_stack
    elif max_opp is not None:
        eff_stack = max_opp
    else:
        eff_stack = None

    spr = round(eff_stack / pot, 2) if (pot is not None and pot > 0 and eff_stack is not None) else None
    call_stack_ratio = (
        round(to_call / p_stack, 3)
        if (p_stack is not None and to_call is not None and to_call > 0)
        else None
    )
    bet_to_pot = (
        round(to_call / pot, 3)
        if (pot is not None and pot > 0 and to_call is not None and to_call > 0)
        else None
    )
    is_facing_all_in = bool(p_stack is not None and to_call is not None and to_call >= 0.75 * p_stack)

    return {
        'player_stack': p_stack,
        'opponent_stacks': valid_opp,
        'max_opponent_stack': max_opp,
        'min_opponent_stack': min_opp,
        'avg_opponent_stack': avg_opp,
        'effective_stack': eff_stack,
        'spr': spr,
        'call_stack_ratio': call_stack_ratio,
        'bet_to_pot': bet_to_pot,
        'is_facing_all_in': is_facing_all_in,
    }


def get_action_thresholds(
    num_opponents: int,
    board_len: int,
    risk_profile: str = 'equilibre',
) -> dict[str, float]:
    """
    Calcule les seuils d'équité (%) pour CALL / RAISE / RAISE FORT
    selon la street, le nombre d'adversaires et le profil de risque.
    """
    n_opp = max(1, int(num_opponents))
    fair_eq = 100.0 / (n_opp + 1)

    if board_len < 3:
        t_call = fair_eq
        t_raise = fair_eq + 6.0 + 3.0 * min(3, n_opp - 1)
        t_raise_fort = min(92.0, t_raise + 12.0)
    else:
        river_adj = 3.0 if board_len >= 5 else 0.0
        t_call = fair_eq * 0.90
        t_raise = 100.0 * (0.64 ** (n_opp ** 0.42)) + river_adj
        t_raise_fort = max(t_raise + 14.0, 100.0 * (0.80 ** (n_opp ** 0.45)) + river_adj * 0.5)

    if risk_profile == 'prudent':
        t_call += 2.5
        t_raise += 3.5
        t_raise_fort += 4.0
    elif risk_profile == 'agressif':
        t_call -= 2.5
        t_raise -= 3.5
        t_raise_fort -= 4.0

    return {
        'call': round(min(90.0, max(12.0, t_call)), 1),
        'raise': round(min(94.0, max(20.0, t_raise)), 1),
        'raise_fort': round(min(97.0, max(28.0, t_raise_fort)), 1),
    }


def _classify_postflop_hand_strength(
    hole_cards: list[tuple[str, str]],
    board: list[tuple[str, str]],
    category: int,
) -> tuple[int, bool]:
    """
    Distingue la force réelle de la main par rapport au board :
    retourne (effective_category, is_top_or_over_pair).
    Évite de traiter une paire du board + petite paire comme une vraie Double Paire,
    ou une 2e paire (ex: QQ sur K-J-9) comme une overpaire.
    """
    if len(board) < 3 or len(hole_cards) < 2:
        return category, False

    hole_vals = [card_value(r) for r, _ in hole_cards[:2]]
    board_vals = [card_value(r) for r, _ in board[:5]]
    board_counts: dict[int, int] = {}
    for v in board_vals:
        board_counts[v] = board_counts.get(v, 0) + 1
    board_max_val = max(board_vals)
    board_pairs = sorted((v for v, c in board_counts.items() if c >= 2), reverse=True)
    board_has_trips = any(c >= 3 for c in board_counts.values())
    hole_is_pocket_pair = (hole_vals[0] == hole_vals[1])

    if category <= -1:
        return -1, False

    if category == 0:
        if board_pairs:
            return -1, False
        p_val = (
            hole_vals[0]
            if hole_is_pocket_pair
            else next((v for v in hole_vals if v in board_counts), -1)
        )
        return 0, p_val >= board_max_val

    if category == 1:
        if not board_pairs:
            return 1, True
        if len(board_pairs) >= 2:
            if hole_is_pocket_pair and hole_vals[0] > board_pairs[1]:
                return 0, hole_vals[0] >= board_max_val
            matched = [v for v in hole_vals if v in board_counts and v not in board_pairs and v > board_pairs[1]]
            if matched:
                best_p = max(matched)
                return 0, best_p >= board_max_val
            return -1, False
        bp = board_pairs[0]
        my_p = (
            hole_vals[0]
            if (hole_is_pocket_pair and hole_vals[0] != bp)
            else max((v for v in hole_vals if v in board_counts and v != bp), default=-1)
        )
        return 0, (my_p > bp and my_p >= board_max_val)

    if category == 2:
        if board_has_trips:
            return -1, False
        return 2, True

    return category, True


def _estimate_opponent_range(
    board_len: int,
    to_call: int | None,
    effective_pot: int | None,
    stack_info: dict,
    risk_profile: str,
    pre_bet_pot: int | None = None,
    num_opponents: int = 1,
    prior_aggression: int = 0,
    preflop_raised: bool = False,
    prev_street_checked: bool = False,
    faced_raise_on_street: bool = False,
) -> tuple[int, int]:
    """
    Estime (top_frac_pct, bluff_w_pct) de la range du miseur adverse
    en fonction de la street, du sizing relatif au pot pré-mise, du ratio de tapis
    et de l'agression accumulée sur les streets précédentes.
    """
    base_pot = pre_bet_pot if (pre_bet_pot is not None and pre_bet_pot > 0) else effective_pot
    eff_stack = stack_info.get('effective_stack')
    spr_before_bet = (
        (eff_stack / base_pot)
        if (eff_stack is not None and base_pot is not None and base_pot > 0)
        else stack_info.get('spr')
    )
    bet_to_pre = (
        to_call / base_pot
        if (base_pot is not None and base_pot > 0 and to_call is not None and to_call > 0)
        else 0.5
    )
    call_ratio = stack_info.get('call_stack_ratio')
    delayed_limped_bet = False

    if board_len < 3:
        is_shove = bool(
            (call_ratio is not None and call_ratio >= 0.45)
            or (call_ratio is None and bet_to_pre >= 1.5)
        )
        is_bb_limp = bool(
            effective_pot is not None
            and to_call is not None
            and abs(effective_pot - 1.5 * to_call) <= 1
        )
        if is_shove:
            if spr_before_bet is not None and spr_before_bet <= 1.8:
                top_frac, bluff_w = 0.42, 0.18
            elif spr_before_bet is not None and spr_before_bet <= 3.5:
                top_frac, bluff_w = 0.22, 0.12
            else:
                top_frac, bluff_w = 0.10, 0.08
        elif faced_raise_on_street:
            top_frac, bluff_w = (0.20, 0.14) if num_opponents == 1 else (0.18, 0.12)
        elif call_ratio is not None and call_ratio >= 0.22:
            top_frac, bluff_w = 0.22, 0.15
        elif (
            not is_bb_limp
            and call_ratio is not None
            and call_ratio >= 0.18
            and spr_before_bet is not None
            and spr_before_bet <= 2.5
        ):
            top_frac, bluff_w = 0.24, 0.15
        elif not is_bb_limp and bet_to_pre >= 1.10:
            top_frac, bluff_w = 0.24, 0.15
        elif not is_bb_limp and bet_to_pre >= 0.65:
            top_frac, bluff_w = 0.30, 0.18
        else:
            top_frac, bluff_w = 0.65, 0.30
    else:
        if bet_to_pre <= 0.35:
            top_frac, bluff_w = 0.50, 0.35
        elif bet_to_pre <= 0.55:
            top_frac, bluff_w = 0.36, 0.28
        elif bet_to_pre <= 0.80:
            top_frac, bluff_w = 0.24, 0.22
        elif spr_before_bet is not None and spr_before_bet <= 1.0:
            top_frac, bluff_w = 0.20, 0.18
        else:
            top_frac, bluff_w = 0.16, 0.16

        delayed_limped_bet = bool(
            board_len >= 4
            and not preflop_raised
            and prev_street_checked
            and bet_to_pre <= 0.75
            and not faced_raise_on_street
        )
        if delayed_limped_bet:
            top_frac = max(top_frac, 0.42)
            bluff_w = max(bluff_w, 0.32)
        elif faced_raise_on_street:
            top_frac = min(top_frac, 0.16 if board_len >= 5 else 0.24)
            bluff_w = min(bluff_w, 0.10 if board_len >= 5 else 0.16)
        elif board_len >= 5:
            top_frac *= 0.90
            bluff_w *= 0.85

    agg = 0 if delayed_limped_bet else min(3, max(0, int(prior_aggression)))
    if agg > 0:
        top_frac *= 0.72 ** agg
        bluff_w *= 0.80 ** agg

    extra_opp = min(3, max(0, int(num_opponents) - 1))
    if extra_opp > 0:
        top_frac *= 0.85 ** extra_opp
        bluff_w *= 0.85 ** extra_opp

    if risk_profile == 'prudent':
        top_frac *= 0.85
        bluff_w *= 0.80
    elif risk_profile == 'agressif':
        top_frac = min(1.0, top_frac * 1.12)
        bluff_w = min(0.60, bluff_w * 1.15)

    min_top = (
        10 if (faced_raise_on_street and board_len >= 5)
        else (20 if (board_len >= 3 and preflop_raised) else (15 if board_len >= 3 else 10))
    )
    min_bluff = 5 if (faced_raise_on_street and board_len >= 5) else (10 if board_len >= 3 else 5)
    top_pct = max(min_top, min(100, int(round(top_frac * 100.0 / 5.0) * 5)))
    bluff_pct = max(min_bluff, min(100, int(round(bluff_w * 100.0 / 5.0) * 5)))
    return top_pct, bluff_pct


def _estimate_check_range(
    prior_aggression: int,
    risk_profile: str,
    num_opponents: int = 1,
) -> tuple[int, int]:
    """
    Estime (top_frac_pct, bluff_w_pct) sur une street en check/parole après
    une ou plusieurs streets d'agression adverse (évite le reset à 100% aléatoire).
    """
    if prior_aggression <= 1:
        top_frac, bluff_w = 0.45, 0.30
    elif prior_aggression == 2:
        top_frac, bluff_w = 0.25, 0.20
    else:
        top_frac, bluff_w = 0.18, 0.15

    extra_opp = min(3, max(0, int(num_opponents) - 1))
    if extra_opp > 0:
        top_frac *= 0.88 ** extra_opp

    if risk_profile == 'prudent':
        top_frac *= 0.85
        bluff_w *= 0.80
    elif risk_profile == 'agressif':
        top_frac = min(1.0, top_frac * 1.12)
        bluff_w = min(0.60, bluff_w * 1.15)

    top_pct = max(15, min(100, int(round(top_frac * 100.0 / 5.0) * 5)))
    bluff_pct = max(10, min(100, int(round(bluff_w * 100.0 / 5.0) * 5)))
    return top_pct, bluff_pct


def _format_sizing_hint(
    action: str,
    pot: int | None,
    to_call: int | None,
    pot_odds: float | None,
    stack_info: dict,
    can_check: bool | None,
    call_is_all_in: bool = False,
) -> str:
    """Produit une suggestion de mise réaliste en fraction de pot et en jetons."""
    eff_stack = stack_info.get('effective_stack')

    def _cap_amount(raw_amt: int) -> int:
        if eff_stack is not None and eff_stack > 0:
            return min(raw_amt, eff_stack)
        return raw_amt

    if action == 'ALL-IN':
        if eff_stack is not None:
            return f"Tapis effectif : {eff_stack} (main monstrueuse / pot engagé)"
        return "Tapis (main monstrueuse / pot engagé)"

    if action == 'RAISE FORT':
        if pot is not None and pot > 0:
            target = _cap_amount(int(round(pot * 0.75)))
            prefix = "Miser" if can_check is True else "Relancer"
            return f"{prefix} ~2/3–3/4 Pot (~{target})"
        return "Mise : 2/3 – 3/4 Pot (très forte valeur)"

    if action == 'RAISE':
        if pot is not None and pot > 0:
            target = _cap_amount(int(round(pot * 0.50)))
            prefix = "Miser" if can_check is True else "Relancer"
            return f"{prefix} ~1/2 Pot (~{target})"
        return "Mise : 1/3 – 1/2 Pot (bonne valeur)"

    if action == 'CALL':
        if call_is_all_in and to_call is not None and to_call > 0 and pot_odds is not None:
            return f"Suivre Tapis {to_call} (cote : {pot_odds:.0f}%)"
        if to_call is not None and to_call > 0 and pot_odds is not None:
            return f"Suivre {to_call} (cote du pot : {pot_odds:.0f}%)"
        if to_call is not None and to_call > 0:
            return f"Suivre {to_call} (contrôle de pot)"
        return "Suivre (contrôle / tirage)"

    if action == 'CHECK':
        return "Check gratuit — aucun risque"

    if action == 'FOLD':
        if to_call is not None and to_call > 0 and pot_odds is not None:
            return f"Trop risqué : {to_call} à suivre (cote : {pot_odds:.0f}%)"
        return "Trop risqué / main trop faible"

    return ""


def recommend_poker_decision(
    hole_cards: list[tuple[str, str]],
    board: list[tuple[str, str]],
    num_opponents: int = 1,
    pot: int | None = None,
    to_call: int | None = None,
    can_check: bool | None = None,
    player_stack: int | None = None,
    opponent_stacks: list[int] | None = None,
    n_sims: int = 2500,
    strategy_cfg: dict | None = None,
    prior_aggression: int = 0,
    preflop_raised: bool = False,
    prev_street_checked: bool = False,
    max_callable_pot: int | None = None,
    faced_raise_on_street: bool = False,
    hero_preflop_aggressor: bool = False,
) -> dict:
    """
    Évalue la main, les tapis, le SPR et retourne un dictionnaire complet de décision :
    {action, wr, effective_wr, hand_desc, category, sizing_hint, stack_info, pot_odds, risk_note}.
    """
    n_opp = max(1, int(num_opponents))
    if (
        to_call is not None
        and to_call > 0
        and player_stack is not None
        and player_stack > 0
        and to_call > player_stack
    ):
        to_call = int(player_stack)

    valid_opp = [int(s) for s in (opponent_stacks or []) if s is not None and s > 0]
    max_opp = max(valid_opp) if valid_opp else None
    call_pot = pot
    if (
        call_pot is not None
        and call_pot > 0
        and to_call is not None
        and to_call > 0
        and player_stack is not None
        and player_stack > 0
        and to_call >= player_stack
    ):
        if max_callable_pot is not None and max_callable_pot > 0 and call_pot > max_callable_pot:
            call_pot = max_callable_pot
        elif n_opp == 1 and max_opp is not None and max_opp > player_stack and call_pot > max_opp:
            call_pot = max(to_call, call_pot - (max_opp - player_stack))
        elif n_opp >= 2 and call_pot > (n_opp + 2) * player_stack:
            call_pot = (n_opp + 1) * player_stack

    if call_pot is not None and call_pot > 0 and to_call is not None and to_call > 0:
        if call_pot < to_call:
            effective_pot = call_pot + to_call
            pre_bet_pot = call_pot
        else:
            effective_pot = call_pot
            pre_bet_pot = (call_pot - to_call) if (call_pot - to_call) >= max(10, int(0.05 * call_pot)) else call_pot
    else:
        effective_pot = call_pot
        pre_bet_pot = call_pot
    if len(hole_cards) < 2:
        return {
            'action': None,
            'wr': 0.0,
            'effective_wr': 0.0,
            'hand_desc': '--',
            'category': -1,
            'sizing_hint': '',
            'stack_info': analyze_stacks(effective_pot, to_call, player_stack, opponent_stacks),
            'pot_odds': calculate_pot_odds(effective_pot, to_call),
            'risk_note': '',
            'call_is_all_in': False,
            'recommended_preset': None,
            'short_stack_push': False,
        }

    cfg = strategy_cfg or {}
    risk_profile = str(cfg.get('risk_profile', 'equilibre')).lower()
    allow_all_in = bool(cfg.get('allow_all_in', True))
    short_stack_push_fold = bool(cfg.get('short_stack_push_fold', False))
    short_stack_push_bb = float(cfg.get('short_stack_push_bb', 7.0))
    all_in_min_equity = float(cfg.get('all_in_min_equity', 88.0))
    all_in_max_spr = float(cfg.get('all_in_max_spr', 1.8))

    raw_cards = list(hole_cards[:2]) + list(board[:5])
    unknown_suits = count_unknown_suits(raw_cards)
    norm = _normalize_visible_cards(raw_cards)
    norm_hole = norm[:2]
    norm_board = norm[2:]
    postflop = len(norm_board) >= 3

    category, _, hand_desc = evaluate_best_hand(norm_hole + norm_board)
    stack_info = analyze_stacks(effective_pot, to_call, player_stack, opponent_stacks)
    pot_odds = calculate_pot_odds(effective_pot, to_call)

    preflop_top_pct = (
        (45 if risk_profile == 'prudent' else (50 if risk_profile == 'equilibre' else 60))
        if (postflop and preflop_raised)
        else 100
    )

    is_btn_unraised = bool(
        not postflop
        and not faced_raise_on_street
        and prior_aggression == 0
        and to_call is not None
        and to_call > 0
        and effective_pot is not None
        and effective_pot > 0
        and abs(effective_pot - 1.5 * to_call) <= 2
        and (player_stack is None or player_stack <= 0 or to_call < 0.55 * player_stack)
    )
    is_unraised_blinds = bool(
        is_btn_unraised
        or (
            not postflop
            and not faced_raise_on_street
            and prior_aggression == 0
            and to_call is not None
            and to_call > 0
            and effective_pot is not None
            and effective_pot > 0
            and abs(effective_pot - 3.0 * to_call) <= 2
            and (player_stack is None or player_stack <= 0 or to_call < 0.55 * player_stack)
        )
    )
    opp_corrected_3way = False
    if is_btn_unraised and n_opp == 1:
        live_opp = [s for s in stack_info['opponent_stacks'] if s >= max(50, int(to_call))]
        if len(live_opp) >= 2:
            n_opp = min(len(live_opp), 2)
            opp_corrected_3way = True

    thresholds = get_action_thresholds(n_opp, len(norm_board), risk_profile=risk_profile)

    if can_check is False and to_call is not None and to_call > 0 and not is_unraised_blinds:
        top_pct, bluff_pct = _estimate_opponent_range(
            board_len=len(norm_board),
            to_call=to_call,
            effective_pot=effective_pot,
            stack_info=stack_info,
            risk_profile=risk_profile,
            pre_bet_pot=pre_bet_pot,
            num_opponents=n_opp,
            prior_aggression=prior_aggression,
            preflop_raised=preflop_raised,
            prev_street_checked=prev_street_checked,
            faced_raise_on_street=faced_raise_on_street,
        )
        wr, range_wr = simulate_holdem_equity(
            norm_hole,
            norm_board,
            n_opp,
            n_sims=n_sims,
            top_frac_pct=top_pct,
            bluff_w_pct=bluff_pct,
            preflop_top_pct=preflop_top_pct,
        )
    elif prior_aggression >= 1:
        top_pct, bluff_pct = _estimate_check_range(
            prior_aggression=prior_aggression,
            risk_profile=risk_profile,
            num_opponents=n_opp,
        )
        wr, range_wr = simulate_holdem_equity(
            norm_hole,
            norm_board,
            n_opp,
            n_sims=n_sims,
            top_frac_pct=top_pct,
            bluff_w_pct=bluff_pct,
            preflop_top_pct=preflop_top_pct,
        )
    else:
        wr = simulate_holdem(norm_hole, norm_board, n_opp, n_sims=n_sims)
        range_wr = wr

    suit_pen = (2.5 if postflop else 1.0) if unknown_suits > 0 else 0.0
    effective_wr = max(0.0, round(range_wr - suit_pen, 1))

    effective_category, is_top_or_over_pair = (
        _classify_postflop_hand_strength(norm_hole, norm_board, category)
        if postflop
        else (category, False)
    )

    # Conditions d'autorisation du ALL-IN
    spr = stack_info.get('spr')
    p_stack = stack_info.get('player_stack')
    call_is_all_in = bool(can_check is False and p_stack is not None and to_call is not None and to_call >= 0.80 * p_stack)
    fair_eq = 100.0 / (n_opp + 1)
    is_premium_pair = (
        not postflop
        and norm_hole[0][0] == norm_hole[1][0]
        and norm_hole[0][0] in ('A', 'K', 'Q')
    )

    eff_all_in_max_spr = (
        min(all_in_max_spr, 1.0)
        if risk_profile == 'prudent'
        else (min(all_in_max_spr, 1.4) if risk_profile == 'equilibre' else all_in_max_spr)
    )
    all_in_eq_adj = 6.0 if risk_profile == 'prudent' else (-4.0 if risk_profile == 'agressif' else 0.0)

    multiway_allin_bonus = 4.0 * min(3, max(0, n_opp - 1))
    if not postflop:
        short_stack_all_in = spr is not None and (
            (spr <= min(1.0, eff_all_in_max_spr) and effective_wr >= fair_eq + 4.0 + all_in_eq_adj)
            or (spr <= eff_all_in_max_spr and effective_wr >= fair_eq + 10.0 + all_in_eq_adj)
            or (is_premium_pair and spr <= (2.5 if risk_profile == 'prudent' else 3.5) and effective_wr >= fair_eq + 18.0 + all_in_eq_adj)
        )
    else:
        tp_max_spr = min(eff_all_in_max_spr, 0.9 if risk_profile == 'prudent' else 1.2)
        short_stack_all_in = spr is not None and (
            (
                effective_category >= 1
                and spr <= eff_all_in_max_spr
                and effective_wr >= fair_eq + 14.0 + multiway_allin_bonus + all_in_eq_adj
            )
            or (
                effective_category == 0
                and is_top_or_over_pair
                and n_opp == 1
                and spr <= tp_max_spr
                and effective_wr >= fair_eq + 18.0 + multiway_allin_bonus + all_in_eq_adj
            )
            or (
                effective_category == 0
                and not is_top_or_over_pair
                and spr <= 0.45
                and effective_wr >= fair_eq + 16.0 + multiway_allin_bonus + all_in_eq_adj
            )
        )

    monster_postflop_all_in = (
        postflop
        and effective_category >= 2
        and wr >= all_in_min_equity
        and effective_wr >= (82.0 if risk_profile == 'prudent' else 78.0)
        and (spr is None or spr <= (2.5 if risk_profile == 'prudent' else 3.5))
    )

    can_all_in = (
        allow_all_in
        and unknown_suits == 0
        and not call_is_all_in
        and (short_stack_all_in or monster_postflop_all_in)
    )

    # Prudence post-flop : RAISE FORT exige une vraie main faite (ou très forte équité)
    river_one_pair_pot_control = bool(
        postflop
        and len(norm_board) >= 5
        and risk_profile == 'prudent'
        and effective_category == 0
        and prior_aggression >= 1
    )
    made_hand_ok = (not river_one_pair_pot_control) and (
        (not postflop)
        or (effective_category >= 1)
        or (effective_category == 0 and is_top_or_over_pair and effective_wr >= 72.0)
        or (effective_wr >= 84.0)
    )

    is_pocket_pair = (
        not postflop
        and norm_hole[0][0] == norm_hole[1][0]
    )
    short_stack_steal = bool(spr is not None and spr <= 5.0)
    open_raise_thr = (
        (52.5 if short_stack_steal else 54.5) if n_opp == 1
        else (38.5 if short_stack_steal else 40.5)
    )
    if not postflop and n_opp == 1 and is_pocket_pair:
        open_raise_thr = min(open_raise_thr, 50.0)

    hu_flop_cbet = bool(
        postflop
        and len(norm_board) == 3
        and n_opp == 1
        and hero_preflop_aggressor
        and (can_check is True or to_call == 0)
        and prior_aggression == 0
        and effective_wr >= 44.0
    )

    pot_committed_call = False
    if can_check is True or to_call == 0:
        eff_open_raise = (
            min(thresholds['raise'], open_raise_thr)
            if (not postflop and prior_aggression == 0)
            else thresholds['raise']
        )
        if can_all_in:
            action = "ALL-IN"
        elif river_one_pair_pot_control and effective_wr < thresholds['raise'] + 4.0:
            action = "CHECK"
        elif effective_wr >= thresholds['raise_fort'] and made_hand_ok:
            action = "RAISE FORT"
        elif effective_wr >= eff_open_raise or hu_flop_cbet:
            action = "RAISE"
        else:
            action = "CHECK"
    elif effective_pot is not None and effective_pot > 0 and to_call is not None and to_call > 0 and pot_odds is not None:
        if risk_profile == 'prudent':
            call_margin = (3.5 if pot_odds <= 22.0 else 6.0) if n_opp >= 2 else (2.0 if pot_odds <= 22.0 else 4.5)
        elif risk_profile == 'agressif':
            call_margin = (1.0 if pot_odds <= 22.0 else 1.5) if n_opp >= 2 else 0.0
        else:
            call_margin = (1.5 if pot_odds <= 22.0 else 3.5) if n_opp >= 2 else (0.0 if pot_odds <= 22.0 else 2.0)

        eff_call = round(pot_odds + call_margin, 1)
        if not postflop:
            eff_raise = max(eff_call + 10.0, fair_eq + 10.0 + 4.0 * min(2, n_opp - 1))
        else:
            eff_raise = max(eff_call + 18.0, 58.0 if n_opp == 1 else max(46.0, fair_eq + 16.0))

        if is_unraised_blinds and not call_is_all_in:
            if n_opp >= 2:
                if risk_profile == 'prudent':
                    eff_call = round(max(fair_eq + 3.5, pot_odds - 3.0), 1)
                eff_raise = min(eff_raise, open_raise_thr)
            else:
                if risk_profile == 'prudent':
                    eff_call = max(eff_call, 42.0)
                eff_raise = min(eff_raise, open_raise_thr)
        elif not postflop and n_opp == 1 and risk_profile == 'prudent' and not call_is_all_in:
            eff_call = max(eff_call, 39.0)

        if not postflop and faced_raise_on_street:
            eff_raise = max(eff_raise, 64.0 if n_opp == 1 else 54.0)

        eff_raise_fort = min(95.0, eff_raise + 14.0)

        if call_is_all_in:
            action = "CALL" if effective_wr >= eff_call else "FOLD"
        elif can_all_in:
            action = "ALL-IN"
        elif effective_wr >= eff_raise_fort and made_hand_ok:
            action = "RAISE FORT"
        elif effective_wr >= eff_raise:
            action = "RAISE"
        elif effective_wr >= eff_call:
            action = "CALL"
        else:
            action = "FOLD"

        if (
            action == "FOLD"
            and postflop
            and spr is not None
            and spr <= 0.15
            and pot_odds <= 15.0
            and wr >= max(pot_odds + 2.0, 12.0)
            and (effective_wr >= pot_odds * 0.85 or category >= 1)
        ):
            action = "CALL"
            pot_committed_call = True

        is_ak = (
            not postflop
            and {norm_hole[0][0], norm_hole[1][0]} == {'A', 'K'}
        )
        if (
            not postflop
            and faced_raise_on_street
            and action in ('RAISE', 'RAISE FORT')
            and not is_premium_pair
            and not is_ak
            and effective_wr < (68.0 if n_opp == 1 else 58.0)
        ):
            action = "CALL" if effective_wr >= eff_call else "FOLD"

        if (
            action in ('RAISE', 'RAISE FORT')
            and p_stack is not None
            and to_call >= 0.55 * p_stack
        ):
            if allow_all_in and unknown_suits == 0:
                action = "ALL-IN"
            else:
                action = "CALL" if effective_wr >= eff_call else "FOLD"
    else:
        if can_all_in:
            action = "ALL-IN"
        elif effective_wr >= thresholds['raise_fort'] and made_hand_ok:
            action = "RAISE FORT"
        elif effective_wr >= thresholds['raise']:
            action = "RAISE"
        elif effective_wr >= thresholds['call']:
            action = "CALL"
        else:
            action = "FOLD"
        if (
            not allow_all_in
            and can_check is False
            and action in ('RAISE', 'RAISE FORT')
            and p_stack is not None
            and to_call is not None
            and to_call >= 0.55 * p_stack
        ):
            action = "CALL" if effective_wr >= thresholds['call'] else "FOLD"

    # Prudence supplémentaire si une enseigne est inconnue et que la main semble être une couleur
    if unknown_suits > 0 and action == 'RAISE FORT':
        if category in (4, 7, 8):
            action = "RAISE"

    # Mode Push/Fold automatique uniquement en short-stack critique préflop (<= N big blinds)
    est_bb: float | None = None
    if not postflop and effective_pot is not None and effective_pot > 0:
        if is_unraised_blinds and to_call is not None and to_call > 0:
            est_bb = (2.0 * to_call) if abs(effective_pot - 3.0 * to_call) <= 2 else float(to_call)
        elif can_check is True or to_call == 0:
            est_bb = effective_pot / (2.0 if n_opp == 1 else 3.0)
    eff_stack_val = stack_info.get('effective_stack')
    stack_bb = (eff_stack_val / est_bb) if (eff_stack_val is not None and est_bb is not None and est_bb > 0) else None
    is_short_stack_push = False
    if short_stack_push_fold and not postflop and unknown_suits == 0 and not call_is_all_in:
        if (is_unraised_blinds or can_check is True or to_call == 0) and stack_bb is not None and stack_bb <= short_stack_push_bb:
            if n_opp == 1:
                push_thr = 47.0 if stack_bb <= 4.0 else 51.0
                if effective_wr >= push_thr:
                    action = "ALL-IN"
                    is_short_stack_push = True
                elif is_unraised_blinds and stack_bb <= 4.5:
                    action = "FOLD"
            else:
                push_thr = 39.5 if stack_bb <= 5.0 else 43.0
                if effective_wr >= push_thr:
                    action = "ALL-IN"
                    is_short_stack_push = True
        elif can_check is False and not is_unraised_blinds and spr is not None and spr <= 2.2:
            reshove_thr = 56.0 if n_opp == 1 else 46.0
            if effective_wr >= reshove_thr:
                action = "ALL-IN"
                is_short_stack_push = True

    tc = to_call if (can_check is False and to_call is not None and to_call > 0) else 0
    est_pot_cost = (tc + effective_pot + tc) if effective_pot is not None else None
    est_half_cost = (tc + 0.5 * (effective_pot + tc)) if effective_pot is not None else None
    half_stack_limit = 0.55 if tc > 0 else 0.65
    recommended_preset = None
    if action == 'ALL-IN':
        recommended_preset = 'size_max'
    elif action == 'RAISE FORT':
        if est_pot_cost is None or p_stack is None or est_pot_cost < 0.65 * p_stack:
            recommended_preset = 'size_pot'
        elif est_half_cost < half_stack_limit * p_stack:
            recommended_preset = 'size_half'
        else:
            recommended_preset = 'size_min'
    elif action == 'RAISE':
        if hu_flop_cbet and effective_wr < 54.0:
            recommended_preset = 'size_min'
        elif est_half_cost is None or p_stack is None or est_half_cost < half_stack_limit * p_stack:
            recommended_preset = 'size_half'
        else:
            recommended_preset = 'size_min'

    sizing_hint = _format_sizing_hint(
        action,
        effective_pot,
        to_call,
        pot_odds,
        stack_info,
        can_check,
        call_is_all_in=call_is_all_in,
    )
    risk_notes: list[str] = []
    if is_short_stack_push and stack_bb is not None:
        risk_notes.append(f"Push {stack_bb:.1f}BB")
    if opp_corrected_3way:
        risk_notes.append("3-way (opp_stacks)")
    if pot_committed_call:
        risk_notes.append("pot-committed (SPR<=0.15)")
    if effective_wr < wr - 0.5:
        risk_notes.append(f"vs mise: {effective_wr:.1f}%")
    if unknown_suits > 0:
        risk_notes.append("enseigne(s) incertaine(s)")
    if prior_aggression >= 1:
        risk_notes.append(f"agression adv: {prior_aggression}")
    if spr is not None:
        risk_notes.append(f"SPR {spr:.1f}")

    return {
        'action': action,
        'wr': wr,
        'effective_wr': effective_wr,
        'hand_desc': hand_desc,
        'category': category,
        'sizing_hint': sizing_hint,
        'stack_info': stack_info,
        'pot_odds': pot_odds,
        'risk_note': ", ".join(risk_notes),
        'call_is_all_in': call_is_all_in,
        'recommended_preset': recommended_preset,
        'short_stack_push': is_short_stack_push,
    }


def recommend_poker_action(
    hole_cards: list[tuple[str, str]],
    board: list[tuple[str, str]],
    num_opponents: int = 1,
    pot: int | None = None,
    to_call: int | None = None,
    can_check: bool | None = None,
    player_stack: int | None = None,
    opponent_stacks: list[int] | None = None,
    n_sims: int = 2500,
    strategy_cfg: dict | None = None,
    prior_aggression: int = 0,
    preflop_raised: bool = False,
    prev_street_checked: bool = False,
    max_callable_pot: int | None = None,
) -> tuple[str | None, float, str]:
    """
    Wrapper compatible retournant (action_label, win_rate_pct, hand_description),
    ou (None, 0.0, '--') si < 2 cartes joueur.
    """
    dec = recommend_poker_decision(
        hole_cards=hole_cards,
        board=board,
        num_opponents=num_opponents,
        pot=pot,
        to_call=to_call,
        can_check=can_check,
        player_stack=player_stack,
        opponent_stacks=opponent_stacks,
        n_sims=n_sims,
        strategy_cfg=strategy_cfg,
        prior_aggression=prior_aggression,
        preflop_raised=preflop_raised,
        prev_street_checked=prev_street_checked,
        max_callable_pot=max_callable_pot,
    )
    return dec['action'], dec['wr'], dec['hand_desc']


class PokerSessionStats:
    """Suivi des statistiques de session Poker (mains, actions et profit)."""

    def __init__(self):
        self.hands: int = 0
        self.actions_count: dict[str, int] = {
            'FOLD': 0,
            'CHECK': 0,
            'CALL': 0,
            'RAISE': 0,
            'RAISE FORT': 0,
        }
        self.session_profit: int | None = None
        self._last_hand_key: tuple | None = None

    def reset(self) -> None:
        self.hands = 0
        for k in self.actions_count:
            self.actions_count[k] = 0
        self.session_profit = None
        self._last_hand_key = None

    def record_hand(self, hole_cards_key: tuple | None) -> bool:
        if not hole_cards_key or len(hole_cards_key) < 2:
            return False
        if hole_cards_key != self._last_hand_key:
            self._last_hand_key = hole_cards_key
            self.hands += 1
            return True
        return False

    def record_action(self, action: str | None) -> None:
        if not action:
            return
        act = str(action).upper()
        self.actions_count[act] = self.actions_count.get(act, 0) + 1

    def update_profit(self, session_profit: int | None) -> None:
        if session_profit is not None:
            self.session_profit = int(session_profit)

    def format_summary(self) -> str:
        profit = self.session_profit
        prof_str = f"{profit:+d}" if profit is not None else "--"
        f_cnt = self.actions_count.get('FOLD', 0)
        c_cnt = self.actions_count.get('CHECK', 0) + self.actions_count.get('CALL', 0)
        r_cnt = (
            self.actions_count.get('RAISE', 0)
            + self.actions_count.get('RAISE FORT', 0)
            + self.actions_count.get('ALL-IN', 0)
        )
        return f"Session: {self.hands}M | Profit: {prof_str} | F:{f_cnt} C:{c_cnt} R:{r_cnt}"
