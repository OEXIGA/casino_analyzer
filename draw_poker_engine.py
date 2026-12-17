"""
draw_poker_engine.py — Moteur combinatoire exact pour le Draw Poker (Video Poker 5 cartes, Jacks or Better).

Calcule les probabilités et l'espérance exacte (EV, sans variance) de chacune des 32
combinaisons de garde possibles pour une main de 5 cartes avec 1 seul remplacement.

Module pur sans dépendance graphique (Tkinter/PIL/OCR).
"""

from functools import lru_cache
from math import comb

from poker_engine import (
    DECK_POOL,
    RANK_ORDER,
    RANKS,
    SUIT_ORDER,
    SUITS,
    _normalize_visible_cards,
    count_unknown_suits,
)

# Table de gains par défaut conforme à la grille Draw Poker (Paire de Valets ou mieux)
DEFAULT_PAYTABLE: dict[str, int] = {
    'royal_flush': 800,
    'straight_flush': 60,
    'four_of_a_kind': 22,
    'full_house': 9,
    'flush': 6,
    'straight': 4,
    'three_of_a_kind': 3,
    'two_pair': 2,
    'jacks_or_better': 1,
    'low_pair': 0,
    'high_card': 0,
}

CATEGORY_LABELS: dict[str, str] = {
    'royal_flush': "Quinte Royale",
    'straight_flush': "Suite de Couleur",
    'four_of_a_kind': "Carré",
    'full_house': "Full House",
    'flush': "Couleur",
    'straight': "Suite",
    'three_of_a_kind': "Brelan",
    'two_pair': "Deux Paires",
    'jacks_or_better': "Paire de Valets ou mieux",
    'low_pair': "Petite Paire (2-10)",
    'high_card': "Carte Haute",
}

PAYTABLE_KEYS: tuple[str, ...] = (
    'royal_flush',
    'straight_flush',
    'four_of_a_kind',
    'full_house',
    'flush',
    'straight',
    'three_of_a_kind',
    'two_pair',
    'jacks_or_better',
)

# 10 suites possibles de 5 cartes (indices 0..12, '2'..'A'), du plus fort au plus faible
_STRAIGHT_RANK_SETS: tuple[frozenset[int], ...] = tuple(
    [frozenset(range(high - 4, high + 1)) for high in range(12, 3, -1)]
    + [frozenset((12, 0, 1, 2, 3))]
)
_ROYAL_RANK_SET: frozenset[int] = frozenset((8, 9, 10, 11, 12))
_JACK_INDEX = RANK_ORDER['J']  # 9 (J=9, Q=10, K=11, A=12)


def build_paytable(paytable: dict | None = None) -> dict[str, int]:
    """Fusionne une table de gains partielle avec DEFAULT_PAYTABLE."""
    merged = dict(DEFAULT_PAYTABLE)
    if paytable:
        for key in PAYTABLE_KEYS:
            if key in paytable and paytable[key] is not None:
                merged[key] = int(paytable[key])
    merged['low_pair'] = 0
    merged['high_card'] = 0
    return merged


def _paytable_key(paytable: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple((k, int(paytable[k])) for k in PAYTABLE_KEYS)


def evaluate_draw_poker_hand(
    cards: list[tuple[str, str]],
    paytable: dict | None = None,
) -> dict:
    """
    Évalue une main de 5 cartes selon la table de gains Draw Poker (Jacks or Better).
    Retourne {'category_key', 'label', 'payout', 'description'}.
    """
    pt = build_paytable(paytable)
    if len(cards) < 5:
        return {
            'category_key': 'high_card',
            'label': '--',
            'payout': 0,
            'description': '--',
        }

    norm = _normalize_visible_cards(list(cards[:5]))
    rank_vals = [RANK_ORDER[r] for r, _ in norm]
    suits = [s for _, s in norm]

    counts_by_val: dict[int, int] = {}
    for rv in rank_vals:
        counts_by_val[rv] = counts_by_val.get(rv, 0) + 1

    sorted_counts = sorted(counts_by_val.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    freq_pattern = [cnt for _, cnt in sorted_counts]

    is_flush = len(set(suits)) == 1
    unique_ranks = frozenset(rank_vals)
    is_straight = len(unique_ranks) == 5 and unique_ranks in _STRAIGHT_RANK_SETS

    if is_flush and is_straight:
        if unique_ranks == _ROYAL_RANK_SET:
            cat = 'royal_flush'
            desc = "Quinte Royale"
        else:
            cat = 'straight_flush'
            high_idx = 3 if unique_ranks == frozenset((12, 0, 1, 2, 3)) else max(unique_ranks)
            desc = f"Suite de Couleur ({RANKS[high_idx]})"
    elif freq_pattern == [4, 1]:
        cat = 'four_of_a_kind'
        desc = f"Carré de {RANKS[sorted_counts[0][0]]}"
    elif freq_pattern == [3, 2]:
        cat = 'full_house'
        desc = f"Full House ({RANKS[sorted_counts[0][0]]}+{RANKS[sorted_counts[1][0]]})"
    elif is_flush:
        cat = 'flush'
        desc = f"Couleur ({suits[0]})"
    elif is_straight:
        cat = 'straight'
        high_idx = 3 if unique_ranks == frozenset((12, 0, 1, 2, 3)) else max(unique_ranks)
        desc = f"Suite ({RANKS[high_idx]})"
    elif freq_pattern == [3, 1, 1]:
        cat = 'three_of_a_kind'
        desc = f"Brelan de {RANKS[sorted_counts[0][0]]}"
    elif freq_pattern == [2, 2, 1]:
        cat = 'two_pair'
        desc = f"Deux Paires ({RANKS[sorted_counts[0][0]]}+{RANKS[sorted_counts[1][0]]})"
    elif freq_pattern == [2, 1, 1, 1]:
        pair_val = sorted_counts[0][0]
        if pair_val >= _JACK_INDEX:
            cat = 'jacks_or_better'
            desc = f"Paire de {RANKS[pair_val]}"
        else:
            cat = 'low_pair'
            desc = f"Petite Paire ({RANKS[pair_val]})"
    else:
        cat = 'high_card'
        desc = f"Carte Haute ({RANKS[max(unique_ranks)]})"

    return {
        'category_key': cat,
        'label': CATEGORY_LABELS[cat],
        'payout': int(pt[cat]),
        'description': desc,
    }


def _evaluate_mask_counts(
    hand_idx: tuple[tuple[int, int], ...],
    unknown_suit_flags: tuple[bool, ...],
    mask: int,
) -> dict[str, int]:
    """
    Calcule le décompte exact (par catégorie) de toutes les issues parmi C(47, d)
    pour un masque de garde donné (bit i = 1 => carte i gardée).
    """
    kept_indices = [i for i in range(5) if (mask >> i) & 1]
    kept_cards = [hand_idx[i] for i in kept_indices]
    m = len(kept_cards)
    d = 5 - m
    total_draws = comb(47, d)

    # Ensemble des 47 cartes restantes (ni gardées, ni jetées)
    hand_set = set(hand_idx)
    rem_rank_counts = [4] * 13
    rem_suit_counts = [13] * 4
    for r, s in hand_idx:
        rem_rank_counts[r] -= 1
        rem_suit_counts[s] -= 1

    # 1. Programmation dynamique exacte sur les 13 rangs
    kept_rank_counts = [0] * 13
    for r, _ in kept_cards:
        kept_rank_counts[r] += 1

    # État : (drawn, n4, n3, n2_high, n2_low) -> nombre de tirages
    dp: dict[tuple[int, int, int, int, int], int] = {(0, 0, 0, 0, 0): 1}
    for r in range(13):
        kr = kept_rank_counts[r]
        rem_r = rem_rank_counts[r]
        is_high = r >= _JACK_INDEX
        next_dp: dict[tuple[int, int, int, int, int], int] = {}
        for (drawn, n4, n3, n2h, n2l), ways in dp.items():
            max_j = min(d - drawn, rem_r)
            for j in range(max_j + 1):
                c_r = kr + j
                nn4 = n4 + (1 if c_r == 4 else 0)
                nn3 = n3 + (1 if c_r == 3 else 0)
                nn2h = n2h + (1 if (c_r == 2 and is_high) else 0)
                nn2l = n2l + (1 if (c_r == 2 and not is_high) else 0)
                state = (drawn + j, nn4, nn3, nn2h, nn2l)
                next_dp[state] = next_dp.get(state, 0) + ways * comb(rem_r, j)
        dp = next_dp

    counts: dict[str, int] = {k: 0 for k in DEFAULT_PAYTABLE}
    total_all_distinct = 0
    for (drawn, n4, n3, n2h, n2l), ways in dp.items():
        if drawn != d:
            continue
        if n4 >= 1:
            counts['four_of_a_kind'] += ways
        elif n3 >= 1 and (n2h + n2l) >= 1:
            counts['full_house'] += ways
        elif n3 >= 1:
            counts['three_of_a_kind'] += ways
        elif (n2h + n2l) >= 2:
            counts['two_pair'] += ways
        elif n2h == 1:
            counts['jacks_or_better'] += ways
        elif n2l == 1:
            counts['low_pair'] += ways
        else:
            total_all_distinct += ways

    # 2. Mains de 5 rangs distincts : Quinte Royale, Suite de Couleur, Couleur, Suite, Carte Haute
    kept_ranks = frozenset(r for r, _ in kept_cards)
    if len(kept_ranks) == m and total_all_distinct > 0:
        any_kept_unknown = any(unknown_suit_flags[i] for i in kept_indices)
        kept_suits = {s for _, s in kept_cards}

        if not any_kept_unknown and len(kept_suits) <= 1:
            compat_suits = list(kept_suits) if kept_suits else [0, 1, 2, 3]
            sf_by_suit = [0, 0, 0, 0]
            for s in compat_suits:
                for st_ranks in _STRAIGHT_RANK_SETS:
                    if not kept_ranks.issubset(st_ranks):
                        continue
                    missing = st_ranks - kept_ranks
                    if all((mr, s) not in hand_set for mr in missing):
                        sf_by_suit[s] += 1
                        if st_ranks == _ROYAL_RANK_SET:
                            counts['royal_flush'] += 1
                        else:
                            counts['straight_flush'] += 1

                flush_total = comb(rem_suit_counts[s], d)
                counts['flush'] += flush_total - sf_by_suit[s]

        total_straights_any = 0
        for st_ranks in _STRAIGHT_RANK_SETS:
            if not kept_ranks.issubset(st_ranks):
                continue
            ways_st = 1
            for mr in (st_ranks - kept_ranks):
                ways_st *= rem_rank_counts[mr]
            total_straights_any += ways_st

        counts['straight'] = total_straights_any - (counts['royal_flush'] + counts['straight_flush'])
        counts['high_card'] = total_all_distinct - (
            counts['royal_flush'] + counts['straight_flush'] + counts['flush'] + counts['straight']
        )

    assert sum(counts.values()) == total_draws, (
        f"Incohérence combinatoire mask={mask}: {sum(counts.values())} != {total_draws}"
    )
    return counts


def evaluate_hold_mask(
    cards: list[tuple[str, str]],
    mask: int,
    paytable: dict | None = None,
) -> dict:
    """
    Évalue exactement un masque de garde (0..31) pour une main de 5 cartes.
    Bit i (0..4) à 1 => garder la carte i (position 1..5).
    """
    pt = build_paytable(paytable)
    raw5 = list(cards[:5])
    unknown_flags = tuple(s not in SUITS for _, s in raw5)
    norm5 = _normalize_visible_cards(raw5)
    hand_idx = tuple((RANK_ORDER[r], SUIT_ORDER[s]) for r, s in norm5)

    counts = _evaluate_mask_counts(hand_idx, unknown_flags, mask)
    d = 5 - sum(1 for i in range(5) if (mask >> i) & 1)
    total_draws = comb(47, d)

    ev = sum(counts[k] * pt[k] for k in counts) / total_draws
    win_count = sum(counts[k] for k in counts if pt[k] >= 1)
    win_prob = win_count / total_draws * 100.0

    keep_positions = tuple(i + 1 for i in range(5) if (mask >> i) & 1)
    keep_cards = tuple(norm5[i] for i in range(5) if (mask >> i) & 1)

    return {
        'mask': mask,
        'keep_positions': keep_positions,
        'keep_cards': keep_cards,
        'draw_count': d,
        'total_draws': total_draws,
        'ev': ev,
        'win_prob': win_prob,
        'counts': counts,
    }


@lru_cache(maxsize=256)
def _solve_draw_poker_cached(
    raw_cards_key: tuple[tuple[str, str], ...],
    paytable_items: tuple[tuple[str, int], ...],
) -> tuple[dict, ...]:
    pt = dict(paytable_items)
    pt['low_pair'] = 0
    pt['high_card'] = 0

    raw5 = list(raw_cards_key)
    unknown_flags = tuple(s not in SUITS for _, s in raw5)
    norm5 = _normalize_visible_cards(raw5)
    hand_idx = tuple((RANK_ORDER[r], SUIT_ORDER[s]) for r, s in norm5)

    results: list[dict] = []
    for mask in range(32):
        counts = _evaluate_mask_counts(hand_idx, unknown_flags, mask)
        d = 5 - sum(1 for i in range(5) if (mask >> i) & 1)
        total_draws = comb(47, d)
        ev = sum(counts[k] * pt[k] for k in counts) / total_draws
        win_count = sum(counts[k] for k in counts if pt[k] >= 1)
        win_prob = win_count / total_draws * 100.0
        keep_positions = tuple(i + 1 for i in range(5) if (mask >> i) & 1)
        keep_cards = tuple(norm5[i] for i in range(5) if (mask >> i) & 1)
        results.append({
            'mask': mask,
            'keep_positions': keep_positions,
            'keep_cards': keep_cards,
            'draw_count': d,
            'total_draws': total_draws,
            'ev': ev,
            'win_prob': win_prob,
            'counts': counts,
        })

    results.sort(
        key=lambda item: (round(item['ev'], 9), round(item['win_prob'], 6), len(item['keep_positions'])),
        reverse=True,
    )
    return tuple(results)


def _format_card(card: tuple[str, str]) -> str:
    return f"{card[0]}{card[1] if card[1] in SUITS else ''}"


def recommend_draw_poker_hold(
    cards: list[tuple[str, str]],
    paytable: dict | None = None,
) -> dict:
    """
    Évalue les 32 stratégies de garde pour 5 cartes de Draw Poker et retourne la recommandation optimale :
    {action, action_text, keep_positions, keep_flags, cards_hint, ev, win_prob,
     current_hand, best_hold, second_best, normalized_cards, unknown_suits}.
    """
    if len(cards) < 5:
        return {
            'action': None,
            'action_text': '--',
            'keep_positions': (),
            'keep_flags': (False, False, False, False, False),
            'cards_hint': '',
            'ev': 0.0,
            'win_prob': 0.0,
            'current_hand': evaluate_draw_poker_hand([], paytable),
            'best_hold': None,
            'second_best': None,
            'normalized_cards': [],
            'unknown_suits': 0,
        }

    raw5 = [(r, s if s in SUITS else '?') for r, s in cards[:5]]
    unknown_suits = count_unknown_suits(raw5)
    norm5 = _normalize_visible_cards(raw5)
    pt = build_paytable(paytable)

    ranked = _solve_draw_poker_cached(tuple(raw5), _paytable_key(pt))
    best = ranked[0]
    second_best = ranked[1] if len(ranked) > 1 else None
    current_hand = evaluate_draw_poker_hand(norm5, pt)

    keep_pos = best['keep_positions']
    keep_flags = tuple((i + 1) in keep_pos for i in range(5))

    if len(keep_pos) == 5:
        action = 'KEEP_ALL'
        action_text = "TOUT GARDER (1-2-3-4-5)"
        cards_hint = f"Main servie : {current_hand['description']} — Aucun remplacement"
    elif len(keep_pos) == 0:
        action = 'DISCARD_ALL'
        action_text = "TOUT REMPLACER"
        cards_hint = "Ne touchez aucune carte — Remplacement des 5 cartes"
    else:
        action = 'KEEP_SOME'
        action_text = "GARDER : " + " • ".join(f"#{p}" for p in keep_pos)
        kept_desc = "  ".join(f"#{p}:{_format_card(norm5[p - 1])}" for p in keep_pos)
        n_replace = 5 - len(keep_pos)
        plural = "s" if n_replace > 1 else ""
        cards_hint = f"Touchez {kept_desc} ({n_replace} remplacée{plural})"

    return {
        'action': action,
        'action_text': action_text,
        'keep_positions': keep_pos,
        'keep_flags': keep_flags,
        'cards_hint': cards_hint,
        'ev': float(best['ev']),
        'win_prob': float(best['win_prob']),
        'current_hand': current_hand,
        'best_hold': best,
        'second_best': second_best,
        'normalized_cards': norm5,
        'unknown_suits': unknown_suits,
    }


def format_hold_summary(hold_item: dict, cards: list[tuple[str, str]]) -> str:
    """Formate brièvement un choix de garde (ex. pour le 2e meilleur choix)."""
    if not hold_item:
        return "--"
    keep_pos = hold_item['keep_positions']
    if len(keep_pos) == 5:
        label = "Tout garder"
    elif len(keep_pos) == 0:
        label = "Tout remplacer"
    else:
        label = " ".join(f"#{p}:{_format_card(cards[p - 1])}" for p in keep_pos)
    return f"{label} ({hold_item['ev']:.2f}x)"


class DrawPokerSessionStats:
    """Suivi des statistiques de session Draw Poker (mains jouées, gains, profit)."""

    def __init__(self):
        self.hands: int = 0
        self.wins: int = 0
        self.last_session_profit: int | None = None
        self.last_gain: int | None = None
        self.last_hand_desc: str = ""

    def reset(self) -> None:
        """Réinitialise les compteurs de session."""
        self.hands = 0
        self.wins = 0
        self.last_session_profit = None
        self.last_gain = None
        self.last_hand_desc = ""

    def update_money(self, session_profit: int | None, gain: int | None = None) -> None:
        """Met à jour le profit de session et le gain courant observés à l'écran."""
        if session_profit is not None:
            self.last_session_profit = int(session_profit)
        if gain is not None:
            self.last_gain = int(gain)

    def record_hand(self, won: bool = False, hand_desc: str = "") -> None:
        """Enregistre une manche complétée (tirage effectué)."""
        self.hands += 1
        if won:
            self.wins += 1
        if hand_desc:
            self.last_hand_desc = str(hand_desc)

    def format_summary(self) -> str:
        """Formate un résumé compact pour l'overlay."""
        profit_txt = (
            "--" if self.last_session_profit is None
            else f"{self.last_session_profit:+d}" if self.last_session_profit != 0 else "0"
        )
        if self.hands > 0:
            return f"Session: {self.hands}M ({self.wins}W) | Profit: {profit_txt}"
        return f"Session: {self.hands}M | Profit: {profit_txt}"
