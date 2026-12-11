"""
blackjack_engine.py — Moteur mathématique exact (PD) et Monte Carlo pour le Blackjack.

Module pur sans dépendance graphique (Tkinter/PIL/OCR).
"""

from functools import lru_cache
import random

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
    """Ajoute une carte (1..10) à un état (total, is_soft) en gérant les As."""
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
    """Espérance exacte de Stand pour une valeur joueur pv contre dealer_up."""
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
    """Espérance exacte de Hit avec continuation optimale."""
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
    """Espérance optimale (max entre Stand et Hit) à partir d'un état donné."""
    if total > 21:
        return -1.0
    if total == 21:
        return ev_stand(21, dealer_up, hit_soft_17)
    return max(ev_stand(total, dealer_up, hit_soft_17), ev_hit(total, is_soft, dealer_up, hit_soft_17))


@lru_cache(maxsize=None)
def ev_double(total: int, is_soft: bool, dealer_up: int, hit_soft_17: bool = False) -> float:
    """Espérance exacte de Double (1 carte tirée, mise x2)."""
    ev = 0.0
    for card, weight in DRAW_WEIGHTS:
        nt, _ = _add_card(total, is_soft, card)
        ev += weight * (2.0 * (-1.0 if nt > 21 else ev_stand(nt, dealer_up, hit_soft_17)))
    return ev


@lru_cache(maxsize=None)
def ev_split(pair_val: int, dealer_up: int, hit_soft_17: bool = False, das: bool = True) -> float:
    """Espérance exacte de Split des 2 mains (1 carte pour les As, DAS optionnel)."""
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
    """Politique optimale exacte pour savoir s'il faut continuer à tirer."""
    pv, is_soft = hand_value(cards)
    if pv >= 21:
        return False
    return ev_hit(pv, is_soft, dealer_up, hit_soft_17) > ev_stand(pv, dealer_up, hit_soft_17)


def simulate_action(action: str, player_vals: list[int], dealer_up: int, hit_soft_17: bool = False) -> int:
    """Simule une manche aléatoire (simule les 2 mains séparément en cas de Split)."""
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
    """Estime les EV via n simulations Monte Carlo indépendantes."""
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


def action_evs(
    player_ranks: list[str],
    dealer_rank: str,
    hit_soft_17: bool = False,
    das: bool = True,
    is_split_hand: bool = False,
    allow_resplit: bool = False,
) -> dict[str, float]:
    """Calcule l'espérance exacte (0 variance) de chaque action légale."""
    player_vals = [RANK_VALUES[r] for r in player_ranks]
    dealer_up = RANK_VALUES[dealer_rank]
    pv, is_soft = hand_value(player_vals)
    evs = {
        'stand': ev_stand(pv, dealer_up, hit_soft_17),
        'hit': ev_hit(pv, is_soft, dealer_up, hit_soft_17),
    }
    if len(player_vals) == 2:
        if not is_split_hand or das:
            evs['double'] = ev_double(pv, is_soft, dealer_up, hit_soft_17)
        if player_vals[0] == player_vals[1] and (not is_split_hand or allow_resplit):
            evs['split'] = ev_split(player_vals[0], dealer_up, hit_soft_17, das)
    return evs


def recommend_action(
    player_ranks: list[str],
    dealer_ranks: list[str],
    hit_soft_17: bool = False,
    das: bool = True,
    is_split_hand: bool = False,
    allow_resplit: bool = False,
) -> tuple[str | None, dict[str, float]]:
    """Retourne (meilleure_action, evs), ou (None, {}) si la lecture de table est incomplète."""
    if len(dealer_ranks) < 1 or len(player_ranks) < 2:
        return None, {}
    pv, _ = hand_value([RANK_VALUES[r] for r in player_ranks])
    if pv > 21:
        return 'bust', {}
    evs = action_evs(
        player_ranks,
        dealer_ranks[0],
        hit_soft_17=hit_soft_17,
        das=das,
        is_split_hand=is_split_hand,
        allow_resplit=allow_resplit,
    )
    best = max(evs, key=evs.__getitem__)
    return best, evs


def recommend_split_hands(
    player_hands: list[list[str]],
    dealer_ranks: list[str],
    hit_soft_17: bool = False,
    das: bool = True,
    allow_resplit: bool = False,
) -> list[dict]:
    """Évalue séparément chaque main joueur (simple ou issue d'un split)."""
    is_split_hand = len(player_hands) > 1
    results: list[dict] = []
    for hand in player_hands:
        vals = [RANK_VALUES[r] for r in hand if r in RANK_VALUES]
        total, is_soft = hand_value(vals) if vals else (0, False)
        action, evs = recommend_action(
            hand,
            dealer_ranks,
            hit_soft_17=hit_soft_17,
            das=das,
            is_split_hand=is_split_hand,
            allow_resplit=allow_resplit,
        )
        results.append({
            'cards': list(hand),
            'total': total,
            'is_soft': is_soft,
            'action': action,
            'evs': evs,
        })
    return results
