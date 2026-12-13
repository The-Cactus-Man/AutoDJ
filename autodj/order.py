"""Smart play order: tracks that fit together one after the other.

The cost of going from track a to track b combines
  - tempo: percent apart (B is stretched to A's tempo, then the tempo glides);
    above 8 % it is clearly audible, above 16 % it becomes a cut,
  - key: the Camelot wheel (same, ±1, relative major/minor = good; +2 = lift;
    otherwise a clash), weighted by how sure the key analysis is,
  - style: breakbeat → four-to-the-floor and back are difficult pairs,
  - direction: the tempo may well rise through the evening; going down costs more.

The order is found by nearest neighbour from the starting track and then
improved with 2-opt and or-opt (moving single tracks) on the open path.
"""

from __future__ import annotations

import math

CUT_PCT = 16.0          # same limit as the planner: above this it cuts
SOFT_PCT = 8.0          # above this the tempo change is clearly heard


def camelot(c):
    try:
        return int(c[:-1]), c[-1].upper()
    except (TypeError, ValueError, IndexError):
        return None


def key_cost(ca, cb) -> float:
    """0 = perfect, 1 = good, 2 = lift/okay, 4 = clash."""
    a, b = camelot(ca), camelot(cb)
    if a is None or b is None:
        return 1.5
    (na, la), (nb, lb) = a, b
    step = (nb - na) % 12
    if la == lb:
        if step == 0:
            return 0.0
        if step in (1, 11):
            return 1.0
        if step in (2, 7):          # +2 = energy lift, +7 = semitone lift
            return 2.0
        return 4.0
    if step == 0:                    # relative major/minor (8A <-> 8B)
        return 1.0
    if (la == "A" and step == 1) or (la == "B" and step == 11):
        return 2.0                   # diagonal neighbours
    return 4.0


def tempo_pct(bpm_a, bpm_b) -> float:
    return abs(math.log(bpm_b / bpm_a)) * 100.0


def is_breakbeat(a: dict) -> bool:
    return a.get("phase_source") == "onset"


def cost(a: dict, b: dict) -> float:
    pct = tempo_pct(a["bpm"], b["bpm"])
    c = pct * (1.6 if b["bpm"] < a["bpm"] else 1.0)
    if pct > SOFT_PCT:
        c += 2.0 * (pct - SOFT_PCT)
    if pct > CUT_PCT:
        c += 25.0
    ka, kb = a.get("key") or {}, b.get("key") or {}
    conf = min(1.0, 0.4 + 2.0 * min(ka.get("confidence", 0.3), kb.get("confidence", 0.3)))
    c += 2.0 * conf * key_cost(ka.get("camelot"), kb.get("camelot"))
    if is_breakbeat(a) != is_breakbeat(b):
        c += 6.0
    return c


def path_cost(order, C) -> float:
    return sum(C[order[i]][order[i + 1]] for i in range(len(order) - 1))


def improve(order: list[int], C, max_rounds: int | None = None) -> list[int]:
    """2-opt (reverse a segment) and or-opt (move a segment of 1–3 tracks) on an
    open path; the first node stays put. The cost is not symmetric (going down in
    tempo costs more), so a reversed segment is costed with backward edges via
    prefix sums. Each candidate costs O(1)."""
    order = list(order)
    L = len(order)
    for _ in range(max_rounds or 50 * L * L):
        improved = False
        # 2-opt: reverse order[i..j]
        fwd, bwd = [0.0], [0.0]
        for t in range(L - 1):
            fwd.append(fwd[-1] + C[order[t]][order[t + 1]])
            bwd.append(bwd[-1] + C[order[t + 1]][order[t]])
        for i in range(1, L - 1):
            p = order[i - 1]
            for j in range(i + 1, L):
                a, b = order[i], order[j]
                old = C[p][a] + (fwd[j] - fwd[i])
                new = C[p][b] + (bwd[j] - bwd[i])
                if j + 1 < L:
                    q = order[j + 1]
                    old += C[b][q]
                    new += C[a][q]
                if new < old - 1e-9:
                    order[i:j + 1] = order[i:j + 1][::-1]
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue
        # or-opt: move order[i:i+seg] between two other neighbours
        for seg in (1, 2, 3):
            for i in range(1, L - seg + 1):
                p = order[i - 1]
                f, e = order[i], order[i + seg - 1]
                q = order[i + seg] if i + seg < L else None
                gain = C[p][f] + (C[e][q] - C[p][q] if q is not None else 0.0)
                rest = order[:i] + order[i + seg:]
                for k in range(1, len(rest) + 1):
                    if k == i:
                        continue
                    x = rest[k - 1]
                    y = rest[k] if k < len(rest) else None
                    add = C[x][f] + (C[e][y] - C[x][y] if y is not None else 0.0)
                    if add < gain - 1e-9:
                        order = rest[:k] + order[i:i + seg] + rest[k:]
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return order


def best_order(analyses: list[dict], start: dict | None = None,
               time_budget: float = 0.4) -> list[int]:
    """Indices into `analyses` in smart order. `start` = the playing track (fixed,
    not part of the result). Without a start the slowest is chosen first."""
    n = len(analyses)
    if n <= 1:
        return list(range(n))
    nodes = list(analyses) + ([start] if start is not None else [])
    m = len(nodes)
    C = [[0.0 if i == j else cost(nodes[i], nodes[j]) for j in range(m)] for i in range(m)]
    if start is not None:
        first = n
    else:
        first = min(range(n), key=lambda i: analyses[i]["bpm"])
    others = [i for i in range(m) if i != first]
    if len(others) <= 7:                       # small: try them all
        import itertools
        order = min(([first] + list(p) for p in itertools.permutations(others)),
                    key=lambda o: path_cost(o, C))
        return [i for i in order if i < n]
    # nearest neighbour
    order, left = [first], set(others)
    while left:
        cur = order[-1]
        nxt = min(left, key=lambda j: C[cur][j])
        order.append(nxt)
        left.remove(nxt)
    order = improve(order, C)
    # iterated local search: move a random segment, improve, keep if better
    import random
    import time
    rng = random.Random(len(order))
    best, best_c = order, path_cost(order, C)
    t_end = time.perf_counter() + time_budget
    while time.perf_counter() < t_end:
        o = list(best)
        i = rng.randrange(1, len(o))
        j = rng.randrange(i, min(len(o), i + 6))
        piece = o[i:j + 1]
        del o[i:j + 1]
        k = rng.randrange(1, len(o) + 1)
        o[k:k] = piece[::-1] if rng.random() < 0.5 else piece
        o = improve(o, C)
        c = path_cost(o, C)
        if c < best_c - 1e-9:
            best, best_c = o, c
    return [i for i in best if i < n]


def describe(a: dict, b: dict) -> str:
    """Short text about the transition a → b, for the log."""
    pct = (b["bpm"] / a["bpm"] - 1) * 100
    ka = (a.get("key") or {}).get("camelot") or "?"
    kb = (b.get("key") or {}).get("camelot") or "?"
    kc = key_cost(ka, kb)
    kw = {0.0: "same key", 1.0: "key fits", 2.0: "key lift"}.get(kc, "key clash")
    s = f"{pct:+.1f} %, {ka}→{kb} {kw}"
    if is_breakbeat(a) != is_breakbeat(b):
        s += ", style change"
    if abs(pct) > CUT_PCT:
        s += ", CUT"
    return s
