"""Seeded hill climbing: only tool observations determine the incumbent."""
from __future__ import annotations

import json
import random

from .environment import Session


def search(session: Session, seed: int) -> str | None:
    rng = random.Random(seed)
    starters = ["close / lag(close, 5) - 1", "close / open - 1",
                "volume / mean(volume, 10) - 1", "close / mean(close, 10) - 1"]
    incumbent = None
    best_id = None
    best = float("-inf")
    tried: set[str] = set()
    first = rng.choice(starters)
    while session.attempts < session.budget:
        if not tried:
            expr = first
        elif incumbent is None:
            expr = rng.choice(sorted(set(starters + [f"-({s})" for s in starters]) - tried))
        else:
            base = f"({incumbent})"
            # All neighbors depend on the best successful feedback so far.
            neighbors = [f"-{base}", *(f"mean({base}, {n})" for n in (2, 3, 5)),
                         *(f"rank({base}) - rank(close / lag(close, {n}))" for n in (1, 3, 5)),
                         f"rank({base}) + rank(amount / mean(amount, 5))"]
            expr = rng.choice(sorted(set(neighbors) - tried))
        tried.add(expr)
        reply = session.step(json.dumps({"action": "evaluate", "expression": expr}))
        value = reply.get("feedback", {}).get("net_active")
        if "id" in reply and value > best:
            incumbent, best, best_id = expr, value, reply["id"]
    if not session.done:
        session.step(json.dumps({"action": "submit", "id": best_id}))
    return incumbent
