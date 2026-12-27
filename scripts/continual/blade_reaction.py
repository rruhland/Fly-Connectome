"""CL1901. Evaluator-only normal impulse of a ball on an elastic paddle."""
from hashlib import sha256
from pathlib import Path
import math

ROOT = Path("artifacts/cl1901_blade_reaction")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "007a3848853641d420f9eb63a83a771587af29fb4bf59290b730fb91a3f53ced"
RATIO = .0027/.100
GROUPS = {"short": (0, 2, 5), "lively": (1, 3, 4)}
ROLES = ("online", "fixed")


def roster():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    for panel, groups in GROUPS.items():
        for g in groups:
            for i in range(4*g, 4*g+4):
                yield panel, i
        yield panel, 24


def react(modes, normal, apparent):
    """Change modal velocities only. Face speed is the gain-weighted sum."""
    gains = [gain for _, gain in modes]
    if (not gains or not all(math.isfinite(g) and g > 0 for g in gains)
            or not 0 < normal < math.inf or not 0 <= apparent < 1
            or apparent + RATIO*(1+apparent) >= 1):
        raise ValueError("Expected a passive collision with positive modal weights")
    kick = -RATIO*normal
    for mode, _ in modes:
        mode.speed += kick/sum(gains)
    return kick
