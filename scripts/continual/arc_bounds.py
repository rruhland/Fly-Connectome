"""CL1865. Separate observed score differences from uncertain endings."""
from .arc_choice import MOTORS


def interval(lesson):
    return lesson.powers, 5 if lesson.reason in ("missing", "censored") else lesson.powers


def target(pair):
    (a,b),(c,d) = (interval(pair[name]) for name in MOTORS)
    if b<c:
        return c-b
    if d<a:
        return d-a
    if a==b==c==d:
        return 0
    return None
