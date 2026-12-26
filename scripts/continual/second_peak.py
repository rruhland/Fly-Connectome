"""CL1436. Retrospective analysis of two passive hops, no control path."""
from itertools import product
from math import sqrt
from statistics import mean

import numpy as np
from . import passive_view


def sensitivity(drop, first, second, period):
    """Vary a shared plane offset and independent unsampled apex corrections."""
    step = 9.81 * period**2 / (8 * .020)
    changes = []
    for offset, a, b in product((-.4, .4), (0., step), (0., step)):
        release, high, low = drop + offset, first + offset + a, second + offset + b
        if min(release, high, low) <= 0:
            return None
        changes.append(sqrt(low / high) - sqrt(high / release))
    # The sign depends on low*release - high², affine in the common offset.
    return min(changes), max(changes)


def observe(marks, period):
    """First CL1225 peak and subsequent visible peak from one saved stationary drop."""
    first = passive_view.History().observe(marks)
    if 'issue' in first:
        return dict(issue=first['issue'])
    held = first['held_frame']
    ref = [(*ball, *face) for ball, face in marks[held-4:held+1]]
    _, _, r, u, v, blade = np.median(ref, axis=0)
    result = dict(first=first['ratio'], high=first['observed'], drop=first['drop'],
                  peak1=first['peak_frame'])
    trough, crest, missing = first['observed'], None, 0
    for i in range(first['peak_frame'] + 1, len(marks)):
        ball, face = marks[i]
        if face is not None and np.hypot(face[0]-u, face[1]-v) > .4*r:
            return dict(result, issue='Face shifted')
        if ball is None:
            missing += 1
            if missing > 1:
                return dict(result, issue='Lost track')
            continue
        missing = 0
        if abs(ball[0]-u) > blade or not .55*r < ball[2] < 2*r:
            return dict(result, issue='Outside view')
        h = float((v-ball[1])/r - 1.3)
        if crest is not None and h <= crest - .15:
            if not 0 < crest < first['observed']:
                return dict(result, issue='Invalid second height')
            limits = sensitivity(first['drop'], first['observed'], crest, period)
            return dict(result, low=crest, peak2=peak, confirmed=i, limits=limits,
                        second=sqrt(crest / first['observed']))
        if h < trough:
            trough = h
        elif trough <= 2.3 and h >= trough + .25 and (crest is None or h > crest):
            crest, peak = h, i
    return dict(result, issue='No distinct second peak')


def forecast(observations):
    """The current second peak is unavailable until after issuing this prediction."""
    past = []
    for row in observations:
        opening = row.get('first', passive_view.PRIOR)
        yield dict(current=opening, latest=past[-1] if past else opening,
                   pooled=mean(past) if past else opening, prior=len(past))
        if 'second' in row:
            past.append(row['second'])
