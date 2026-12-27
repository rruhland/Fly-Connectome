"""CL1930. Match a short public movement and let the ordinary agent resume."""
from collections import deque

import numpy as np

from .forked_intercept_memory import key

WINDOW = 12
FLIGHT = np.array([.035, .050, .035, .20, .35, .24])


def signature(history):
    if len(history) != WINDOW or history[-1][1] is None:
        return None
    x, ref = history[-1][1], history[-1][3]
    motion = np.array([np.r_[np.asarray(o[2])[:5], np.asarray(o[3])[:5]] for o in history])
    return key(ref, x), motion, np.array(x)/FLIGHT


def compare(current, lessons):
    if current is None:
        return []
    old, movement, ball = current
    def rms(x):
        return float(np.sqrt(np.mean(x*x)))
    out = []
    for i, (k, m, x) in enumerate(lessons):
        delta = movement-m
        out.append(dict(ix=i, old=float(np.linalg.norm(old-k)), position=rms(delta)/.05,
                        increments=rms(np.diff(delta, axis=0))/.012, flight=rms(ball-x)))
    return out


def select(scores, role='all', radius=1., omit=None):
    seq = [s for s in scores if s['ix'] != omit]
    if not seq:
        return None
    def distance(s):
        terms = [0.]
        if role in ('all', 'movement'):
            terms.extend([s['position'], s['increments']])
        if role in ('all', 'flight'):
            terms.append(s['flight'])
        return max(terms)
    i = min(seq, key=lambda s: s['old'])
    if role == 'broad':
        return i['ix'] if i['old'] <= 1.5 else None
    best = min(seq, key=distance)
    if distance(best) > radius:
        return None
    if role == 'all' and (best != i or i['old'] > 1.5):
        return None
    return best['ix']


class Match:
    def __init__(self, ordinary, lessons, build):
        self.base = ordinary
        self.lessons = lessons
        self.build = build

    @property
    def player(self):
        return self.base.player

    @property
    def requests(self):
        return self.base.requests

    def begin(self, sign):
        self.base.begin(sign)
        self.trials = []

    def point(self):
        self.base.point()
        self.history = deque(maxlen=WINDOW)
        self.override = None
        self.record = None

    def step(self, receipt, x, q, ref):
        phase = self.base.phase
        self.history.append((receipt, x, q[:5].copy(), ref[:5].copy()))
        ordinary = self.base.step(receipt, x, q, ref)
        if not self.requests:
            return ordinary
        recovery = self.requests[-1].get('recovery')
        if self.override is not None and recovery == phase:
            self.record.update(handoff=phase, next_request=len(self.requests))
            self.override = self.record = None
        if recovery == phase-4 and self.override is None:
            scores = compare(signature(self.history), self.lessons)
            accepted = select(scores)
            self.trials.append(dict(tick=phase, request=len(self.requests),
                                    accept=accepted, scores=scores))
            if accepted is not None:
                self.record = self.trials[-1]
                self.override = self.build(ref, x, 'adaptive')
        if self.override is None:
            return ordinary
        a = self.override
        cmd = a.command(x, q[:5], ref[:5])
        if a.choice.read is not None and 'read' not in self.record:
            self.record.update(read=phase, branch=a.choice.branch)
        if a.first is not None and 'dx' not in self.record:
            self.record.update(first=phase, dx=a.dx, mode=a.servo.mode)
        return cmd
