"""CL879. Learn how prior observed failures change the prospects of other actions."""
from pathlib import Path

import numpy as np

from .motion_attention import SCALE

ROOT = Path('artifacts/cl879_flight_lessons')
TYPES = ('won', 'unseen', 'short', 'deep', 'unclear')
MODES = ('full', 'binary', 'early', 'reverse', 'frozen', 'original', 'diagnosis')


def classify(won, packets):
    if won:
        return 'won'
    departing = [x for x in packets if x is not None and x[4] > .85]
    if len(departing) < 2:
        return 'unseen'
    depth = max(x[1] for x in departing)
    if depth > 1.37:
        return 'deep'
    if depth <= .10 and min(x[2] for x in departing) <= .90:
        return 'short'
    return 'unclear'


def label(mode, sample):
    kind = sample['early' if mode == 'early' else 'full']
    return 'unseen' if mode == 'binary' and kind != 'won' else kind


def outcomes(mode, practice):
    index = np.array([TYPES.index(label(mode, s)) for s in practice])
    legal = np.array([s['legal'] for s in practice], dtype=float)
    common = legal[index != 0].mean(axis=0)
    rows = [legal[index == 0].mean(axis=0)]
    for j in range(1, len(TYPES)):
        subset = legal[index == j]
        rows.append((common+subset.sum(axis=0))/(1+len(subset)))
    p = np.stack(rows)
    if mode == 'reverse':
        p[[1, 2]] = p[[2, 1]]
    return p


class Memory:
    def __init__(self, mode, practice):
        self.mode = mode
        self.rates = outcomes(mode, practice)
        self.keys, self.labels = [], []
        for row in practice:
            self.add(row)
        self.base = np.mean(self.labels, axis=0)

    def add(self, row):
        self.keys.append(row['key'])
        self.labels.append(np.eye(len(TYPES))[TYPES.index(label(self.mode, row))])

    def forecast(self, key):
        dx = (np.asarray(self.keys)-key)/SCALE
        w = np.exp(-.5*np.sum(dx*dx, axis=1))
        return (self.base+w@np.asarray(self.labels))/(1+w.sum())

    def choose(self, probabilities):
        return int(np.argmax(probabilities@self.rates))


def stream(mode, practice, panel):
    memory = Memory(mode, practice)
    records = []
    for row in panel:
        p = memory.forecast(np.array(row['key']))
        if mode == 'diagnosis':
            p = np.eye(len(TYPES))[TYPES.index(row['full'])]
        choice = 0 if mode == 'original' else memory.choose(p)
        records.append(dict(n=len(memory.keys), p=p.tolist(), choice=choice))
        if mode != 'frozen':
            memory.add(row)
    return records
