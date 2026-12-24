"""CL894. Learn the joint distribution of results across a session's actions."""
import numpy as np


def fit(sessions, halves=False):
    # Session by shot by action. Legal is nonzero under either score.
    y = np.asarray(sessions, int)
    if y.ndim != 3 or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError('Expected a table of public scores')
    labels = np.where(y < 0, 2, y) if halves else (y != 0).astype(int)
    counts = .5+np.eye(3 if halves else 2)[labels].sum(axis=1)
    return counts/counts.sum(axis=2, keepdims=True)


class Belief:
    def __init__(self, effects, rule='update'):
        self.effects = effects
        self.rule = rule
        self.p = np.full(len(effects), 1./len(effects))
        self.legal = 1.-effects[:, :, 0]

    def after(self, action, label):
        if self.rule == 'frozen':
            return self.p
        index = (0, 2, 1)[action] if self.rule == 'reverse' else action
        weights = self.p*self.effects[:, index, label]
        return .85*weights/weights.sum()+.15/len(weights)

    def choose(self):
        values = self.p@self.legal
        if self.rule != 'greedy':
            for action in range(len(values)):
                for label, prob in enumerate(self.p@self.effects[:, action]):
                    values[action] += prob*np.max(self.after(action, label)@self.legal)
        return int(np.argmax(values))

    def observe(self, action, side):
        label = abs(side) if self.effects.shape[2] == 2 else (2 if side < 0 else side)
        self.p = self.after(action, label)


class Cold:
    def __init__(self):
        self.count = np.ones((3, 2))

    def choose(self):
        n = self.count.sum(1)
        p = self.count[:, 1]/n
        values = p.copy()
        for i in range(len(p)):
            other = np.max(np.delete(p, i))
            for y, w in enumerate((1-p[i], p[i])):
                values[i] += w*max(other, (self.count[i, 1]+y)/(n[i]+1))
        return int(np.argmax(values))

    def observe(self, action, side):
        self.count[action, int(side != 0)] += 1
