"""CL1819. Learn the residual of a camera revision when it first arrives."""
from pathlib import Path
from types import MethodType

import numpy as np

from . import packet_calibration as camera

ROOT = Path('artifacts/cl1819_rally_advance')
ROLES = ('carry', 'frozen', 'raw')
CENTER = np.array([0., 1., .4, 0., -3.5, 0.])
SPREAD = np.array([.25, .15, .10, .8, .8, 1.])
THRESHOLD = .25


def event(track):
    """Use a prefix only. Reject missing or nonincoming adjacent estimates."""
    k = len(track)-1
    if not 1 <= k <= camera.K:
        return None
    a, b = track[-2:]
    if a is None or b is None or a[4] >= -.85 or b[4] >= -.85:
        return None
    expected = a[4]*(1.-.13*np.linalg.norm(a[3:])/60.)
    change = expected-b[4]
    if change <= THRESHOLD:
        return None
    sample = camera.replacement(b)
    if sample is None:
        return None
    raw = sample[0]
    raw[2] += (k-camera.K)/60.
    key = np.r_[1., (raw-CENTER)/SPREAD, (change-.5)/.5, (k-2.)/2.]
    return raw, np.clip(key, -3., 3.)


class ErrorMemory:
    """One unit of influence per arrival, divided between all revisions."""
    def __init__(self):
        self.gram = np.eye(9)*4.
        self.cross = np.zeros((9, 6))
        self.n = 0

    def read(self, sample):
        raw, key = sample
        correction = key@np.linalg.solve(self.gram, self.cross)
        return raw+camera.SCALE*np.clip(correction, -2., 2.)

    def write(self, samples, label):
        if not samples or label is None:
            return
        for raw, key in samples:
            self.gram += np.outer(key, key)/len(samples)
            error = np.clip((label-raw)/camera.SCALE, -4., 4.)
            self.cross += np.outer(key, error)/len(samples)
        self.n += 1


def practice(games):
    """Use only the first five public packets and later measurement on each follow-up."""
    model = ErrorMemory()
    for g in games:
        point, = g['points']
        obs = point['obs']
        for r in g['requests'][1:]:
            j = r['tick']
            track = [row[1] for row in obs[j:j+camera.K+1]]
            samples = [v for k in range(1, len(track)) if (v := event(track[:k+1])) is not None]
            model.write(samples, r['revision'].get('later'))
    return model


def resume(old, replacement, k):
    """Retain all issued writes and spread the change in prefix travel across four writes."""
    assert 1 <= k <= camera.K
    tape = replacement.copy()
    tape[k:k+camera.K] += (replacement[:k]-old[:k]).sum(axis=0)/camera.K
    tape[:k] = old[:k]
    return np.clip(tape, -.8, .8)


def point(self):
    self.player.leg = 0
    type(self).point(self)


def command(self, x, q, ref):
    k = len(self.track)
    if k == 0:
        self.leg += 1
        self.samples_seen = []
    prior = self.commands
    issued = type(self).command(self, x, q, ref)
    if self.leg == 1:
        return issued
    if k == camera.K and self.samples_seen:
        # The ordinary revision must still collect optical labels and update
        # its gain, but cannot displace our already selected movement.
        self.commands = prior
        issued = prior[k]
    sample = event(self.track)
    if sample is not None:
        self.samples_seen.append(sample)
        raw, key = sample
        f = raw if self.role == 'raw' else self.optical.read(sample)
        self.commands = resume(prior, self.direct(f), k)
        self.entry.setdefault('advance', []).append(
            dict(k=k, n=self.optical.n, raw=raw.tolist(), key=key.tolist(), forecast=f.tolist()))
        issued = self.commands[k]
    if self.entry.get('learned_at') == k and self.samples_seen and self.role == 'carry':
        assert k > camera.K
        self.optical.write(self.samples_seen, self.entry['later'])
    return issued


def attach(agent, model, role):
    if role not in ROLES:
        raise ValueError(role)
    agent.point = MethodType(point, agent)
    p = agent.player
    p.role = role
    p.optical = model
    p.command = MethodType(command, p)
    return agent
