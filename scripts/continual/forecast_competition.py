"""CL1744. Learn joint-space forecast uncertainty from later public observations."""
from copy import deepcopy
from pathlib import Path
from types import MethodType

import numpy as np

from . import packet_calibration as cal

ROOT = Path('artifacts/cl1744_forecast_competition')
LOCK = '4f543ef3529892e497c3052cec7c8f1d3464f297bf7b334eedaf0ea9bd80df84'
ROLES = ('carry', 'reset', 'fixed')
CUTOFF = 9.236


class Surprise:
    """Estimate the raw motor residual's second moment about zero."""
    def __init__(self, fixed=False):
        self.fixed = fixed
        self.scatter = 5*.4**2*np.eye(5)
        self.n = 0

    def score(self, difference):
        return float((5+self.n)*difference @ np.linalg.solve(self.scatter, difference))

    def observe(self, error):
        if not self.fixed:
            self.scatter += np.outer(error, error)
            self.n += 1


def travel(commands, initial, limits):
    """Integrate the bounded references including the first four common writes."""
    stride, lo, hi = limits[:, :5]
    current = initial
    for u in commands[:12]:
        current = np.clip(current+stride*u, lo, hi)
    return (current-initial)/stride


def command(self, x, q, ref):
    k = len(self.track)
    if k == cal.K:
        self.onset = self.commands.copy()
    issued = type(self).command(self, x, q, ref)
    if k == cal.K:
        obs = cal.replacement(x)
        self.raw = None
        if obs is not None:
            proposal = cal.reconcile(self.onset, self.direct(obs[0]))
            self.raw = travel(proposal, self.origin, self.bank.limits)
            rolling = travel(self.commands, self.origin, self.bank.limits)
            score = self.surprise.score(rolling-self.raw)
            eligible = self.entry['length'] <= 4
            use = eligible and score > CUTOFF
            self.entry['compare'] = dict(n=self.surprise.n, score=score, use=use,
                                         rolling=rolling.tolist(), raw=self.raw.tolist())
            if use:
                self.commands = proposal
                self.entry['changed'] = not np.array_equal(self.onset, proposal)
                issued = proposal[k]
    if self.entry.get('learned_at') == k and self.raw is not None:
        assert k > cal.K
        later = cal.reconcile(self.onset, self.direct(np.array(self.entry['later'])))
        target = travel(later, self.origin, self.bank.limits)
        self.surprise.observe(self.raw-target)
        self.entry['compare']['target'] = target.tolist()
    return issued


def actor(template, index, prior):
    """Give every start a new ordinary scalar gain and its own uncertainty."""
    bank = template.player.acquired
    agent = deepcopy(template, memo={id(bank):bank})
    p = agent.player
    p.surprise = deepcopy(prior)
    p.command = MethodType(command, p)
    agent.begin((-1, 1)[index % 2])
    return agent


def reissue(agent, game, ready):
    """Read every public observation up to the first different write."""
    stride, lo, hi = agent.player.bank.limits[:, :5]
    count = 0
    assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
    for p in game['points']:
        agent.point()
        ref = np.array(ready[:5])
        paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
        for j,(obs, u) in enumerate(zip(p['obs'], p['actions'], strict=True)):
            receipt,x,q,r = obs
            assert receipt == (j in paid) and r == ref.tolist()
            cmd = agent.step(receipt, x, np.array(q), ref)
            assert np.max(np.abs(cmd)) <= .8
            if cmd.tolist()+[0.] != u:
                return count
            count += 1
            ref = np.clip(ref+stride*cmd, lo, hi)
    return None


def check_prefix(original, candidate, count):
    """At a first differing write the observation must still match."""
    for key, n in [('actions', count), ('obs', count+1)]:
        a,b = [[x for p in game['points'] for x in p[key]] for game in (original,candidate)]
        assert min(len(a),len(b)) >= n and a[:n] == b[:n]
        if key=='actions':
            assert a[n] != b[n]
