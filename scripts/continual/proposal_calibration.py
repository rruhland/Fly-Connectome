"""CL1763. Protect shared calibration after a public change request."""
from copy import deepcopy
from pathlib import Path
from types import MethodType

import numpy as np

from . import prefix_calibration as scalar, track_age_native as prior
from .track_age_native import learner as age

ROOT = Path('artifacts/cl1763_proposal_calibration')
LOCK = '358b0936d0275236c829400d791ad359ec063db30404f0cf00e6428ba64fe0fa'
ROLES = ('proposal','monitor','divergence')


def command(self,x,q,ref):
    k = len(self.track)
    if k==0:
        self.ordinary = None
    if k==age.K:
        initial = self.commands.copy()
    issued = prior.command(self,x,q,ref)
    if k==age.K and self.entry.get('decision',{}).get('use',False):
        delta = self.entry['gain']*self.evidence
        if np.any(delta) and self.f[2]+delta[2]>0:
            self.ordinary = age.cal.reconcile(initial,self.direct(self.f+delta))
        else:
            self.ordinary = initial
        if self.transfer_role=='monitor':
            self.commands = self.ordinary
            self.entry['changed'] = not np.array_equal(self.commands,initial)
            issued = self.commands[k]
    if self.ordinary is not None and k<len(self.ordinary) and not np.array_equal(issued,self.ordinary[k]):
        self.entry.setdefault('different_at',k)
    return issued


def make(template,index,history,role):
    if role not in (*ROLES,'unit','ordinary'):
        raise ValueError(role)
    agent = prior.make(template,index,history,'early' if role in ROLES else 'ordinary')
    if role=='unit':
        agent.player.mode = 'unit'
    if role in ROLES:
        agent.player.transfer_role = role
        agent.player.command = MethodType(command,agent.player)
    return agent


def through(model,count):
    if count==len(model.samples):
        return model
    assert 0<=count<len(model.samples)
    copy = age.Competition()
    for x,y in model.samples[:count]:
        copy.gram += np.outer(x,x)
        copy.cross += x*y
        copy.samples.append((x,y))
    return copy


def retain(history,agent,role):
    """Only public receipts and the active player's own learning history."""
    if role not in ROLES:
        return prior.retain(history,agent)
    count = len(history.model.samples)
    for r in agent.requests:
        history.n += scalar.learn(history.gain,r)
        v = r['revision']
        count += int('teaching' in v)
        if ('different_at' in v if role=='divergence' else v.get('decision',{}).get('use',False)):
            break
    model = agent.player.competition
    history.model = model if role=='divergence' else through(model,count)


def screen(games):
    """The monitor reads all packets from each fixed trajectory in order."""
    history = prior.History()
    rows = []
    for i,g in enumerate(games):
        live = deepcopy(history)
        boundary = None
        cursor = 0
        requests = iter(g['requests'])
        switches = []
        for point in g['points']:
            camera = [o[1] for o in point['obs']]
            for j in range(point['offers']):
                r = next(requests)
                t = r['tick']-cursor
                v = r['revision']
                use = False
                if j:
                    pair,shift = age.window(camera[:t+5],v['length'],np.asarray(r['choice']['f']),live.gain.read())
                    if pair is not None:
                        if not shift:
                            use = live.model.predict(pair)['use']
                            if use:
                                switches.append(r['tick']+4)
                        if 'later' in v:
                            assert v['learned_at']>4
                            live.model.add(pair,age.shifted(v['later'],shift))
                live.n += scalar.learn(live.gain,r)
                if use and boundary is None:
                    boundary = deepcopy(live)
            cursor += len(camera)
        assert next(requests,None) is None
        history = live if boundary is None else boundary
        rows.append(dict(i=i,switches=switches,kept=scalar.describe(history.gain,history.n),
                         accepted=len(history.model.samples)))
    return rows
