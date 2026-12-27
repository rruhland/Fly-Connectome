"""CL1751. Add the track-age learner without resetting any optical gain."""
from copy import deepcopy
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import json
import os
import sys

import numpy as np

from . import track_age_screen as screen
from .track_age_screen import ROOT, learner, pace_games_deck
from .forecast_competition_native import cpu, write, read
from .forecast_competition import reissue, check_prefix

PATH = ROOT/'games.json.gz'
ROLES = ('early','omit')


class History:
    def __init__(self):
        self.gain = learner.revise.Gain()
        self.n = 0
        self.model = learner.Competition()


def point(self):
    type(self).point(self)
    self.player.camera = []
    self.player.leg = 0


def step(self, receipt, x, q, ref):
    self.player.camera.append(x)
    return type(self).step(self,receipt,x,q,ref)


def command(self,x,q,ref):
    k = len(self.track)
    if k==0:
        self.leg += 1
        self.pair = None
    if k==learner.K:
        initial = self.commands.copy()
    issued = type(self).command(self,x,q,ref)
    if self.leg==1:
        return issued
    if k==learner.K:
        length = self.entry['length']
        pair, shift = learner.window(self.camera,length,self.f,self.entry['gain'])
        self.shift = shift
        if pair is not None and (not shift or self.extra):
            self.pair = pair
            if not shift:
                prediction = self.competition.predict(pair)
                self.entry['decision'] = prediction
                if prediction['use']:
                    self.commands = learner.cal.reconcile(initial,self.direct(pair[1]))
                    self.entry['changed'] = not np.array_equal(initial,self.commands)
                    issued = self.commands[k]
    if self.entry.get('learned_at')==k and self.pair is not None:
        assert k>learner.K
        label = learner.shifted(self.entry['later'],self.shift)
        self.competition.add(self.pair,label)
        self.entry['teaching'] = dict(earlier=self.shift,credit=learner.credit(self.pair,label))
    return issued


def make(template, index, history, role):
    bank = template.player.acquired
    agent = deepcopy(template,memo={id(bank):bank})
    p = agent.player
    p.gain = deepcopy(history.gain)
    p.memory.n = history.n
    p.competition = deepcopy(history.model)
    p.extra = role=='early'
    if role in ROLES:
        agent.point = MethodType(point,agent)
        agent.step = MethodType(step,agent)
        p.command = MethodType(command,p)
    agent.begin((-1,1)[index%2])
    return agent


def retain(history,agent):
    p = agent.player
    history.gain,history.n,history.model = p.gain,p.memory.n,p.competition


def main():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study
    from . import forecast_competition, forecast_competition_native

    assert not PATH.exists()
    check = ROOT/'screen.json'
    screen_data = json.loads(check.read_text())
    assert screen_data['advance']
    assert all(screen.digest(p)==h for p,h in screen_data['pins'].items())
    plan = env.S.C.NEAR.source.PLAN
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    files = {Path(__file__),check,screen.SOURCE,plan,Path(roi.ROI.__file__).with_name('tt546_roi_pixels.cpp')}
    files.update(Path(m.__file__) for m in (study,study.game,study.game.game,study.motor,study.revise,
        study.train,study.live,w,w.W,w.N,far,env,env.S.C,stand,stock,roi,roi.ROI,feed,
        forecast_competition,forecast_competition_native,pace_games_deck))
    ready = _read(plan)['ready']
    deck = study.train.load(pace_games_deck.DECK,files)['deck']
    files.update(study.train.ROOT/f'train-{j}.npz' for j in range(4))
    roster = screen.games()
    assert [g['points'][0]['card'] for g in roster]==deck['assessment']
    pins = {str(p.resolve().relative_to(Path.cwd())):screen.digest(p) for p in sorted(files)}
    branches,rows = {},[]
    memories = {role:History() for role in ROLES}

    def save(blocked=None):
        write(PATH,dict(ready=ready,pins=pins,rows=rows,branches=branches,blocked=blocked))

    def play(agent,i):
        fn = agent.step
        def bounded(*args):
            if cpu()>250:
                raise TimeoutError
            return fn(*args)
        agent.step = bounded
        points,count = [],0
        while True:
            card,shot = feed.serve(deck,i,len(points))
            p = study.game.game.point(arena,res,env,roi,agent,shot,card,ready,count,len(points),w.W)
            p.pop('times')
            points.append(p)
            count = p['closing_count']
            if p['reason']=='arm_fault':
                return dict(points=points,requests=agent.requests,returns=count,complete=True)

    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    with study.context(),stand.arena_context():
        env.S.C.worker([core])
        arena,res = env.S.M.WORLD[0]
        stock.geometry(arena.model,'stock')
        arena.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(arena),env.S.C.NEAR.local.partner.enabled([]):
            template = study.game.player(None,'carry')
            for i,base in enumerate(roster):
                available = {'ordinary':base}
                for role in ROLES:
                    prior = memories[role]
                    first = None
                    for key,g in available.items():
                        agent = make(template,i,prior,role)
                        mismatch = reissue(agent,g,ready)
                        if key=='ordinary':
                            first = mismatch
                        if mismatch is None:
                            break
                    else:
                        if cpu()>215:
                            return save([i,role,'launch'])
                        key = f'{i}-{role}'
                        agent = make(template,i,prior,role)
                        print('begin',key,first,round(cpu(),2),flush=True)
                        try:
                            g = play(agent,i)
                        except TimeoutError:
                            return save([i,role,'unfinished'])
                        for a,b in zip(base['points'],g['points']):
                            assert a['card']==b['card'] and a['shot']==b['shot']
                        available[key] = branches[key] = g
                    if first is not None:
                        check_prefix(base,g,first)
                    retain(prior,agent)
                    rows.append(dict(i=i,role=role,source=key,first=first))
                    print(i,role,key,g['returns'],base['returns'],round(cpu(),2),flush=True)
                if len(available)>1:
                    save()
            save()


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
    print(cpu())
