"""CL226. Remove chosen subsets of the actual player's previous camera measurements."""
from copy import deepcopy
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import arrival_games as run,position_trials as trial
from .arrival_games import motor,digest,_read,_write
from .arrival_motor import cam

ROOT = Path('artifacts/cl226_arrival_writes')
ROLES = ('stock','frozen','online','cold','wins','faults','mirror','mean')


class Histories:
    def __init__(self):
        self.model = motor.Motor()
        self.frozen = self.model.observer
        self.lanes = {k:deepcopy(self.frozen) for k in ('online','wins','faults')}
        self.lanes['cold'] = cam.Memory()
        self.bias = np.zeros(6)

    def choose(self,h):
        all_writes = self.lanes['online']
        reverse,mean = deepcopy(all_writes),deepcopy(self.frozen)
        reverse.coef = 2*self.frozen.coef-all_writes.coef
        mean.coef[0] += self.bias/max(1,self.lanes['cold'].n)
        observers = dict(frozen=self.frozen,**self.lanes,mirror=reverse,mean=mean)
        decisions = {}
        for k in ROLES[1:]:
            self.model.observer = observers[k]
            decisions[k] = self.model.choose(h['x'],h['q'],h['ref'])
        return decisions

    def add(self,x,target,won):
        f,key = cam.features(x)
        self.bias += target-self.frozen.predict(f,key)
        for k in ('online','cold','wins' if won else 'faults'):
            self.lanes[k].observe(f,key,target)

    def counts(self):
        return [self.lanes[k].n-self.frozen.n for k in ('wins','faults')]


def game(panel,role,index,pins,files):
    f = run.folder(panel,index//4,role)/f'fixed-{index%4:02}.json.gz'
    files.add(f)
    assert pins[str(f)]==digest(f)
    return _read(f)


def shots(g):
    for j,p in enumerate(g['points']):
        for k,w in enumerate(p['windows'][1:],1):
            t,h = trial.native.capture.index(p,k)
            lead = w['t']-t
            track = [v['x'] for v in w['pre'][-lead:]+w['ticks']]
            label = cam.measurement(track)
            yield (j,k),p,t,h,lead,label


def tapes(item,source,ref,cases,idx,history):
    (j,k),p,t,h,lead,label = item
    s = cases[idx,j,k]
    assert k==1 and label is not None
    assert p['card']==source['card']==ref['card']
    assert source['actions'][:t]==ref['actions'][:t]==p['actions'][:t]
    for point in (source,ref):
        tick,q = trial.native.capture.index(point,k)
        assert tick==t and q==h
    np.testing.assert_allclose(np.r_[h['q'],h['ref']],np.r_[s['q'],s['ref']],atol=1.e-10,rtol=0.)
    n = lead+32
    original = np.array(source['actions'][t:t+n])[:,:5]
    choices = history.choose(h)
    commands = [np.pad(original,((0,n-len(original)),(0,0)))]+[d[0][:n] for d in choices.values()]
    for command,point in zip(commands[1:3],(ref,p)):
        steps = min(n,lead+len(point['windows'][k]['ticks']))
        np.testing.assert_array_equal(command[:steps],np.asarray(point['actions'][t:t+steps])[:,:5])
    return s,np.stack(commands),choices


def run_panel(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    meta = run.ROOT/f'panel-{panel}/results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',meta,motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(x.__file__) for x in (motor,cam,motor.path,trial,run,trial.native,trial.native.capture,
                                           t,t.A,long,trial.advance,trial.advance.a,trial.stand))
    evidence = _read(meta)
    assert all(digest(k)==v for k,v in evidence['pins'].items())
    cases,_ = trial.native.cuts(files)
    setup = t.L.setup
    core = sorted(os.sched_getaffinity(0))[panel]
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,body,sim,stock = trial.stand.setup(t)
    history = Histories()
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
        for idx,(group,path,g) in enumerate(trial.native.capture.games(files)):
            if group!=panel:
                continue
            i = idx%16
            online,frozen = [game(panel,r,i,evidence['pins'],files) for r in ('online','frozen')]
            first = True
            for item in shots(online):
                (j,k),p,tick,h,lead,label = item
                if first:
                    s,u,choices = tapes(item,g['points'][j],frozen['points'][j],cases,idx,history)
                    y,approach,_ = trial.grade(t,long,arena,sim,body,s,lead,u)
                    expected = [r['points'][j]['credit'][k]['legal'] for r in (g,frozen,online)]
                    np.testing.assert_array_equal(y[:3,0],expected)
                    assert not approach[2,18] or label[0]<=60*approach[2,0]-.125+1.e-8
                    prior = history.counts()
                    rec = next(r for r in evidence['checks']['online']['records'] if r['game']==i)
                    assert rec['prior']==103+sum(prior)
                    assert choices['online'][1]==rec['source']
                    np.testing.assert_array_equal(choices['online'][2],rec['forecast'])
                    rows.append(dict(game=i,launch=p['card']['id'],prior=prior,
                        award=y.tolist(),hit=(approach[:,18]==1).tolist(),target=label[1].tolist(),
                        ids=[d[1] for d in choices.values()],predictions=[d[2].tolist() for d in choices.values()]))
                    first = False
                if label is not None:
                    history.add(h['x'],label[1],p['credit'][k]['legal'])
            if first:
                assert not any(True for _ in shots(g))
        assert len(rows)==16-evidence['players']['online']['zeros']
        assert sum(history.counts())==evidence['checks']['online']['labels']
    arena.close()
    stock.close()
    _write(ROOT/f'panel-{panel}.json',dict(roles=ROLES,rows=rows,counts=history.counts(),
        branches=sum(len(ROLES)+2+2*sum(v[0] for v in row['award'][1:]) for row in rows),
        cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run_panel(int(sys.argv[1]))
