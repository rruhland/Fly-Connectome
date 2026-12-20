"""CL686. Match phase of evidence between stored examples and live movement."""
from pathlib import Path
from unittest.mock import patch
from copy import copy
import sys
import numpy as np
from . import expanded_games as older,spatial_feedback as optical
from .expanded_games import library,live,PRACTICE

ROOT = Path('artifacts/cl686_evidence_games')
ROLES = ('paired','hold','query','rotate')
Learned = live.approach.Learned


def change(rise,x,key,j):
    if rise.observe(x) and j<round(60*key[2]):
        return optical.optics.cam.flight(x,True)[0][:2]-key[:2]
    return None


def record(p,t,key):
    rise = optical.Rise()
    for j,(_,x,*_) in enumerate(p['obs'][t:t+round(60*key[2])]):
        delta = change(rise,x,key,j)
        if delta is not None:
            first = next((e['step'] for e in p['events'] if e['kind']=='contact' and
                        e['side']==1 and e['step']>=t),None)
            assert first is None or t+j<first
            return delta
    return np.zeros(2)


def samples(files,limits):
    panel = library.pool.panel
    expose = panel.cases
    series = []
    def capture(slot,files):
        for case in expose(slot,files):
            _,p,t,_,r,_ = case
            series.append(record(p,t,np.array(r['choice']['f'])))
            yield case
    with patch.object(panel,'cases',capture):
        rows = list(library.examples(files,limits))
    assert len(rows)==len(series)==188
    return rows,series


class Bank(Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update(Path(m.__file__) for m in (older,library,live,optical,optical.optics,optical.optics.cam,optical.short))
        files.update((Path(__file__),ROOT/'PROTOCOL.md',library.ROOT/'results.json'))
        (a,x),(b,y) = PRACTICE
        with patch.object(a,'ROOT',x),patch.object(b,'ROOT',y):
            rows,series = samples(files,limits)
        deck = library.job.worker._read(live.panel.ALLOCATION)['deck']
        train = {r[0] for r in rows}|{r['id'] for r in library.bridge.load(files)}
        assert train.isdisjoint(map(int,deck['fingerprints']))
        self.keys,self.effects,adjust = map(np.stack,zip(*[(r[1],r[4],v) for r,v in zip(rows,series,strict=True)
                                                    if r[4] is not None]))
        assert len(self.keys)==140
        self.durations = np.rint(self.keys[:,2]*60).astype(int)
        self.covered = int(np.any(adjust,axis=1).sum())
        self.views = {}
        for name,value in [('paired',adjust),('rotate',np.roll(adjust,len(adjust)//2,axis=0))]:
            model = copy(self)
            model.keys = self.keys.copy()
            model.keys[:,:2] += value
            self.views[name] = model


class Player(live.Player):
    def __init__(self,role,train,files):
        with patch.object(live.approach,'Learned',Bank):
            super().__init__('frozen',train,files)
        self.mode = role

    def cue(self,h,sign):
        super().cue(h,sign)
        self.rise = optical.Rise()
        self.entry = dict(covered=self.model.covered)

    def command(self,x,q,ref):
        j = len(self.track)
        delta = change(self.rise,x,self.key,j)
        if delta is not None:
            k = self.key.copy()
            k[:2] += delta
            self.entry.update(at=j,key=k.tolist())
            if self.mode!='hold':
                model = self.model.views.get(self.mode,self.model)
                optical.short.redirect(self.actor,model.actors(k)[1],j)
        return super().command(x,q,ref)


class Rally(live.Rally):
    def step(self,receipt,x,q,ref):
        n = len(self.requests)
        u = super().step(receipt,x,q,ref)
        if len(self.requests)>n:
            self.requests[-1]['view'] = self.player.entry
        return u


def run(slot):
    with patch.multiple(live,ROOT=ROOT,ROLES=ROLES,Player=Player,Rally=Rally),live.context():
        (live.game.run if slot<4 else live.replay.run)(slot%4)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
