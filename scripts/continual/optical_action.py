"""CL1497. Choose between practiced joint responses from camera observations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import table_queue as bench, approach_width as wide, impact_recall as sensing
from . import interactive_credit_practice as practice

ROOT = Path('artifacts/cl1497_optical_action')
ROLES = ('carry','original','alternative','reverse')
LEVELS = (25.,)*3+(135.,)*6+(25.,)*3
COEFFICIENTS = (1.89,practice.RATIO)


class Response:
    def __init__(self,role):
        if role not in ROLES:
            raise ValueError('Unknown response comparison')
        self.role = role
        self.p = .1
        self.count = 0

    def observe(self,ratio):
        if ratio is None:
            return
        if not np.isfinite(ratio):
            raise ValueError('Invalid reading')
        p = .15+.7*self.p
        likelihood = np.exp(-.5*((ratio-np.array(COEFFICIENTS))/.11)**2)+.01
        a,b = likelihood*np.array([1.-p,p])
        self.p = float(b/(a+b))
        self.count += 1

    def choose(self):
        if self.role in ('original','alternative'):
            return int(self.role=='alternative')
        return int((self.p>.5) != (self.role=='reverse' and self.count>0))


class Player(bench.prior.Player):
    def __init__(self,role,earlier,bank):
        from scripts.experimental import tt1065_rotary_transfer as body
        super().__init__('carry',earlier,bank)
        with np.load(practice.COORDS) as data:
            self.codes = bank[1],data['coordinates']
        assert self.codes[0].shape==self.codes[1].shape==(2216,11)
        self.response = Response(role)
        self.pose = body.Arm()
        self.shift = sensing.source.engine.load_shift()
        self.recent = []

    def cue(self,h,sign):
        last = sensing.observe(self.pose,self.shift,self.recent) if len(self.recent)>=4 else None
        self.response.observe(None if last is None else last['ratio'])
        self.selected = self.response.choose()
        self.recent.clear()
        super().cue(h,sign)
        self.entry.update(impact=last,probability=self.response.p,lessons=self.response.count,
                          selected=self.selected)

    def direct(self,key):
        idx,w = wide.decoder.address(self.acquired[0],key[:6])
        code = w@self.codes[self.selected][idx]
        return wide.widened(code,key[2]*60.,self.origin,self.bank.limits)[1]


class Rally(bench.Original):
    def __init__(self,role,earlier,bank):
        self.player = Player(role,earlier,bank)
        self.collecting = False

    def point(self):
        self.collecting = False
        super().point()

    def step(self,receipt,x,q,ref):
        n = len(self.requests)
        u = super().step(receipt,x,q,ref)
        if len(self.requests)>n:
            self.collecting = True
        if self.collecting and len(self.player.recent)<60:
            self.player.recent.append((x,q[:5].copy()))
        return u


@contextmanager
def response(arena,damping):
    blade = arena.model.geom('learner_racket')
    saved = float(blade.solref[1])
    assert saved==-25.
    try:
        blade.solref[1] = -damping
        yield
    finally:
        blade.solref[1] = saved


def run(slot):
    from scripts.experimental import tt1188_switch_witness as witness
    sys.setrecursionlimit(6000)
    point,replay = bench.game.game.point,witness.replay

    game = -1
    def condition(arena,fn,index,*args):
        nonlocal game
        if index==0:
            game += 1
        with response(arena,LEVELS[game]):
            return fn(arena,*args)
    def act(arena,*args):
        return condition(arena,point,args[-2],*args)
    def reissue(arena,p,opening):
        return condition(arena,replay,p['point_index'],p,opening)
    files = [Path(__file__),Path(wide.__file__),Path(sensing.__file__),Path(sensing.gain.__file__),
             Path(practice.__file__),practice.LOG,practice.COORDS]
    import json
    assert all(bench.prior.digest(p)==v for p,v in json.loads(practice.LOG.read_text())['pins'].items())
    with (patch.multiple(bench,ROOT=ROOT,N=len(LEVELS),DELAYS=dict.fromkeys(ROLES,(0,0))),
          patch.object(bench.game.game,'point',act),patch.object(witness,'replay',reissue)):
        bench.run(slot,Rally,files)
    assert game==len(LEVELS)-1


if __name__=='__main__':
    run(int(sys.argv[1]))
