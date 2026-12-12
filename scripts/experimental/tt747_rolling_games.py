"""Collect actual on-policy native games of the unmodified causal TT742 readout."""
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt731_opening_course as C, tt742_refresh_code as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

M,T = C.M,C.T
ROOT = Path('artifacts/tt747_rolling_games')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    B.check()
    deck = _read(C.PLAN)['deck']
    prior = _read(C.ROOT/'summary.json')['results']['drive']
    sources = [C.ROOT/f'drive-{i:02}.json.gz' for i in range(24)]
    assert [_hash(v) for v in sources]==prior['files']
    assert prior['median']==8 and prior['total']==221
    files = [Path(__file__),Path(T.__file__),Path(T.game.__file__),Path(M.__file__),Path(B.__file__),
             B.PLAN,B.BANK,M.F.MODEL,C.PLAN,C.ROOT/'summary.json',*sources]
    _write(PLAN,dict(deck=deck,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='On-policy data collection on the historical TT595 closing roster. 24 complete '
        'native TT478 games by the unweighted TT742 readout. No learned edits. Compare TT731 '
        'ordinary drive and TT553. Begin at standard camera cue, recompute at each incoming '
        'reading through +10, keep latest forecast if unavailable, hold after 20 controls, '
        'release on visible departure or award. Record preceding 14 public packets, all issued '
        'feedback inputs and commands. Recompute all actions in the window, check outcomes, '
        'replay and check clearance of the longest. No qualification or claim of online gain.',
        gate='Require median >8, total >221 and fewer than four zeros before adopting this '
        'movement as a stronger fixed comparator. Preserve data regardless for calibration.'))


class Memory:
    def __init__(self,role):
        self.role = role

    def state(self):
        return {}

    def update(self,e,legal):
        pass


class Player(M.Player):
    def __init__(self,model,memory):
        super().__init__(model,memory)
        self.history = deque(maxlen=14)

    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        packet = dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
        if self.active is None and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            self.active = dict(start=self.tick,expired=False,choice=dict(action=1))
            self.windows.append(dict(t=self.tick,memory=digest_json(self.memory.state()),
                                     pre=list(self.history),ticks=[]))
        a,v = self.active,u
        if a is not None:
            j = self.tick-a['start']
            if x is not None and x[4]>.85:
                a['expired'] = True
            if not a['expired']:
                if j<=10 and x is not None and x[4]<-.85:
                    a['drive'] = self.model.read(j,x)[0]
                if j<20:
                    s = M.F.B.body(q,self.past,ref)
                    v = np.r_[np.clip(a['drive'][j]-self.model.gain@s,-.8,.8),0.]
                else:
                    v = np.zeros(6)
                self.windows[-1]['ticks'].append(packet)
        self.history.append(packet)
        self.changed += int(max(abs(v-u))>=.025)
        self.past = q.copy()
        self.tick += 1
        self.extra_cpu += process_time()-start
        return v


def model():
    p = B.Policy()
    with np.load(M.F.MODEL) as bank:
        p.gain = bank['gain']
    return p


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Player=Player,Memory=Memory)


def run(part):
    p = T.check()
    M.A.S.C.worker([part])
    policy = model()
    for i in range(part,24,4):
        dest = T.path('rolling',i)
        if dest.exists():
            z = _read(dest)
            assert z['protocol']==_hash(PLAN) and z['complete']
            continue
        start = process_time()
        mem = Memory('rolling')
        z = dict(protocol=_hash(PLAN),role=mem.role,index=i,points=[],returns=0,
                 complete=False,start=mem.state())
        while not z['complete']:
            j = len(z['points'])
            card,shot = M.A.S.match.serve(p['deck'],i,j)
            pt = T.point(card,shot,j,z['returns'],policy,mem)
            assert pt['reason']!='timeout'
            z['points'].append(pt)
            z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'],end=mem.state())
            M.A.S.match.verify_stream(z,p['deck'],i)
        z['cpu'] = process_time()-start
        _write(dest,z)
        print(i,z['returns'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with M.context(),C.context(),context():
            run(int(sys.argv[1]))
