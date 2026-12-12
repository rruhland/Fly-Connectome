"""Calibrate an incoming depth bias against two earlier stereo practice paths."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import tt1122_wrist_pilot as P
from .tt4_transfer_trial import _read, _write, _hash

A,R,C,L = P.A,P.R,P.C,P.L
ROOT = Path('artifacts/tt1123_wrist_phase')
PLAN = ROOT/'protocol.json'
STEREO = C.ROOT/'records.json.gz'
FIT = ROOT/'scale.json'
LIVE = ROOT/'live.json.gz'
GRADES = ROOT/'matched.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), P.PLAN, P.ROOT/'summary.json', Path(R.__file__), A.RECORDS,
             STEREO, C.START, C.OPTIC, L.player.DEFAULT]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        calibration=[0,1], method='The TT1121 uncorrected fit was accurate at the bounce but '
        'missed the live pilot. Calibrate its descent range and velocity bias against only '
        'the earlier TT1051 two optical practice paths. Reproduce the TT37 motor input '
        'clock by extrapolating odd ticks from the latest corrected even tick. Same '
        'TT1052 six starts, two paid returns or end, TT937 motor carry. Development '
        'including inspection of both earlier TT1052 and TT1122 results.',
        gate='Require at least nine paid returns, five successful starts and lower live '
        '90p velocity error than stock to consider a TT1054 historical test.'))


def features(x,ray):
    """A fixed pixel error gives a range shift proportional to squared range."""
    offset = x[:3]-ray[4]
    return np.linalg.norm(offset)*offset


def fit():
    assert _read(PLAN)['calibration']==[0,1]
    stereo = _read(STEREO)['results']
    wrist = _read(A.RECORDS)['runs']
    data,labels = [],[]
    for i in _read(PLAN)['calibration']:
        arc = R.Arc()
        for k,packet in enumerate(wrist[i]['packets']):
            t = 2*k
            arc.update(t/60,*A.unpack(packet))
            x = arc.read(t/60,None)
            # TT1051 optical estimates only. Neither the grade label nor
            # the installed camera orientation enters either side of this fit.
            teacher = stereo[i]['trace'][t]['estimates']['online']
            if teacher is None or x is None or x[5]>-.45 or x[2]<.80 or teacher[4]>-1.:
                continue
            data.append(features(x,arc.rays[-1]))
            labels.append(np.subtract(teacher,x).reshape(2,3))
    X = np.array(data)
    coef = np.einsum('ij,ikj->k',X,np.array(labels))/(np.sum(X**2)+1.)
    _write(FIT,dict(protocol=_hash(PLAN),coefficients=coef.tolist(),samples=len(data)))
    print('bias fit',len(data),coef,flush=True)


@lru_cache
def coefficients():
    return np.array(_read(FIT)['coefficients'])


class Readout:
    def __init__(self):
        self.arc = R.Arc()
        self.last = None

    def step(self,t,camera,sight,stock):
        if not t%2:
            self.arc.update(t/60,camera,sight)
            x = self.arc.read(t/60,stock)
            self.last = None
            if x is not None and x is not stock:
                if x[5]<-.45 and t/60<self.arc.crossing[9]:
                    x = x+np.outer(coefficients(),features(x,self.arc.rays[-1])).ravel()
                self.last = x
            return x
        if self.last is not None:
            return R.advance(self.last[:3],self.last[3:],1/60)
        return self.arc.read(t/60,stock)


class WristPhase(R.WristOnly):
    def __init__(self,nominal,memory):
        super().__init__(nominal,memory)
        self.readout = Readout()

    def step(self,tick,image,q):
        stock = super().step(tick,image,q)
        camera,sight = (None,None) if image is None else (self.at(q),R.native_ball_pixels(image))
        return self.readout.step(tick,camera,sight,stock)


def matched():
    rows = []
    for g in _read(A.RECORDS)['runs']:
        if g['index']<2:
            continue
        sensor = Readout()
        for row in g['grade']:
            t,old = row['t'],row['estimates']['wrist']
            sight = (None,None) if t%2 else A.unpack(g['packets'][t//2])
            new = sensor.step(t,*sight,None if old is None else np.array(old))
            rows.append(dict(estimates=dict(wrist=old,phase=None if new is None else new.tolist()),
                             evaluation=row['evaluation']))
        if g['index']==9:
            earlier = C.evaluate(rows)
            rows = []
    _write(GRADES,dict(protocol=_hash(PLAN),audit=earlier,live=C.evaluate(rows)))
    print(_read(GRADES),flush=True)


def checked():
    P.checked()
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def run(core):
    checked()
    fit()
    coefficients.cache_clear()
    matched()
    records = []
    with C.world(core) as env,patch.object(L,'WristOnly',WristPhase):
        agent = L.player.OnlinePlayer()
        memory = C.eye.Registration(_read(C.START))
        for i in _read(L.PLAN)['test']:
            r = L.live(env,'wrist',i,agent,memory)
            print(i,r['score'],r['stats'],flush=True)
            records.append(r)
            _write(LIVE,dict(protocol=_hash(PLAN),records=records,registration=memory.checkpoint()))
    assert memory.checkpoint()==_read(C.START)
    report()


def report():
    checked()
    data = _read(LIVE)
    assert data['protocol']==_hash(PLAN)
    records = data['records']
    assert [r['index'] for r in records]==_read(L.PLAN)['test']
    scores = [r['score'] for r in records]
    stats = C.evaluate([row for r in records for row in r['trace']])['wrist']
    stock = _read(P.ROOT/'summary.json')['results']['stock']
    opening = sum(v>0 for v in scores)
    advance = (sum(scores)>=9 and opening>=5 and
               stats['velocity_mps'][1]<stock['stats']['velocity_mps'][1])
    out = dict(protocol=_hash(PLAN),matched=_hash(GRADES),fit=_hash(FIT),file=_hash(LIVE),
               scores=scores,total=sum(scores),openings=opening,stats=stats,advance=advance)
    print(out,flush=True)
    _write(ROOT/'summary.json',out)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('design','run','report'))
    parser.add_argument('--core',type=int,default=1)
    args=parser.parse_args()
    if args.stage=='run':
        run(args.core)
    else:
        globals()[args.stage]()
