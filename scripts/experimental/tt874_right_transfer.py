"""Can an acquired left stroke and its success history transfer to the right?"""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys
import numpy as np
from . import tt864_transfer_course as T, tt846_wing_symmetry as V
from .tt4_transfer_trial import _read,_write,_hash

M,A,W = T.M,T.A,T.W
ROOT = Path('artifacts/tt874_right_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ('trio','carry','cold','imitate')
FLIP = np.array([1,-1,1,-1,1,1])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    old = Path('artifacts/tt775_online_clock/protocol.json')
    deck = _read(old)['deck']
    p = _read(T.PLAN)
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][:12]]
    files = [Path(__file__),old,T.PLAN,Path(T.__file__),Path(V.__file__),V.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(cases=cases,roles=ROLES,lessons=[[(FLIP*k).tolist(),i,y] for k,i,y in p['lessons']],
        design='12 historical TT775 launches. TT817 right requests every earned reply, '
        'normal fallback. Single native points. All retain TT861 clock and TT848. '
        'Right specialist only at projected x>30 cm on first sight. Transfer TT820 '
        'left examples with TT846 optical calibration. Carry transfers left outcomes '
        'via reflected context and updates on right. Cold learns from right only. '
        'Imitate always selects specialist, trio never. No right coaching.',
        gate='Pursue a transferred policy only with >=5 extra total vs trio, '
        'positive after removing best pair, more paid right cues, zero opening '
        'losses and >=98% replies. For routing transfer also beat cold on first '
        'six and overall and beat imitation overall. No tuning.')
    _write(PLAN,p)


class Mirror(W.Wing):
    def __init__(self,m):
        super().__init__(m)
        self.views *= FLIP
        self.drives.fill(0)
        shift = np.array(_read(V.ROOT/'summary.json')['shift'])
        n = 0
        for i in range(len(_read(W.C.PLAN)['cases'])):
            r = _read(W.C.path(i))
            if not r['replay']['legal']:
                continue
            h = r['history']
            for j,u in enumerate(r['tape'][:28]):
                v = h[14+j]
                b = W.B.B.F.B.body(v['q'],h[13+j]['q'],v['ref'])*np.tile(V.SIGN,3)
                b[:5] += shift
                self.drives[n,j] = np.asarray(u[:5])*V.SIGN+self.actor.gain@b
            n += 1
        assert n==len(self.views)==9


def right(x):
    return W.L.projection(x)>.30


def family(card,leg):
    return 'right' if leg else 'ordinary'


@contextmanager
def context():
    with (patch.multiple(M,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,Memory=T.U.Memory),
          patch.object(M.J.D,'Motor',T.X.M.Motor),patch.object(W.L,'family',family),
          patch.multiple(W,cue=right,Wing=Mirror)):
        yield


def report():
    p = M.check()
    m = T.X.M.Motor()
    m.wing = Mirror(m)
    with M.context():
        data = {k:A.audit(k,p,m) for k in ROLES}
    s = {k:v[0] for k,v in data.items()}
    paired,advance = {},{}
    for k,r in s.items():
        r['first_six'] = sum(r['scores'][:6])
        del r['first']
        for name in ('','_paid'):
            r['right'+name] = r.pop('left'+name)
        print(k,r['scores'],r['total'],r['right_paid'],r['right'],r['wing_paid'],r['wing'])
        if k=='trio':
            continue
        b = s['trio']
        dif = np.subtract(r['scores'],b['scores'])
        paired[k] = dict(A.compare(data[k][1],data['trio'][1]),minimum=int(dif.sum()-dif.max()))
        advance[k] = bool(dif.sum()>=5 and paired[k]['minimum']>0 and r['right_paid']>b['right_paid']
                          and not paired[k]['opening_loss'] and r['coverage']['reply_rate']>=.98)
    a = s['carry']
    transfer = (advance['carry'] and a['first_six']>s['cold']['first_six'] and
                a['total']>max(s[k]['total'] for k in ('cold','imitate')))
    print(advance,transfer)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=s,paired=paired,advance=advance,transfer=transfer))


if __name__=='__main__':
    arg = sys.argv[1]
    with context():
        globals()[arg]() if arg in ('design','report') else M.run(ROLES[int(arg)])
