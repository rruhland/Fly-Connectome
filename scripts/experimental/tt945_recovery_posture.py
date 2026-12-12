"""Shift the between-stroke recovery posture before the opponent replies."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt934_early_games as Y,tt944_posture_warning as W
from .tt4_transfer_trial import _read,_write,_hash

G,J = Y.G,Y.J
ROOT = Path('artifacts/tt945_recovery_posture')
PLAN = ROOT/'protocol.json'
CAP = 1.20


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Y.PLAN)
    assert not _read(W.ROOT/'summary.json')['advance']
    files = [Path(__file__),Path(Y.__file__),Y.PLAN,Y.ROOT/'summary.json',Y.ROOT/'early.json',
             W.PLAN,W.ROOT/'summary.json',Path(J.G.__file__)]
    with Y.context():
        for i,h in zip(Y.INDICES,_read(Y.ROOT/'early.json')['files'],strict=True):
            f = G.path('early',i)
            assert _hash(f)==h
            files.append(f)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(roles=['rest'],cap=CAP,
        method='TT934 earlier high motor unchanged. Intervene after '
        'outgoing detection during recovery only, when the fast return '
        'is not yet known. Limit fourth joint reference to 1.20 rad '
        'instead of allowing a reset to 1.59. Same step limits. All '
        'active drives and feedback unchanged. First stroke on each '
        'serve unaffected except for memory from earlier actions. '
        'Continue learning through 12 complete historical mixed starts, '
        'reconstruct all active commands and memory, check requests '
        'and physical awards. Compare with TT934 early. Diagnostic only.',
        gate='For followup require at least ten more returns, no median '
        'decrease, no new immediate failure, higher legal fraction on '
        'right cues, at least 99% replies and gains on >=4 games. '
        'No tuning the cap. If failed, retain original recovery.')
    _write(PLAN,p)


class Player(Y.Player):
    def command(self,x,q,ref,stride,lo,hi):
        u = super().command(x,q,ref,stride,lo,hi)
        if self.windows and (self.active is None or self.active['expired']):
            v = float(np.clip((CAP-ref[3])/stride[3],-.8,.8))
            if u[3]>v:
                u = u.copy()
                u[3] = v
        return u


@contextmanager
def course(a):
    with Y.course(a),patch.object(J.T,'Player',Player):
        yield


def run():
    with patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=('rest',),INDICES=Y.INDICES,
                        motor=lambda role:Y.motor('early'),context=course):
        G.run('rest',0)


def right(folder,name):
    count = paid = 0
    s = _read(folder/f'{name}.json')
    for i,h in zip(Y.INDICES,s['files'],strict=True):
        f = folder/f'{name}-{i:02}.json.gz'
        assert _hash(f)==h
        for pt in _read(f)['points']:
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                if G.R.R.right(w['ticks'][0]['x']):
                    count += 1
                    paid += c['legal']
    return dict(n=count,paid=paid)


def report():
    base = _read(Y.ROOT/'early.json')
    new = _read(ROOT/'rest.json')
    a,b = base['stats'],new['stats']
    c,d = right(Y.ROOT,'early'),right(ROOT,'rest')
    delta = np.subtract(b['scores'],a['scores'])
    replies = new['coverage']['reply_rate']
    ok = bool(sum(delta)>=10 and b['median']>=a['median'] and not b['zeros'] and
              d['paid']*c['n']>c['paid']*d['n'] and replies>=.99 and sum(delta>0)>=4)
    print(a,b,c,d,replies,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),study=_hash(ROOT/'rest.json'),delta=delta.tolist(),
          right=[c,d],replies=replies,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
