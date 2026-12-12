"""Does the TT886 adjustment transfer to the extended opponent?"""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt873_extended_games as Z, tt888_direct_credit as Q, tt887_credit_transfer as B
from .tt4_transfer_trial import _read,_write,_hash

E,K = Z.E,Q.K
ROOT = Path('artifacts/tt891_credit_reach')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(B.ROOT/'summary.json')['stats']['locked']['advance']
    files = [Path(m.__file__) for m in (B,K,Q,Z,E,E.M,E.W,E.X.M,Z.J,Z.S,Z.S.match,Z.P,Z.P.OP)]
    files += [Path(__file__),Z.PLAN,Z.ROOT/'summary.json',Q.PLAN,Q.PRIOR,Q.ROOT/'summary.json',
              B.PLAN,B.ROOT/'summary.json',E.D.LAST,E.PLAN,Z.P.PLAN]
    for i,digest in enumerate(_read(Z.ROOT/'summary.json')['files']):
        assert _hash(Z.path(i))==digest
        files.append(Z.path(i))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        rule=_read(Q.PRIOR)['rule'],deck=_read(Z.PLAN)['deck'],
        method='Transfer fixed TT886 error preference to TT873 extended '
        'practice. First count the alerts on unchanged games. If sufficient '
        'exposure, play all twelve TT783 launches from TT861 with the same '
        'active online timing and left skill as TT873. Keep prior draws, '
        'stock fallback, physical replies, new actual deliveries, complete '
        'games through arm fault and independent command audit. Aim for '
        'improved wide play, no qualification credit.',
        gate='Require >=4 faults exposed with <=1 paid opening triggered '
        'before live test. Seek median >=4 vs 1.5, >=55 returns vs 43, '
        'no zeros, >=99% replies and more successes beyond 30 cm. Keep '
        'TT873 gate for larger practice.'))


def path(i):
    return ROOT/f'game-{i:02}.json.gz'


def screen():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    m = E.motor('carry')
    rows = []
    for i in range(Z.N):
        for j,pt in enumerate(_read(Z.path(i))['points']):
            for k,c in enumerate(pt['credit']):
                v = K.choose(m,pt,k)
                if v:
                    rows.append(dict(i=i,j=j,k=k,first=pt['opening_count']+k==0,legal=c['legal'],
                                     action=int(np.argmax(v))+1,margins=v))
    exposed = sum(not r['legal'] for r in rows)
    opening = sum(r['first'] and r['legal'] for r in rows)
    print(len(rows),exposed,opening)
    _write(ROOT/'exposure.json',dict(protocol=_hash(PLAN),rows=rows,exposed=exposed,opening=opening,
                                   advance=exposed>=4 and opening<=1))


def run():
    s = _read(ROOT/'exposure.json')
    assert s['protocol']==_hash(PLAN)
    if not s['advance']:
        return
    rule = _read(PLAN)['rule']
    def motor(role):
        assert role=='carry'
        return Q.Motor(rule)
    with patch.multiple(Z,ROOT=ROOT,PLAN=PLAN,path=path),patch.object(E,'motor',motor):
        Z.run()


if __name__=='__main__':
    globals()[sys.argv[1]]()
