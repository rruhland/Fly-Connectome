"""Test the same practiced player with TT817's extended opponent in complete games."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt872_fresh_competence as E, tt817_mixed_practice as P
from .tt4_transfer_trial import _read,_write,_hash

S,J = E.S,E.J
ROOT = Path('artifacts/tt873_extended_games')
PLAN = ROOT/'protocol.json'
N = 12
family = P.family


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    f = Path('artifacts/tt783_cross_roster/protocol.json')
    deck = _read(f)['deck']
    files = [Path(m.__file__) for m in (P,E,E.M,E.W,E.X.M,J,S,S.match,P.OP,P.flight)]
    files += [Path(__file__),P.PLAN,E.D.LAST,E.PLAN,f,P.coverage.ROUTES,P.coverage.POSES]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        deck=deck,method='First 12 historical TT783 launches under TT817 expanded '
        'physical partner. Maintain alternating compact and lateral. Request high, '
        'ordinary, left, forward low and right continuously within each point. '
        'Keep the standard reactive fallback. All games to arm fault with '
        'uncapped replies, serves unpaid and opponent misses preserving the '
        'count. TT859 after TT861. Continuous timing and competence. This '
        'branch stays separate from prospective evaluation. No changes after '
        'viewing fresh scores. Assess actual coverage and sources of attrition.',
        gate='Pursue a larger practice panel with this motor only if median '
        '>=10 and >=99% replies, actual touches beyond +/-30 cm on both sides '
        'and >=1 actual high above 1.25 m. Report all failures and nominal '
        'requests separately from reached sectors. No qualification claim.'))


def path(i):
    return ROOT/f'game-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    deck = p['deck']
    S.C.worker([2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = E.motor('carry')
    state = _read(E.D.LAST)['end']
    files,points,scores = [],[],[]
    cpu = 0.
    with (E.context('carry'),patch.object(P,'family',family),P.broadened(a),
          patch.object(S.M.C.core,'draw',P.draw)):
        for i in range(N):
            f = path(i)
            t0 = process_time()
            if f.exists():
                g = _read(f)
                assert g['protocol']==_hash(PLAN) and g['start']==state
            else:
                g = J.F.X.native(i,deck,m,E.memory('carry',state))
                g.update(protocol=_hash(PLAN))
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert S.match.verify_stream(g,deck,i)==g['returns']
            copy,trace = E.verify(g,m,E.memory('carry',state),True)
            assert copy.state()==g['end']
            state = g['end']
            if f.exists():
                assert trace==g['trace']
            else:
                g.update(trace=trace,cpu=process_time()-t0)
                E.write(f,g)
            points.extend((i,q,True) for q in g['points'])
            files.append(_hash(f))
            scores.append(g['returns'])
            cpu += g['cpu']
            print(i,g['returns'],len(g['points']),state['n'],flush=True)
        coverage = P.summarize(points,P.coverage.calibration())
    assert coverage['legal']==sum(scores)
    stats = E.X.M.stats(scores)
    ok = (stats['median']>=10 and coverage['reply_rate']>=.99 and
          all(coverage['actual'][k]['touches'] for k in ('left','right','high')))
    print(stats,coverage['actual'],coverage['reply_rate'],ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,stats=stats,cpu=cpu,
                                   coverage=coverage,advance=bool(ok)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
