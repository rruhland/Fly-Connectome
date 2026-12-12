"""Measure actual high exposure under a focused physical return practice law."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt817_mixed_audit as A, tt873_extended_games as G, tt892_fresh_adjustment as F
from .tt4_transfer_trial import _read,_write,_hash

P,E,S,Q = A.pilot,G.E,G.S,F.Q
ROOT = Path('artifacts/tt900_high_exposure')
PLAN = ROOT/'protocol.json'


def family(card,leg):
    return 'high' if leg else 'ordinary'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    deck = _read(G.PLAN)['deck']
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][:6]]
    files = [Path(m.__file__) for m in (P,E,S,Q,G,F,A,A.witness,A.flight,P.OP,P.flight,P.mixed.high)]
    files += [Path(__file__),G.PLAN,G.ROOT/'summary.json',Q.PLAN,P.PLAN,P.ROOT/'native-audit.json',
              Q.PRIOR,F.LAST,P.coverage.ROUTES,P.coverage.POSES,P.OP.ATLAS,P.OP.ROUTES]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=cases,rule=_read(Q.PRIOR)['rule'],start=_read(F.LAST)['end'],
        method='First six historical TT783 starts, one full native point '
        'each, same TT817 partner but continuously drawn high requests on '
        'every earned reply and usual physical fallback. Unchanged opening. '
        'TT888 with TT872 terminal memory and continuous selector and clock '
        'learning throughout. No TT892 play in this practice. Stop between '
        'points on reaching twelve earned deliveries after at least three '
        'starts, or 180 CPU s. Replay with TT817 independent physical path '
        'and CAD verification. A request alone earns no coverage.',
        gate='For developing a high skill on this source seek at least '
        'three independently verified high crossings on at least two '
        'starts, >=99% replies and no penetrations. Report actual contact '
        'height and whether it differs from verified passage. No fresh '
        'credit. Stop this source on inadequate exposure.'))


def path(i):
    return ROOT/f'point-{i:02}.json.gz'


def play():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([3])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Q.Motor(p['rule'])
    state = p['start']
    files,points = [],[]
    cpu = 0.
    replies = 0
    with (E.context('carry'),patch.object(P,'family',family),P.broadened(a),
          patch.object(S.M.C.core,'draw',P.draw),S.C.NEAR.local.partner.enabled([])):
        for i,c in enumerate(p['cases']):
            f = path(i)
            t = process_time()
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==state
                pt = z['point']
            else:
                mem = E.memory('carry',state)
                pt = E.J.T.point(c['card'],c['shot'],0,0,m,mem)
                assert pt['reason']!='timeout'
                z = dict(protocol=_hash(PLAN),point=pt,start=state,end=mem.state())
            clone,trace = E.verify(dict(points=[pt]),m,E.memory('carry',state),True)
            state = clone.state()
            assert state==z['end']
            if f.exists():
                assert trace==z['trace']
            else:
                z.update(trace=trace,cpu=process_time()-t)
                E.write(f,z)
            files.append(_hash(f))
            points.append((i,pt,True))
            cpu += z['cpu']
            replies += sum(v['answered'] for v in P.native_rows(pt,pilot=True))
            print(i,pt['closing_count'],replies,round(cpu,2),flush=True)
            if (len(points)>=3 and replies>=12) or cpu>=180:
                break
        summary = P.summarize(points,P.coverage.calibration())
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,practice=summary,completed=len(files),cpu=cpu))


def audit():
    with patch.multiple(P,ROOT=ROOT,PLAN=PLAN,family=family,record_path=path):
        A.run(3)
    s = _read(ROOT/'native-audit.json')
    t = _read(ROOT/'summary.json')
    assert s['completed']==t['completed']
    heights = [r for r in s['high_patch'] if r['leg']]
    ids = sorted(set(r['id'] for r in heights))
    ok = len(heights)>=3 and len(ids)>=2 and s['replies']>=.99*s['paid'] and not s['penetration']
    print(len(heights),ids,s['replies'],s['paid'],ok,flush=True)
    _write(ROOT/'result.json',dict(protocol=_hash(PLAN),play=_hash(ROOT/'summary.json'),
        audit=_hash(ROOT/'native-audit.json'),earned_high=len(heights),ids=ids,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
