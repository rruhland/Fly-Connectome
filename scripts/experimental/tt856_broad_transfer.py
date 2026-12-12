"""Does the projected ensemble survive broader physical replies without new lessons?"""
from pathlib import Path
from statistics import median
from unittest.mock import patch
import sys
from . import tt817_mixed_practice as P, tt848_lateral_consensus as M
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt856_broad_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = P.seal()
    files = [Path(__file__),Path(P.__file__),Path(M.__file__),P.PLAN,M.PLAN,M.W.PLAN,
             P.ROOT/'summary.json',M.ROOT/'pilot.json',*[P.record_path(i) for i in range(12)]]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(change='Repeat actual TT817 with exactly the TT848 trio replacing TT806. '
             'Fixed prior, projected and mirrored projected movement regressions with '
             'carried TT775 timing from original TT811 endpoint. Same broader practice '
             'partner, cards, shots and budget. One native point per assignment. '
             'Historical skill transfer, no left-specific lessons or evaluation credit.',
             gate='Require all twelve played, >=8 additional legal returns, '
             'at least as many supported cells returned, positive change '
             'outside 30 cm and >=98% replies for more extensive broad practice '
             'with this motor alone. Report actual height range separately.')
    _write(PLAN,p)


def check():
    for f in (PLAN,M.W.PLAN,M.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())


def play():
    check()
    with patch.multiple(P,ROOT=ROOT,PLAN=PLAN),patch.object(P.learner.D,'Motor',M.Motor):
        P.play(1)


def report():
    check()
    rows = []
    for root in (P.ROOT,ROOT):
        s = _read(root/'summary.json')
        h = s['practice']
        outside = sum(h['actual'][k]['legal'] for k in ('left','right'))
        rows.append(dict(scores=s['scores'],legal=h['legal'],median=median(s['scores']),
            replies=h['answered'],rate=h['reply_rate'],outside=outside,
            cells=h['grid']['at_least_one_return'],cpu=s['cpu_s'],end=s['end'],
            summary=_hash(root/'summary.json')))
    a,b = rows
    ok = (len(b['scores'])==12 and b['legal']>=a['legal']+8 and b['cells']>=a['cells']
          and b['outside']>a['outside'] and b['rate']>=.98)
    print(rows,ok)
    _write(ROOT/'comparison.json',dict(protocol=_hash(PLAN),old=a,trio=b,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
