"""Measure actual vertical changes after separation, including failed returns."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2100_vertical_change as V
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2101_vertical_audit')
J,F = V.J,V.F
H = J.J
A = H.A


def collect(mode,study,root):
    protocol = root/mode/'protocol.json'
    with study,F.study(),patch.object(H.J.R,'BANK',F.BANK),patch.object(A,'Check',H.Check),F.L.study():
        with F.L.G.study(mode):
            games,s = F.L.G.W.collect('fixed')
        visits = A.replay(games,mode,_read(protocol)['fixed'])
    files = [protocol,root/mode/'fixed.json',root/mode/'replay/fixed.json']
    files += sorted((root/mode).glob('fixed-??.json.gz'))
    assert len(games)==len(files)-3==12
    assert all(g['complete'] and g['points'][-1]['reason']=='arm_fault' for g in games)
    return games,s,visits,files


def report():
    games,s,visits,files = collect('online',V.study(),V.ROOT)
    files += [Path(m.__file__) for m in (J,F,H,H.J,A,A.A.G,V)]+[Path(__file__),J.ROOT/'summary.json']
    rows = []
    for i,g in enumerate(games):
        old = J.P.ROOT/'online'/f'fixed-{i:02}.json.gz'
        files.append(old)
        assert g['points'][0]['shot']==_read(old)['points'][0]['shot']
        for p in g['points']:
            for r in J.receipts(p):
                req = p['placements']['requested'][r['leg']]
                note = req.get('preview') or {}
                r['target'] = note.get('rise_goal')
                r['forecast'] = note.get('estimated_rise')
                r['fallback'] = req['selected_index']
                if r['target'] is not None:
                    assert abs(abs(r['v']['rise']-note['previous_rise'])-r['change']['rise'])<1.e-10
                rows.append(r)
    assert len(rows)==s['answered']==len(visits)
    for r,t in zip(rows,visits,strict=True):
        assert r['paid']==t['legal']
        r['kind'] = t['kind']
    b = A.A.G.stats(rows)
    metrics = {name:A.A.grade([r for r in rows if fn(r)]) for name,fn in [
        ('high',lambda r:(r['contact_height'] or 0)>=1.25),('wide',lambda r:r['wide']),
        ('low',lambda r:r['optical_height']<1.),('deep',lambda r:r['v']['depth']>=1.1),
        ('target',lambda r:r['target'] is not None),('fallback',lambda r:(r['fallback'] or 0)>0)]}
    passed = (b['changes']['rise'][1]>=2 and b['deep'][1]>=3 and metrics['high']['n']>=1
              and b['multi'][1]*2>=len(rows) and s['rate']>=.99)
    return dict(pins=F.W.T.G.B.A.pins(files),summary=s,bounce=b,by_type=metrics,rows=rows,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['summary']['stats'],s['bounce'],s['by_type'],s['passed'])
