"""Recount low substitutions, actual consecutive arrivals and return quality."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)

from . import tt2260_low_after_high as Z
from .tt4_transfer_trial import _read,_write

A,F = Z.H.A.A,Z.F
G = A.A.A.G
ROOT = Path('artifacts/tt2261_low_audit')


@contextmanager
def study(root):
    with patch.object(F,'ROOT',root),patch.object(F.L.G.L.O,'S',Z):
        yield


def panel(role,root):
    games,s,visits,files = A.collect(role,study(root),root)
    files.extend(Path(m.__file__) for m in (Z,A,A.A,A.J,G,G.M,F))
    rows,attempts,failures = [],[],[]
    for i,g in enumerate(games):
        Z.check_game(g)
        for j,p in enumerate(g['points']):
            placements = p['placements']
            requested = placements['requested']
            d = placements['delivered']
            line = list(G.M.offers(p))[1:]
            if p['reason']=='opponent_miss':
                failures.append([i,j,p['card']['id']])
            for k,r in enumerate(requested):
                if 'low' not in r:
                    continue
                meta = r['low']
                assert meta['prior']==Z.V.previous(p['events'],r['time_s'])>=2.92
                assert 64>=meta['verified']>=meta['qualified']>=max(meta['large'],meta['deep'])
                attempts.append(dict(i=i,j=j,k=k,delivered=k<len(d),**meta))
            for k,(r,b) in enumerate(zip(A.J.receipts(p),line,strict=True),1):
                request = requested[k]
                note = request.get('low',{})
                used = bool(note.get('selected'))
                t = d[k]['near_bounce']['time']
                delta = t-d[k-1]['near_bounce']['time']
                prior = Z.V.previous(p['events'],request['time_s'])
                drop = prior-r['v']['rise']
                assert abs(abs(drop)-r['change']['rise'])<1.e-10
                if used:
                    proposal = request['preview']
                    assert r['family']=='depth' and r['proof'] and r['proof']['bounce_error']<.001
                    assert proposal['previous_rise']==prior and prior-proposal['estimated_rise']>=1.01
                    assert proposal['rise_goal']==note['goal'] and note['large']
                rows.append(dict(r,i=i,j=j,after_high=bool(note),substitution=used,
                    drop=drop,seconds=b['dt'],bounce_interval=delta,fallback=b['fallback']))
    assert len(rows)==len(visits)==s['answered']
    assert len(failures)+len(rows)==s['stats']['total']
    for v,r in zip(visits,rows,strict=True):
        assert (v['i'],v['j'],v['k'],v['legal'])==(r['i'],r['j'],r['leg'],r['paid'])
        r.update(kind=v['kind'],action=v['action'],frozen=v['frozen'])
    b = G.stats(rows)
    groups = {name:A.A.A.grade([r for r in rows if fn(r)]) for name,fn in [
        ('low_substitution',lambda r:r['substitution']),
        ('large_drop',lambda r:r['drop']>=1),('qualified_drop',lambda r:r['substitution'] and r['drop']>=1),
        ('repeat_multi',lambda r:r['multiple'] and r['previous_multiple']),
        ('high',lambda r:(r['contact_height'] or 0)>=1.25),
        ('wide',lambda r:r['wide']),('deep',lambda r:r['v']['depth']>=1.1),
        ('fallback',lambda r:(r['fallback'] or 0)>0),('unknown',lambda r:r['fallback'] is None),
        ('changed',lambda r:r['frozen']!=r['action'])]}
    clocks = {k:G.M.quant([r[k] for r in rows]) for k in ('seconds','bounce_interval','timing','contact_height')}
    passed = (groups['qualified_drop']['n']>=2 and b['deep'][1]>=3 and groups['high']['n']>=1
              and b['multi'][1]*2>=len(rows) and s['rate']>=.99)
    out = dict(summary=s,rows=rows,attempts=attempts,failures=failures,groups=groups,
               bounce=b,clocks=clocks,passed=passed)
    return games,out,files


def report():
    _,result,files = panel('online',Z.ROOT)
    files += [Path(__file__),Z.ROOT.parent/'tt2221_flat_audit/summary.json']
    return dict(result,pins=F.W.T.G.B.A.pins(files))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['summary']['stats'],s['summary']['rate'],s['bounce'],s['groups'],s['clocks'],s['passed'])
