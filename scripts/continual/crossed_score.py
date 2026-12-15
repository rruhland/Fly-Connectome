"""CL049. Compare physically matched openings before reactive replies diverge."""
from pathlib import Path
import sys

import numpy as np

from . import live_score as u
from .crossed_openings import ROOT
from .live_score import _read,_write,digest


def compare(a,b):
    same = u.check_opening(dict(points=[a]),dict(points=[b]))
    assert same['same_camera'] and same['same_onset']
    h = [p['placements']['delivered'][0] for p in (a,b)]
    start = a['windows'][0]['t']
    # Through the command producing the earlier contact. If neither hits,
    # compare the first 16 controls of the committed stroke.
    steps = [d['near_contact']['step'] for d in h if d.get('near_contact')]
    end = min(steps) if steps else start+16
    assert end>start
    x,y = (p['windows'][0]['ticks'][0] for p in (a,b))
    def gap(c,d):
        return float(np.max(np.abs(np.subtract(c,d))))
    err = gap(a['actions'][start:end],b['actions'][start:end])
    return dict(count=end-start,err=err,same=err<=1.e-8,q=gap(x['q'],y['q']),
                ref=gap(x['ref'],y['ref']),contact=[bool(d.get('near_contact')) for d in h],
                won=[bool(d['near_landed']) for d in h])


def assess(rows):
    out = {}
    for key in rows[0]:
        rec = [r[key] for r in rows]
        a,b = np.array([v['won'] for v in rec]).T
        out[key] = dict(awards=[int(a.sum()),int(b.sum())],same=sum(r['same'] for r in rec),
                        gains=np.flatnonzero(b&~a).tolist(),losses=np.flatnonzero(a&~b).tolist())
    def net(k):
        return len(out[k]['gains'])-len(out[k]['losses'])
    change = net('clamp')*net('stand')<0 and min(abs(net(k)) for k in ('clamp','stand'))>=4
    return dict(contrast=out,adapt=change and min(out[k]['same'] for k in ('ordinary','learned'))>=3)


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt462_streak_match as match,tt1185_switch_audit as changes
    folder = ROOT/'direct'
    new = _read(folder/'fixed.json')
    plan = _read(folder/'protocol.json')
    assert all(digest(k)==v for k,v in plan['pins'].items())
    assert all(_read(u.SOURCE)[k]==plan[k] for k in ('start','deck','fixed'))
    assert len(new['files'])==12
    panels = [u.ROOT/role/'direct' for role in u.ROLES]+[folder]
    files = [f/'fixed.json' for f in panels]
    pins = [Path(__file__).resolve().relative_to(Path.cwd()),Path(u.__file__).resolve().relative_to(Path.cwd()),*files]
    games,rows = [],[]
    for i in range(12):
        points = []
        for f,h in zip(panels,files):
            path = f/f'fixed-{i:02}.json.gz'
            assert digest(path)==_read(h)['files'][i]
            g = _read(path)
            assert g['complete'] and g['protocol']==digest(f/'protocol.json')
            assert match.verify_stream(g,plan['deck'],i)==_read(h)['stats']['scores'][i]
            points.append(u.first(g))
        a,b,c,d = points
        assert g['start']==g['end']==plan['start']
        for pt in g['points']:
            assert len(pt['windows'])==pt['offers']==len(pt['credit'])
            assert all(c['eligibility']['program']==1 for c in pt['credit'])
        games.append(g)
        rows.append(dict(ordinary=compare(a,b),learned=compare(d,c),clamp=compare(a,d),stand=compare(b,c)))
    return dict(rows=rows,stats=new['stats'],movement=changes.summarize(changes.records(games)),
                cpu=new['cpu'],pins={str(k):digest(k) for k in pins},**assess(rows))


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['adapt'],d['stats'],d['contrast'],d['cpu'])
