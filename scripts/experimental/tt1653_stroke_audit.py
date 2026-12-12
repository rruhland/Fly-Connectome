"""Compare the first action change per native game and switches at each actual bounce."""
from pathlib import Path
from . import tt1652_live_strokes as L, tt1544_bounce_pressure as B
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1653_stroke_audit')
J = L.J


def report():
    with L.study():
        games,summary = {},{}
        for k in L.MODES:
            games[k],summary[k] = J.collect(L.ROOT,k)
            rows = [r for g in games[k] for p in g['points'] for r in B.offers(p)]
            assert len(rows)==summary[k]['answered']
            summary[k]['bounce'] = B.stats(rows)
            visits = summary[k]['visits']
            summary[k]['actions'] = [dict(uses=sum(v['action']==i for v in visits),
                paid=sum(v['legal'] for v in visits if v['action']==i)) for i in range(5)]
    changes = {k:J.differences(games['online'],games[k]) for k in L.MODES[1:]}
    net = {k:sum(i['net'] for i in rows) for k,rows in changes.items()}
    stats = {k:s['stats'] for k,s in summary.items()}
    a,b = stats['online'],stats['prior']
    passed = (net['prior']>=2 and net['frozen']>=1 and a['median']>=b['median'] and
              a['zeros']<=b['zeros'] and summary['online']['rate']>=.99 and
              all(a['total']>stats[k]['total'] for k in L.MODES[1:]))
    files = [Path(m.__file__) for m in (L,J,B,B.M)]+[Path(__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    return dict(pins=pins,summary=summary,changes=changes,net=net,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for k,v in s['summary'].items():
        print(k,v['stats'],v['answered'],v['actions'],v['bounce']['multi'],v['bounce']['repeated'])
    print(s['net'],s['passed'])
