"""CL431. Compare matched openings before the earliest anticipatory command."""
from pathlib import Path
import sys
from . import phase_preview as trial,shared_frames_score as first
from .phase_preview import previous,ROOT,play,audit,digest,_read,_write


def compare(a,b):
    contrast = audit.contrast(a,b)
    lagged = []
    for i,(g,h,r) in enumerate(zip(a,b,contrast['rows'],strict=True)):
        age = previous.SCHEDULE[i//4]
        if age:
            lagged.append(r['delta'])
        for p,q in zip(g['points'],h['points']):
            assert p['card']==q['card'] and p['shot']==q['shot']
            u = next((j for j,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y),None)
            end = len(p['obs']) if u is None else u+1
            assert p['obs'][:end]==q['obs'][:end]
            assert p['rays'][:max(0,end-age)]==q['rays'][:max(0,end-age)]
            if u is not None:
                break
    delta = sum(lagged)
    rest = contrast['delta']-delta
    passes = delta>=4 and delta>max(lagged) and rest>=0
    return dict(contrast,delayed=delta,ordinary=rest,passes=passes)


def report():
    files = {Path(__file__),Path(first.__file__),Path(trial.__file__),Path(previous.matched.__file__)}
    oldroot = previous.ROOT
    files.add(oldroot/"results.json")
    baseline = _read(oldroot/"results.json")
    with trial.context():
        results = audit.report()
        current = {}
        comparisons = {}
        for i,k in enumerate(play.ROLES):
            p = ROOT/k/f'live-{i}.json.gz'
            q = oldroot/k/p.name
            assert p!=q
            files.update((p,q))
            games = _read(p)['games']
            current[k] = games
            old = _read(q)
            assert [g['returns'] for g in old['games']]==baseline['stats'][k]['scores']
            assert all(digest(f)==v for f,v in old['pins'].items())
            comparisons[k] = compare(games,old['games'])
            s = results['stats'][k]
            s['openings'] = first.openings(list(map(first.first_offer,games)))
            s['leads'] = [[r['lead'] for r in g['requests']] for g in games]
            for g in games:
                for point in g['points']:
                    count = point['frames']
                    assert count['shared']==(len(point['obs'])+3)//4
        results['waiting'] = comparisons
        results['retained'] = results['carry'] and comparisons['carry']['passes']
        for k in play.ROLES[1:]:
            compare(current['carry'],current[k])
    results['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    return results


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    d = report()
    _write(ROOT/'results.json',d)
    for k,s in d['stats'].items():
        r = d['waiting'][k]
        print(k,s['scores'],s['total'],s['median'],s['blocks'],r['delayed'],r['ordinary'],r['passes'])
    print(d['retained'],d['cpu'])
