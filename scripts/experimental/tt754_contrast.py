"""Compare only the first different command on a common trajectory."""
from collections import Counter
from pathlib import Path
from . import tt754_tolerance_course as P
from .tt4_transfer_trial import _read,_write,_hash


def split(a,b):
    for i,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert p['shot']==q['shot'] and p['card']==q['card']
        if p['actions']==q['actions']:
            assert p['events']==q['events'] and p['placements']==q['placements']
            continue
        t = next(j for j,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
        k = next(j for j,w in enumerate(p['windows']) if w['t']+10==t)
        x,y = p['windows'][k],q['windows'][k]
        assert x['t']==y['t'] and x['ticks'][:11]==y['ticks'][:11] and x['pre']==y['pre']
        ca,cb = p['credit'][k],q['credit'][k]
        left,right = ca['eligibility'],cb['eligibility']
        assert left['action']!=right['action'] and left['miss']==right['miss']
        assert P.M.A.receipts.arrival(p['events'],p['placements']['delivered'][k])==P.M.A.receipts.arrival(
            q['events'],q['placements']['delivered'][k])
        return dict(game=a['index'],point=i,leg=k,tick=t,miss=left['miss'],carry=left,other=right,
                    paid=[ca['legal'],cb['legal']],returns=[a['returns'],b['returns']])
    assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])


def run():
    f = P.ROOT/'summary.json'
    s = _read(f)
    assert s['protocol']==_hash(P.PLAN)
    paths = {k:[P.ROOT/f'{k}-{i:02}.json.gz' for i in range(24)] for k in P.ROLES}
    for k,files in paths.items():
        assert [_hash(v) for v in files]==s['results'][k]['files']
    result = {}
    for name in ['frozen','reset']:
        changes = []
        for a,b in zip(paths['carry'],paths[name],strict=True):
            value = split(_read(a),_read(b))
            if value:
                changes.append(value)
        counts = Counter('both' if all(r['paid']) else 'neither' if not any(r['paid'])
                         else 'carry' if r['paid'][0] else 'other' for r in changes)
        result[name] = dict(changes=changes,counts=counts,
                            added=sum(r['carry']['action'] for r in changes))
        print(name,counts,[(r['game'],r['leg'],r['carry']['action'],r['paid']) for r in changes])
    _write(P.ROOT/'contrast.json',dict(summary=_hash(f),script=_hash(Path(__file__)),result=result))


if __name__=='__main__':
    run()
