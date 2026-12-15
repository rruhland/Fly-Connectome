"""CL085. Grade after-action estimates separately from the observation path."""
from pathlib import Path
from collections import Counter
import numpy as np
from .table_impulse import ROOT,DATA,archives,windows,impulse,play,_read,_write,digest


def median(xs):
    return float(np.median(xs)) if len(xs) else None


def grade(rows):
    seen = [r for r in rows if r['hit'] and r['t'] is not None]
    signed = [r for r in rows if r['estimate'] is not None]
    return dict(n=len(rows),hits=sum(r['hit'] for r in rows),seen=len(seen),
                false=sum(not r['hit'] and r['t'] is not None for r in rows),
                mm=median([abs(r['distance']-r['r'])*1000 for r in seen]),
                ticks=median([abs(r['at']-r['t']) for r in seen]),
                reasons=dict(Counter(r['reason'] for r in rows)),available=len(signed),
                error=median([abs(r['estimate']-r['truth']) for r in signed]))


def schedule(rows,first):
    estimates = []
    for slot in range(4):
        group = [r for r in rows if r['slot']==slot]
        if first:
            group = group[:1]
            assert group[0]['key'][0]==0 and group[0]['key'][2]==0
        values = [r['estimate'] for r in group if r['estimate'] is not None]
        estimates.append(median(values) if values else 0.)
    target = np.asarray(impulse.job.ANGLES)
    return dict(values=estimates,correct=int((target*estimates>0).sum()),
                error=median(abs(target-estimates)))


def report():
    data = _read(DATA)
    assert all(digest(k)==v for k,v in data['pins'].items())
    records = iter(data['records'])
    files = set()
    all_rows = []
    for role,slot,folder,subset in archives(files):
        for key,w,p in windows(folder,subset,files):
            r = next(records)
            assert (r['role'],r['slot'],r['key'])==(role,slot,list(key))
            k = key[2]
            d = p['placements']['delivered'][k]
            assert d['leg']==k
            contact = d.get('near_contact')
            truth = impulse.job.ANGLES[slot] if role in play.ROLES else 0.
            v = dict(**r,truth=truth,hit=bool(contact),won=p['credit'][k]['legal'])
            if contact:
                v.update(at=contact['time']*60-w['t'],
                         distance=float(np.linalg.norm(np.subtract(contact['location'],contact['racket']))))
            all_rows.append(v)
    assert next(records,None) is None
    groups = {}
    for role in (*play.ROLES,'drive','neutral'):
        rows = [r for r in all_rows if r['role']==role]
        g = dict(all=grade(rows),opening=grade([r for r in rows if not r['key'][2]]),
                 earned=grade([r for r in rows if r['key'][2]]),fault=grade([r for r in rows if not r['won']]))
        if role in play.ROLES:
            g.update(first=schedule(rows,True),four=schedule(rows,False))
        groups[role] = g
    s = groups['stay']['all']
    neutral = groups['neutral']['all']['error']
    def learn(k):
        r = groups['stay'][k]
        return r['correct']==4 and r['error']<.04 and neutral is not None and neutral<.04
    good = s['seen']>=.8*s['hits'] and s['false']<=1 and s['mm']<12 and s['ticks']<.5
    files.update([DATA,Path(__file__),Path(impulse.job.__file__)])
    return dict(groups=groups,criteria=dict(sensor=good,first=learn('first'),four=learn('four')),
                cpu=data['cpu'],pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['criteria'])
    for k,v in d['groups'].items():
        print(k,v['all'],v.get('first'),v.get('four'))
