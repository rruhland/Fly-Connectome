"""Audit actual consecutive spin, fallbacks and legal responses in mixed rallies."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import tt1355_mixed_spin as G, tt1315_spin_audit as A
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1356_spin_delivery')


def components(event):
    return (A.frame(event['velocity'])@event['spin']).tolist()


def reversal(a,b,threshold):
    return [min(abs(a[i]),abs(b[i]))>=threshold and a[i]*b[i]<0 for i in (0,2)]


def summarize(records):
    keys = set(k for r in records for k in r['groups'])
    return {k:[sum(int(r['paid']) for r in records if k in r['groups']),
               sum(k in r['groups'] for r in records)] for k in sorted(keys)}


def inspect(root):
    with patch.object(A.panel,'ROOT',root):
        rows,pins = A.archive()
    states = []
    last = None
    out = []
    pairs = []
    for r in rows:
        p = _read(root/f"prior-{r['game']:02}.json.gz")['points'][r['point']]
        req = p['placements']['requested'][r['leg']]
        d = p['placements']['delivered'][r['leg']]
        assert d['near_landed']==p['credit'][r['leg']]['legal']
        if root==G.ROOT:
            assert ('brush' in req)==G.brush(p['card'],r['leg'])
        far,table = [components(r[k]) for k in ('far','table')]
        states.append(A.state(r,'far'))
        h,b = d['near_contact'],d['near_bounce']
        signed = (req.get('preview') or {}).get('signed_component')
        flag = 'special' if signed is not None else 'brush_fallback' if 'brush' in req else 'ordinary'
        tags = ['all',flag,'request_'+req.get('brush','none'),'sector_'+r['selected']]
        if abs(far[2])>=20:
            tags.append('sidespin_20')
        if far[0]<=-20:
            tags.append('backspin_20')
        if table[0]<=-20:
            tags.append('backspin_after_20')
        if table[0]>=20:
            tags.append('topspin_after_20')
        if h is None:
            tags.append('no_touch')
        else:
            if abs(h['ball'][0])>=.4:
                tags.append('outer')
            if h['ball'][2]>=1.25:
                tags.append('high')
            if h['ball'][2]<.95:
                tags.append('low')
            if h['time']-b['time']<.15:
                tags.append('short')
        if -b['velocity'][1]>=4. and b['ball'][1]<=-.75:
            tags.append('fast_deep')
        key = r['game'],r['point'],r['leg']
        consecutive = last and last['key']==[*key[:2],key[2]-1]
        if consecutive:
            pairs.append([last['state'],states[-1]])
            for threshold in [10,20]:
                rev = reversal(last['far'],far,threshold)
                if any(rev):
                    tags.append(f'reversal_{threshold}')
                for j,label in enumerate(['vertical','side']):
                    if rev[j]:
                        tags.append(f'{label}_reversal_{threshold}')
        last = dict(key=list(key),state=states[-1],far=far,table=table,groups=tags,paid=r['paid'])
        out.append(last)
    return dict(tapes=pins,records=out,groups=summarize(out),
                far=A.stats(states),changes=A.changes(pairs))


def matched():
    """Check the first change per game before the interventions diverge."""
    pairs = []
    for i in _read(G.PLAN)['indices']:
        prior,now = [_read(base/f'prior-{i:02}.json.gz') for base in (G.M.ROOT,G.ROOT)]
        assert G.M.N.opening(prior)==G.M.N.opening(now)
        a,b = prior['points'][0],now['points'][0]
        k = next((r['leg'] for r in b['placements']['requested'] if 'brush' in r),None)
        if k is None or k>=min(len(p['placements']['delivered']) for p in (a,b)):
            continue
        u,v = [p['placements']['requested'][k] for p in (a,b)]
        assert all(u[name]==v[name] for name in ('target','time_s','observed_ball',
                    'observed_incoming','observed_spin','carriage'))
        pairs.append(dict(game=i,leg=k,brush=v['brush'],target=v['target'],
                     paid=[p['credit'][k]['legal'] for p in (a,b)]))
    return pairs


def run():
    ROOT.mkdir(exist_ok=True)
    s = _read(G.ROOT/'summary.json')
    assert _read(G.ROOT/'switch.json')['protocol']==_hash(G.PLAN)
    reports = [inspect(root) for root in (G.M.ROOT,G.ROOT)]
    g = reports[1]['groups']
    def count(k):
        return g.get(k,[0,0])[1]
    passed = (s['rate']>=.99 and s['switches']['multiple'][1]>=.60*count('all')
              and count('sidespin_20')>=4 and count('reversal_10')>0 and count('backspin_after_20')>0)
    _write(ROOT/'summary.json',dict(script=_hash(Path(__file__)),source=_hash(G.ROOT/'summary.json'),
        witness=_hash(G.ROOT/'switch.json'),control=reports[0],mixed=reports[1],matched=matched(),passed=passed))
    print(s['stats'],s['rate'],g,passed)


if __name__=='__main__':
    run()
