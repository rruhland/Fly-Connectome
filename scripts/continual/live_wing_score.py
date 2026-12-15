"""CL064. Check the public onset responses, TT462 count and first matched changes."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from . import live_wing as l
from .live_score import _read,_write,digest


def compare(a,b):
    """Check command prefixes, credited returns and the first eligible changed input."""
    for j,(x,y) in enumerate(zip(a['points'],b['points'])):
        assert x['card']==y['card'] and x['shot']==y['shot']
        for k,(u,v) in enumerate(zip(x['windows'],y['windows'])):
            assert u['t']==v['t'] and u['ticks'][0]==v['ticks'][0]
            t = u['t']
            assert x['actions'][:t]==y['actions'][:t]
            n = min(len(u['ticks']),len(v['ticks']))
            if x['actions'][t:t+n]!=y['actions'][t:t+n]:
                assert k>0
                d,e = [p['placements']['delivered'][k] for p in (x,y)]
                assert d['far_contact']==e['far_contact']
                assert x['credit'][:k]==y['credit'][:k]
                return dict(j=j,k=k,t=t,id=x['card']['id'],
                    before=x['credit'][k]['legal'],after=y['credit'][k]['legal'])
        assert x['actions']==y['actions'] and x['events']==y['events']
    assert len(a['points'])==len(b['points']) and a['returns']==b['returns']
    return None


def panel(role,flight,match,changes,policy,base,limits):
    folder = l.ROOT/role/'direct'
    p = _read(folder/'protocol.json')
    assert all(digest(k)==v for k,v in p['pins'].items())
    assert all(p[k]==_read(l.SOURCE)[k] for k in ('deck','fixed','start'))
    info = _read(folder/'fixed.json')
    assert len(info['files'])==12
    bank = l.library(flight)
    assert p['teachers']==bank['ids']
    rows,games = [],[]
    outcomes,failures = Counter(),Counter()
    controls = 0
    for i,h in enumerate(info['files']):
        file = folder/f'fixed-{i:02}.json.gz'
        assert digest(file)==h
        g = _read(file)
        assert g['protocol']==digest(folder/'protocol.json') and g['complete']
        assert g['start']==g['end']==p['start']
        assert match.verify_stream(g,p['deck'],i)==info['stats']['scores'][i]
        games.append(g)
        for j,point in enumerate(g['points']):
            outcomes[point['reason']] += 1
            if point['reason']=='arm_fault':
                failures[point['terminal']['reason']] += 1
            for k,(u,c) in enumerate(zip(point['windows'],point['credit'],strict=True)):
                tick = {key:np.array(val) for key,val in u['ticks'][0].items()}
                f = flight(tick['x'])
                switch = k>0 and l.w.trigger(f)
                tape = (l.stroke(f,tick['ref'],limits,bank) if switch and role=='nearest'
                        else policy.gesture(tick,limits,base,1))
                assert c['eligibility']['program']==1
                n = min(len(tape),len(u['ticks']))
                actual = np.array(point['actions'][u['t']:u['t']+n])
                np.testing.assert_allclose(tape[:n],actual[:,:5],atol=1.e-10,rtol=0)
                controls += n
                rows.append(dict(i=i,j=j,k=k,id=point['card']['id'],trigger=bool(switch),win=c['legal'],
                     flight=f.tolist(),contact=bool(point['placements']['delivered'][k].get('near_contact'))))
    n = sum(r['k']>0 for r in rows)
    assert n+outcomes['opponent_miss']==info['stats']['total']
    assert outcomes['arm_fault']==12
    stats = changes.summarize(changes.records(games))
    from scripts.experimental import tt2082_depth_audit as depth
    receipts = [r for g in games for point in g['points'] for r in depth.receipts(point)]
    assert len(receipts)==n
    bounce = depth.J.A.A.G.stats(receipts)
    families = Counter(r['family'] for r in receipts)
    fallback = Counter(r['family'] for r in receipts if not r['proof'] and r['family']!='regular')
    high = [r for r in receipts if r['optical_height']>1.04]
    high_wins = sum(int(r['paid']) for r in high)
    return games,dict(stats=info['stats'],movement=stats,controls=controls,bounce=bounce,
             families=dict(families),fallback=dict(fallback),high=[high_wins,len(high)],teachers=len(bank['ids']),
             rows=rows,failures=dict(failures),outcomes=dict(outcomes),replies=[n,info['stats']['total']],
             cpu=info['cpu'],trigger=[sum(r['win'] for r in rows if r['trigger']),sum(r['trigger'] for r in rows)])


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt462_streak_match as match,tt1185_switch_audit as changes
    from scripts.experimental import tt2054_live_policy as policy,tt1730_approach_history as opt
    with np.load(policy.BANK) as f,np.load(l.w.m.cap.DATA) as z:
        base,limits = dict(f),z['limits']
    panels,games = {},[]
    for role in l.ROLES:
        g,s = panel(role,opt.flight,match,changes,policy,base,limits)
        panels[role] = s
        games.append(g)
    contrasts = [compare(a,b) for a,b in zip(*games,strict=True)]
    net = sum(int(x['after'])-int(x['before']) for x in contrasts if x is not None)
    a,b = [panels[r]['stats'] for r in l.ROLES]
    advance = bool(net>=2 and b['median']>=a['median'] and b['zeros']<=a['zeros'] and b['total']>=a['total']+3)
    files = [l.ROOT/r/'direct/fixed.json' for r in l.ROLES]+[Path(__file__),policy.BANK,l.w.m.cap.DATA]
    return dict(panels=panels,contrasts=contrasts,net=net,advance=advance,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(l.ROOT/'results.json',d)
    for k,r in d['panels'].items():
        print(k,r['stats'],r['trigger'],r['replies'],r['movement']['multiple'],r['cpu'])
    print(d['net'],d['advance'],d['contrasts'])
