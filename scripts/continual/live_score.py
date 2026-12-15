"""CL048. Recount streamed events, recovery and observed transitions."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from .live_stand import ROOT,ROLES,SOURCE,DELTA
from .payload import digest
from scripts.experimental.tt4_transfer_trial import _read,_write


def geometry():
    views = [_read(ROOT/role/'direct/geometry.json') for role in ROLES]
    a,b,c = views
    assert b==c and b['support']==['cl026_support']
    assert a['streams']==b['streams']==['left','right']
    for key in ('base','pivot','paddle'):
        np.testing.assert_allclose(np.subtract(b[key],a[key]),DELTA,atol=1e-10)
    for key,old in a['cameras'].items():
        new = b['cameras'][key]
        assert old['parent']==new['parent']
        np.testing.assert_allclose(new['axis'],old['axis'],atol=1e-10)
        np.testing.assert_allclose(np.subtract(new['pos'],old['pos']),
            DELTA if key=='tt19_wrist' else np.zeros(3),atol=1e-10)
    return True


def first(g):
    return next(p for p in g['points'] if p['offers'])


def check_opening(ref,g):
    a,b = first(ref),first(g)
    assert a['card']==b['card'] and a['shot']==b['shot']
    u,v = [p['placements']['delivered'][0] for p in (a,b)]
    assert all(u.get(k)==v.get(k) for k in ('far_contact','near_bounce','receive_line'))
    w,z = a['windows'][0],b['windows'][0]
    return dict(same_onset=w['t']==z['t'],same_camera=w['ticks'][0]['x']==z['ticks'][0]['x'],
                same_commands=a['actions'][:w['t']+1]==b['actions'][:z['t']+1],
                same_award=bool(u['near_landed'])==bool(v['near_landed']))


def panel(role):
    from scripts.experimental import tt462_streak_match as match,tt1185_switch_audit as changes
    from scripts.experimental import tt2082_depth_audit as depth
    folder = ROOT/role/'direct'
    src = _read(SOURCE)
    plan = _read(folder/'protocol.json')
    assert all(plan[k]==src[k] for k in ('start','deck','fixed'))
    assert all(digest(k)==v for k,v in plan['pins'].items())
    h = digest(folder/'protocol.json')
    results = _read(folder/'fixed.json')
    pilot = _read(folder/'pilot.json')
    assert pilot['files']==results['files'][:4] and len(results['files'])==12
    games,openings,rows = [],[],[]
    outcomes,collisions = Counter(),Counter()
    state = plan['start']
    for i,filehash in enumerate(results['files']):
        file = folder/f'fixed-{i:02}.json.gz'
        assert digest(file)==filehash
        g = _read(file)
        assert g['start']==state and g['protocol']==h and g['complete']
        assert match.verify_stream(g,plan['deck'],i)==results['stats']['scores'][i]
        if role=='all':
            assert g['end']==state
        state = g['end']
        games.append(g)
        openings.append(check_opening(_read(SOURCE.parent/file.name),g))
        for j,p in enumerate(g['points']):
            outcomes[p['reason']] += 1
            collisions.update(e['collider'] for e in p['events'] if e['kind']=='fixture_contact')
            assert len(p['windows'])==len(p['credit'])==p['offers']
            delivered = p['placements']['delivered']
            extra = list(depth.receipts(p))
            for k,(w,c,d) in enumerate(zip(p['windows'],p['credit'],delivered,strict=True)):
                t = w['ticks'][0]
                assert t['x'] is not None
                q = np.array(t['q'][:5])
                e = c['eligibility'] or {}
                assert e.get('program',0)==int(k>0 or role=='all')
                r = extra[k-1] if k else {}
                rows.append(dict(i=i,j=j,k=k,id=p['card']['id'],win=c['legal'],
                    t=w['t'],since_far=w['t']-d['far_contact']['step'],
                    lead=d['near_bounce']['step']-w['t'],contact=bool(d.get('near_contact')),
                    fault=None if c['legal'] else p['terminal']['reason'],
                    q_start=float(np.linalg.norm(q-p['windows'][0]['ticks'][0]['q'][:5])),
                    lag=float(np.linalg.norm(q-t['ref'][:5])),
                    program=e.get('program',0),arrival=r))
    stats = changes.summarize(changes.records(games))
    earned = [r for r in rows if r['k']]
    assert len(earned)+outcomes['opponent_miss']==results['stats']['total']
    assert len(rows)==len(games)+results['stats']['total']
    def counts(subset):
        return [sum(r['win'] for r in subset),len(subset)]
    def group(subset):
        return dict(success=counts(subset),hits=counts([r for r in subset if r['contact']]),
                    since_far=changes.quant(r['since_far'] for r in subset),
                    lead=changes.quant(r['lead'] for r in subset),
                    pose=changes.quant(r['q_start'] for r in subset),
                    lag=changes.quant(r['lag'] for r in subset))
    total = results['stats']['total']
    pilots = [r for r in rows if r['i']<4]
    return dict(stats=results['stats'],outcomes=dict(outcomes),collisions=dict(collisions),
                pilot=[counts([r for r in pilots if bool(r['k'])==b]) for b in [False,True]],
                responses=[len(earned),total],longest_within_point=max(r['k']+int(r['win']) for r in rows),
                openings={key:sum(r[key] for r in openings) for key in openings[0]},
                groups={label:group([r for r in earned if fn(r)]) for label,fn in [
                  ('low',lambda r:r['arrival']['optical_height']<=1.04),
                  ('high',lambda r:r['arrival']['optical_height']>1.04),
                  ('win',lambda r:r['win']),('fault',lambda r:not r['win']),
                  ('multiple_bounce',lambda r:r['arrival']['multiple'])]},
                movement=stats,rows=rows,cpu=results['cpu'])


def decision(panels):
    def eligible(r):
        return r['pilot'][0][0]>=3 and r['pilot'][1][0]>=2
    assert any(eligible(panels[k]) for k in ROLES[1:])
    ctrl = panels['clamp']['stats']
    return {k:bool(v['stats']['zeros']<=ctrl['zeros'] and v['stats']['total']>=ctrl['total']+3
                   and v['longest_within_point']>=3) for k,v in panels.items() if k!='clamp'}


def report():
    sys.setrecursionlimit(5000)
    assert geometry()
    roles = {k:panel(k) for k in ROLES}
    files = [ROOT/k/'direct'/fname for k in ROLES for fname in ('geometry.json','fixed.json','pilot.json')]
    files.append(Path(__file__).resolve().relative_to(Path.cwd()))
    return dict(roles=roles,advance=decision(roles),pins={str(p):digest(p) for p in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['advance'])
    for k,v in d['roles'].items():
        print(k,{a:b for a,b in v.items() if a not in ('movement','rows')})
