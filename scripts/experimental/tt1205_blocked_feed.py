"""Re-adjudicate instant obstruction without rewriting native point records."""
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path
import sys
from . import tt1204_fresh_witness as R
from .tt4_transfer_trial import _hash,_read,_write

T = R.T
G = T.G
ROOT = Path('artifacts/tt1205_blocked_feed')
PLAN = ROOT/'protocol.json'


def blocked(pt):
    if pt['reason']!='arm_fault' or not pt['placements']['delivered']:
        return False
    end = pt['terminal']
    d = pt['placements']['delivered'][-1]
    offer = d['near_bounce']
    if (not offer or d['near_contact'] or end.get('reason')!='fixture_contact'
            or end.get('winner')!=-1 or offer['kind']!='legal_return'
            or offer['side']!=-1 or offer['time']!=end['time']):
        return False
    return any(e['kind']=='fixture_contact' and e['time']==end['time']
               and e['collider']=='tt29_clamp_top_plate' for e in pt['events'])


def adjudicate(pt,count):
    counter = G.S.match.PointCounter(count)
    counter.observe(pt['events'])
    assert all(pt[k]==v for k,v in counter.finish().items())
    if blocked(pt):
        assert not pt['credit'][-1]['legal']
        return 'blocked'
    return pt['reason']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',Path(R.__file__)]
    for role in T.ROLES:
        files.extend([T.ROOT/f'{role}.json',R.ROOT/f'{role}.json'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Retrospective TT1203 correction. Repeat all prior starts live. '
        'If the opponent legal bounce and point-ending clamp collision are '
        'simultaneous with no intervening near contact, keep all earned '
        'points, withhold the final fault update, use next assigned serve. '
        'Do not change native records. Check original commands to first block '
        'and reissue every corrected game. Added has no blocks.'))


def path(i):
    return ROOT/f'prior-{i:02}.json.gz'


def run(slot):
    p = _read(T.PLAN)
    G.S.C.worker([int(slot)])
    a = G.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.T.motor('prior')
    mem = T.T.Memory('carry',p['start'])
    old = _read(T.ROOT/'prior.json')
    changed = False
    with patch.object(G,'Memory',T.T.Memory),T.N.course(a):
        for i,h in enumerate(old['files']):
            f = T.ROOT/f'prior-{i:02}.json.gz'
            assert _hash(f)==h
            g = dict(start=deepcopy(mem.state()),protocol=_hash(PLAN),index=i,returns=0,
                     points=[],rulings=[],complete=False)
            while not g['complete']:
                j = len(g['points'])
                card,shot = G.S.match.serve(p['deck'],i,j)
                start = deepcopy(mem.state())
                pt = G.E.J.F.X.T.point(card,shot,j,g['returns'],m,mem)
                raw = dict(points=[pt])
                T.N.S.check_game(raw)
                clone,_ = G.E.verify(raw,m,T.T.Memory('carry',start),True)
                assert clone.state()==mem.state()
                if not changed:
                    src = _read(f)['points'][j]
                    assert all(pt[k]==src[k] for k in ('events','actions','credit'))
                ruling = adjudicate(pt,g['returns'])
                if ruling=='blocked':
                    mem = T.T.Memory('carry',start)
                    for c in pt['credit'][:-1]:
                        mem.update(c['eligibility'],c['legal'])
                    changed = True
                g['points'].append(pt)
                g['rulings'].append(ruling)
                g.update(returns=pt['closing_count'],complete=ruling=='arm_fault')
            g['end'] = mem.state()
            G.E.write(path(i),g)
            print(i,g['returns'],g['rulings'],flush=True)


def verify():
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    p = _read(T.PLAN)
    mem = T.T.Memory('carry',p['start'])
    scores,records,changes = [],[],[]
    added = _read(T.ROOT/'added.json')
    with (G.S.C.speed.fast_court(),R.W.W.court(ready) as (a,_),T.N.course(a),
          G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for i,h in enumerate(added['files']):
            g = _read(path(i))
            f = T.ROOT/f'added-{i:02}.json.gz'
            assert _hash(f)==h
            other = _read(f)
            assert T.N.opening(g)==T.N.opening(other) and not any(map(blocked,other['points']))
            assert g['protocol']==_hash(PLAN) and g['start']==mem.state()
            count = 0
            for j,pt in enumerate(g['points']):
                card,shot = G.S.match.serve(p['deck'],i,j)
                assert (card,shot)==(pt['card'],pt['shot'])
                item = R.W.replay(a,pt,count)
                ruling = adjudicate(pt,count)
                assert ruling==g['rulings'][j]
                assert (ruling=='arm_fault')==(j==len(g['points'])-1)
                for c in pt['credit'][:len(pt['credit'])-int(ruling=='blocked')]:
                    mem.update(c['eligibility'],c['legal'])
                count = item['count']['closing']
                records.append(dict(i=i,j=j,digest=_hash(path(i)),ruling=ruling,**item))
            assert g['complete'] and count==g['returns'] and mem.state()==g['end']
            scores.append(count)
            diff = T.T.first(i,(g,other))
            if diff is not None:
                changes.append(diff)
    result = dict(protocol=_hash(PLAN),scores=scores,changes=changes,records=records,
                  steps=sum(r['steps'] for r in records),contacts=sum(r['contacts'] for r in records))
    _write(ROOT/'summary.json',result)
    print(scores,sum(scores),result['steps'],result['contacts'],changes)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
