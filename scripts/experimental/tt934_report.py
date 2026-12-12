"""Attribute pre-activation changes to carried skill memory in TT934."""
from . import tt934_early_games as Y
from .tt4_transfer_trial import _read,_write,_hash
from pathlib import Path
G,F,ROLES,ROOT,INDICES,PLAN = Y.G,Y.F,Y.ROLES,Y.ROOT,Y.INDICES,Y.PLAN


def report():
    G.check()
    changes,early,indirect = [],[],[]
    s = [_read(ROOT/f'{role}.json') for role in ROLES]
    for j,i in enumerate(INDICES):
        a,b = [G.path(role,i) for role in ROLES]
        assert [_hash(a),_hash(b)]==[z['files'][j] for z in s]
        g = _read(b)
        v = G.C.A.first(g,_read(a))
        if v:
            if v['offset']<6:
                assert v['offset']==0 and v['matched']
                assert g['start']['lessons']!=_read(a)['start']['lessons']
                routes = [q['points'][v['j']]['credit'][v['k']]['eligibility']['route']
                          for q in (g,_read(a))]
                assert routes[0]['key']==routes[1]['key'] and routes[0]['use']!=routes[1]['use']
                for route in routes:
                    assert route['use']==(route['rate'][1]>route['rate'][0])
                indirect.append(dict(i=i,routes=routes))
            changes.append(v)
        for l,pt in enumerate(g['points']):
            G.check_families(g)
            for k,c in enumerate(pt['credit']):
                if (c['eligibility'] or {}).get('early'):
                    assert F.Z.aperture(pt['windows'][k])==c['eligibility']['early']
                    early.append([i,l,k,c['legal']])
    net = sum(int(v['legal'][0])-int(v['legal'][1]) for v in changes if v['matched'])
    lost = sum(v['j']==v['k']==0 and v['legal']==[False,True] for v in changes)
    a,b = [z['stats'] for z in s]
    c = s[1]['coverage']
    ok = (net>=2 and not lost and b['total']>=a['total']+5 and b['median']>=a['median']
          and c['reply_rate']>=.99 and len(changes)>=3)
    broad = ok and b['median']>=10 and all(c['actual'][k]['touches'] for k in ('high','left','right'))
    print(a,b,net,lost,c['actual'],c['reply_rate'],ok,broad)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),changes=changes,indirect=indirect,auditor=_hash(Path(__file__)),net=net,lost=lost,early=early,
       reports={role:_hash(ROOT/f'{role}.json') for role in ROLES},transfer=bool(ok),advance=bool(broad)))


if __name__=='__main__':
    with Y.context():
        report()
