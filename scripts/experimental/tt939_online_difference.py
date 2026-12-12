"""Isolate newly learned selection from timing on every locked divergence."""
from pathlib import Path
import sys
import numpy as np
from . import tt933_label_actions as L
from .tt4_transfer_trial import _read,_write,_hash

E,H = L.E,L.H
ROOT = Path('artifacts/tt939_online_difference')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    files = [Path(__file__),Path(L.__file__),H.PLAN,H.ROOT/'audit-carry.json']
    with H.context():
        for i in range(48):
            files.extend(E.path(role,i) for role in ('carry','locked'))
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,
        method='Post-hoc attribution after seeing a single different '
        'game and matched outcome on TT905. Reconstruct every new '
        'selector lesson preceding it. Cross frozen or updated timing '
        'with frozen, updated, wins-only or faults-only new selector '
        'memory. Test deletion of each contributing game. Require '
        'exact agreement with one of the two native sequences through '
        'active control. No score attribution beyond the changed shot.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    prior = _read(H.PLAN)['start']
    history,results = [],[]
    with H.context(),E.context('carry'):
        m = E.motor('carry')
        for i in range(48):
            g = E.load('carry',i)[1]
            z,b = E.load('locked',i)
            assert g['start']['lessons']==prior['lessons']+[q for _,q in history]
            v = None if z['donor']=='carry' else H.A.first(g,b)
            memory = E.memory('carry',g['start'])
            for j,pt in enumerate(g['points']):
                for k,c in enumerate(pt['credit']):
                    if v and (j,k)==(v['j'],v['k']):
                        pts = (pt,b['points'][j])
                        assert v['matched'] and v['offset']==0
                        key = E.W.key(pt['windows'][k]['ticks'][0]['x'])
                        for q,legal in zip(pts,v['legal'],strict=True):
                            assert E.Q.rally_outcomes(q['events'])[k]['reward']==float(legal)
                        def trial(state,data):
                            pool = prior['lessons']+[q for _,q in data]
                            mem = E.memory('carry',dict(state,lessons=pool))
                            route = mem.choose(key)
                            diff = [L.match(q,k,m,mem) for q in pts]
                            assert diff.count(None)==1
                            idx = diff.index(None)
                            assert route==pts[idx]['credit'][k]['eligibility']['route'] or (
                                route['use']==pts[idx]['credit'][k]['eligibility']['route']['use'])
                            return dict(rate=route['rate'],use=route['use'],diff=diff,
                                        branch=idx,paid=v['legal'][idx])
                        rows = {}
                        for name,state in [('locked',prior),('updated',memory.state())]:
                            rows[name] = {r:trial(state,data) for r,data in [
                                ('none',[]),('all',history),('wins',[q for q in history if q[1][2]]),
                                ('faults',[q for q in history if not q[1][2]])]}
                        assert rows['locked']['none']['branch']==1 and rows['updated']['all']['branch']==0
                        removed = {str(a):trial(memory.state(),[q for q in history if q[0]!=a])
                                   for a in sorted(set(t for t,q in history))}
                        flipped = [int(a) for a,z0 in removed.items() if z0['branch']==1]
                        results.append(dict(v=v,lessons=len(history),wins=sum(q[2] for _,q in history),
                            rows=rows,removed=removed,flipped=flipped))
                        print(v,rows,flipped)
                    r = (c['eligibility'] or {}).get('route')
                    if r:
                        history.append([i,[r['key'],int(r['use']),int(c['legal'])]])
                    memory.update(c['eligibility'],c['legal'])
            assert memory.state()==g['end']
    assert len(results)==1
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results))


if __name__=='__main__':
    globals()[sys.argv[1]]()
