"""Separate a memory effect from an exit-control effect on TT1502 openings."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1502_spinning_transfer as L, tt1246_joint_transfer as N
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1535_opening_probe')
PLAN = ROOT/'protocol.json'
R, T = N.R, N.R.T
OLD = ROOT.parent/'tt905_confirmation/carry-47.json.gz'
BASE = T.ROOT/'prior-23.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [OLD, BASE, L.PLAN, Path(__file__),T.E.MODEL]
    files.extend(Path(mod.__file__) for mod in (R,R.O,N,L,T,T.E,L.O.S))
    for role in ('prior','fixed'):
        f = L.ROOT/f'{role}.json'
        files.append(f)
        for i,h in enumerate(_read(f)['files']):
            g = L.ROOT/f'{role}-{i:02}.json.gz'
            assert _hash(g)==h
            files.append(g)
    assert _read(BASE)['end']==_read(L.PLAN)['start']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='First actual opening in every TT1502 prior game. Compare fixed and prior '
        'receipts. Replay ordinary controller on the full archived window with actual '
        'memory, frozen TT994 endpoint or TT905 shared memory fields over that endpoint. '
        'Under identical signed commands infer identical outcome. Use live native reruns '
        'for changed actions. Separately enable TT1001 when offered regardless of novelty, '
        'and reverse its coefficients. Verify each changed tape natively from the same '
        'arrival. No selection on outcomes. Historical diagnosis after inspecting both losses.',
        gate='Attribute a loss to carry only if swapping memory rescues it. For the direct '
        'correction require a rescue without loss and better than reversal. No deployment.'))


def opening(g):
    j = next(i for i,p in enumerate(g['points']) if p['windows'])
    assert all(not p['credit'] for p in g['points'][:j])
    return g['points'][j]


def inspect(m,mem,w):
    m.pre = w['pre']
    move = T.Select(m,mem)
    prev = np.asarray(m.pre[-1]['q'])
    tape = []
    for j,t in enumerate(w['ticks']):
        q = np.asarray(t['q'])
        x = None if t['x'] is None else np.asarray(t['x'])
        u = move.step(j,x,q,prev,np.asarray(t['ref']),m.limits)
        tape.append(u.tolist())
        prev = q
    return tape,move.choice


def detail(events):
    contact = next(e for e in events if e['kind']=='contact' and e['side']==1)
    sep = next(e for e in events if e.get('collider')=='learner_racket')
    offset = np.subtract(contact['location'],contact['racket'])
    return dict(step=contact['step'],offset_mm=(offset*1000).tolist(),
                radius_mm=float(1000*np.linalg.norm(offset)),exit=sep['velocity'],
                net=any(e['kind']=='net' and e['step']>sep['step'] for e in events))


def trial(a,m,i,base,earlier):
    prior,fixed = [_read(L.ROOT/f'{name}-{i:02}.json.gz') for name in ('prior','fixed')]
    p,b = map(opening,(prior,fixed))
    w = p['windows'][0]
    j = w['t']
    stop = j+len(w['ticks'])
    assert p['shot']==b['shot'] and p['actions'][:stop]==b['actions'][:stop]
    assert b['credit'][0]['legal']==p['credit'][0]['legal']
    c = dict(leg=0,paid=p['credit'][0]['legal'],
             arrival=R.O.A.receipts.arrival(p['events'],p['placements']['delivered'][0]))
    old = p['actions'][j:stop]
    state = None
    def branch(mem):
        nonlocal state
        if state is None:
            state = R.setup(a,p,w,0)
            assert state[-1]==w['pre']
            ref = R.O.branch(c,state[0],np.array(p['actions'][j:j+170]))
            assert ref['legal']==c['paid']
        z = N.trial(a,m,state,p,c,mem,np.zeros(6),1)
        assert z['replay']['commands']==R.digest_json(z['tape'])
        return dict(replay=z['replay'],body=detail(a.events) if z['replay']['hit'] else None)
    outcomes = []
    for k,s in enumerate((prior['start'],base,earlier)):
        mem = T.Memory('carry',s)
        tape,note = inspect(m,mem,w)
        if not k:
            assert old==tape and R.digest_json(mem.state())==w['memory']
        delta = next((j for j,(u,v) in enumerate(zip(old,tape)) if u!=v),None)
        z = None if delta is None else branch(mem)
        outcomes.append(dict(first=delta,clock=note['clock'],branch=z,
                        paid=c['paid'] if z is None else z['replay']['legal']))
    e = p['credit'][0]['eligibility']
    offered = e['reflex']['offered']
    original = T.E.target
    for sign in (1,-1):
        z = None
        if offered:
            def signed(*args):
                u,note = original(*args)
                return sign*u,note
            with patch.multiple(m,mode='unusual',distance=lambda _:2.),patch.object(T.E,'target',signed):
                z = branch(T.Memory('carry',prior['start']))
        outcomes.append(dict(sign=sign,branch=z,paid=c['paid'] if z is None else z['replay']['legal']))
    return dict(slot=i,assigned=prior['points'][0]['card']['id'],actual=p['card']['id'],
                initial=prior['points'][0]['reason'],point=p['point_index'],onset=w['ticks'][0]['x'],
                body=detail(p['events'][:next((k for k,v in enumerate(p['events'])
                    if v['kind']=='legal_return' and v['side']==1 and v['step']>j),len(p['events']))]),
                action=e['action'],miss=e['miss'],ratio=e['reflex']['ratio'],offered=offered,
                outcomes=outcomes)


def stats(rows):
    y = np.array([[v['paid'] for v in r['outcomes']] for r in rows])
    return dict(legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
                lost=(~y&y[:,:1]).sum(0).tolist(),offers=sum(r['offered'] for r in rows),
                changed=[sum(r['outcomes'][k]['first'] is not None for r in rows) for k in range(3)])


def run(slot):
    start = process_time()
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    R.S.C.worker([int(slot)])
    a = R.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    base = _read(BASE)['end']
    earlier = dict(base,**_read(OLD)['end'])
    rows = []
    with T.course(a),L.O.S.enabled(a),R.S.C.NEAR.local.partner.enabled([]):
        for i in range(12):
            f = ROOT/f'case-{i:02}.json'
            if not f.exists():
                t = process_time()
                row = trial(a,m,i,base,earlier)
                _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-t,row=row))
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            rows.append(z['row'])
            print(i,stats(rows),round(process_time()-start,2),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats(rows),
        files=[_hash(ROOT/f'case-{i:02}.json') for i in range(12)],cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
