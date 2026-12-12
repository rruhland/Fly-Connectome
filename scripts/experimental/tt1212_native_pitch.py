"""Compare one learned pitch change, a smaller dose and reversal on the original onset."""
from copy import deepcopy
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1211_sequence as L
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

M,R = L.M,L.R
O,S,T = R.O,R.S,R.T
ROOT = Path('artifacts/tt1212_native_pitch')
PLAN = ROOT/'protocol.json'
DOSES = (0.,1.,.5,-1.)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(M.__file__),Path(R.__file__),L.PLAN,M.PLAN,M.POLICY,
             M.ROOT/'summary.json',R.PLAN,R.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        doses=DOSES,method='Keep the original onset throughout. Use the same TT1210 '
        'public fast-deep cue at .32 m during the 14-frame history. At +8 the '
        'fixed teacher reference may transfer one drive correction. On every '
        'activation issue zero, full, half and reversed from the same incoming '
        'state, recomputing camera, actuator and +10 response feedback. Hold '
        'after expiry. Require the original command sequence during the stroke, '
        'incoming receipt and original legal or failed label to match. All '
        'unchanged shots retain their original result. TT1187 is a transfer '
        'check with shared opening assignments and a different reply partner.',
        gate='Require >=3 net TT1189 saves with no original loss for the full '
        'dose, greater than reverse, >=2 net on half dose and a positive '
        'TT1187 result. Otherwise stop without larger trial.'))


class Select(M.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            self.fast_deep = any(R.trigger(u['x'],.32) for u in self.m.pre)
        if self.fast_deep:
            return super().step(j,x,q,prev,ref,limits)
        return T.Select.step(self,j,x,q,prev,ref,limits)


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def start(m,w,pt,mem):
    m.pre = w['pre']
    move = Select(m,mem)
    prev = np.array(w['pre'][-1]['q'])
    for j,v in enumerate(w['ticks'][:8]):
        q = np.array(v['q'])
        u = move.step(j,v['x'],q,prev,np.array(v['ref']),m.limits)
        assert u.tolist()==pt['actions'][w['t']+j]
        prev = q
    return move,prev


def branch(a,m,state,pt,r,mem,dose,change):
    w = pt['windows'][r['k']]
    wide,rig,stride,lo,hi = S.M.WORLD[0][1]
    saved,vision,cam,ref,pre = state
    O.load(a,saved)
    eye = O.A.roi.observer(rig,a.control_dt,False,wide)
    eye.base = deepcopy(vision,{id(rig):rig})
    eye.camera.prior = deepcopy(cam)
    m.dose = dose
    move,prev = start(m,w,pt,mem)
    active = True
    tape,observed = [],[]
    for j in range(8,170):
        q = a.joints.copy()
        if active:
            _,x,_,_,_ = eye.step(w['t']+j,wide,q)
            packet = dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
            if j==8:
                assert packet==w['ticks'][8]
            if x is not None and x[4]>.85:
                active = False
            u = move.step(j,x,q,prev,ref,m.limits) if active else np.zeros(6)
            if j==8:
                np.testing.assert_array_equal(move.change,change)
            if not dose and j<len(w['ticks']):
                assert u.tolist()==pt['actions'][w['t']+j]
            observed.append(packet)
        else:
            u = np.zeros(6)
        tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        prev = q
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    k = r['k']
    offers = O.rally_outcomes(a.events)
    assert len(offers)==k+1 and offers[-1]['reward'] is not None
    d = a.point_placements()['delivered'][k]
    arrival = O.A.receipts.arrival(a.events,d)
    assert arrival==O.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
    h = d['near_contact']
    event = next((e for e in a.events if e['step']>=w['t']+8 and
                  e['kind']=='separation' and e.get('collider')=='learner_racket'),None)
    legal = offers[-1]['legal']
    assert dose or legal==r['paid']
    return dict(dose=dose,legal=legal,contact=None if not h else h['step']-w['t'],
                exit=None if not event else event['velocity'],
                events=digest_json(a.events),tape=tape,observed=observed)


def run():
    cfg = _read(PLAN)
    for f in (PLAN,R.PLAN):
        assert all(_hash(Path(f))==h for f,h in _read(f)['pins'].items())
    S.C.worker([2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    m.pitch = _read(M.POLICY)
    for i,r in enumerate(_read(R.PLAN)['rows']):
        if r['offsets'][2]==0 or path(i).exists():
            continue
        begin = process_time()
        g = _read(Path(r['path']))
        pt = g['points'][r['j']]
        w = pt['windows'][r['k']]
        mem = T.Memory('carry',g['start'])
        for earlier in g['points'][:r['j']]:
            for c in earlier['credit']:
                mem.update(c['eligibility'],c['legal'])
        for c in pt['credit'][:r['k']]:
            mem.update(c['eligibility'],c['legal'])
        assert digest_json(mem.state())==w['memory']
        partner = R.B.S if r['panel']==1189 else R.N.S
        with T.course(a),partner.enabled(a),S.C.NEAR.local.partner.enabled([]):
            m.dose = 0.
            move,prev = start(m,w,pt,mem)
            v = w['ticks'][8]
            u = move.step(8,v['x'],np.array(v['q']),prev,np.array(v['ref']),m.limits)
            assert u.tolist()==pt['actions'][w['t']+8]
            results,change = [],None
            if move.change is not None:
                state = R.setup(a,pt,w,8)
                change = move.change.tolist()
                results = [branch(a,m,state,pt,r,mem,dose,move.change) for dose in DOSES]
        s = dict(protocol=_hash(PLAN),row=i,results=results,change=change,note=move.note,cpu=process_time()-begin)
        _write(path(i),s)
        print(i,r['paid'],move.note,[z['legal'] for z in results],round(s['cpu'],2),flush=True)
    report()


def report():
    files,records,cpu,active = {},[],0.,[]
    rows = _read(R.PLAN)['rows']
    for i,r in enumerate(rows):
        y = [r['paid']]*4
        if r['offsets'][2]:
            z = _read(path(i))
            assert z['protocol']==_hash(PLAN) and z['row']==i
            files[path(i).name] = _hash(path(i))
            cpu += z['cpu']
            if z['change'] is not None:
                active.append(i)
                y = [q['legal'] for q in z['results']]
                assert y[0]==r['paid']
        records.append(y)
    reports = []
    for panel in (1189,1187):
        y = np.array([a for a,r in zip(records,rows) if r['panel']==panel])
        v = dict(panel=panel,legal=y.sum(0).tolist(),gains=(y&~y[:,:1]).sum(0).tolist(),
                 losses=(~y&y[:,:1]).sum(0).tolist())
        print(v)
        reports.append(v)
    x,y = reports
    ok = (x['legal'][1]-x['legal'][0]>=3 and x['losses'][1]==0 and
          x['legal'][1]>x['legal'][3] and x['legal'][2]-x['legal'][0]>=2 and y['legal'][1]>y['legal'][0])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,records=records,active=active,
                                   reports=reports,cpu=cpu,advance=ok))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
