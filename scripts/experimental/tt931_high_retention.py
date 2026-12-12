"""Test early high transfer on every triggered arrival, including protected wins."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt930_early_high as F,tt895_right_rehearsal as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

Z,S,P,O,V,U = F.Z,F.S,F.P,F.O,F.V,F.U
ROOT = Path('artifacts/tt931_high_retention')
PLAN = ROOT/'protocol.json'
ROLES = ('early','late','rotate','new_only')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(F.ROOT/'summary.json')
    assert s['advance']
    p = _read(F.PLAN)
    files = [Path(m.__file__) for m in (B,B.W.A.roi,U.R.G,F)]
    files += [Path(__file__),F.PLAN,F.ROOT/'summary.json']
    known = {}
    for i,d in enumerate(p['cases']):
        f = F.ROOT/f'case-{i:02}.json.gz'
        assert _hash(f)==s['files'][i]
        files.append(f)
        c = d['case']
        known[(c['origin'],c.get('point',0),c['leg'])] = i
    jobs = []
    for n,group in enumerate(_read(Z.K.PLAN)['groups']):
        for f in group:
            g = _read(Path(f))
            for j,pt in enumerate(g.get('points',[g.get('point')])):
                cases = []
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    if Z.aperture(w)<1.25:
                        continue
                    cases.append(dict(leg=k,t=w['t'],paid=c['legal'],trained=known.pop((f,j,k),None),
                        arrival=B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])))
                if cases:
                    jobs.append(dict(i=len(jobs),n=n,f=f,j=j,id=pt['card']['id'],cases=cases))
    assert not known
    assert sum(c['paid'] for r in jobs for c in r['cases'])==25
    assert {r['id'] for r in jobs}.isdisjoint(c['id'] for c in _read(U.PLAN)['cases'])
    load = {2:0,4:0}
    for job in sorted(jobs,key=lambda a:-cost(a)):
        job['slot'] = min(load,key=load.get)
        load[job['slot']] += cost(job)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],jobs=jobs,roles=ROLES,
        method='All TT924 source games, every TT929 causal energy cue '
        'including ordinary wins and uncoached faults. Carry out TT930 '
        'at +6 vs same field at +10, rotating added drive labels, and '
        'omitting TT904 high lessons. Omit all added movements from query '
        'launch. Clone camera and native state at +6. Check original '
        'prefix, TT930 controls on its seven selected cases, and all '
        'new tapes by reissue. Matched developmental awards only. '
        'Baseline outcomes and earlier TT930 results known.',
        gate='For live extension require early >=4 net saves vs historical '
        'labels, <=2 lost wins, zero lost openings and >=2 more legal shots '
        'than both late and rotation. For earlier knowledge require '
        'strictly more than new_only. No tuning.'))
    print(len(jobs),sum(len(r['cases']) for r in jobs),load,flush=True)


def cost(r):
    return r['cases'][-1]['t']+360*len(r['cases'])


def path(i):
    return ROOT/f'point-{i:02}.json.gz'


def trial(m,pt,c,eye,prev,ref,state,delay):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    sensor = B.clone(eye,wide,rig)
    O.load(a,state)
    move = U.R.G.Slow(m)
    tape = []
    w = pt['windows'][c['leg']]
    for j in range(6,176):
        q = a.joints.copy()
        _,x,_,_,_ = sensor.step(c['t']+j,wide,q)
        if j<=delay:
            assert w['ticks'][j]==dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
        if j<delay:
            u = np.array(pt['actions'][c['t']+j])
        else:
            u = move.command(j,x,q,prev,ref,(stride,lo,hi))
        if j<30:
            tape.append(u.tolist())
        else:
            assert not u.any()
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    offer = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(offer['legal'],j-5,digest)
    return dict(tape=tape,replay=replay,release=move.release)


def point(job,models):
    g = _read(Path(job['f']))
    pt = g.get('points',[g.get('point')])[job['j']]
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = B.W.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    rows = []
    j = 0
    for c in job['cases']:
        while j<c['t']+6:
            prev = a.joints.copy()
            eye.step(j,wide,prev)
            u = np.array(pt['actions'][j])
            end,cap,_ = O.advance(a,u)
            assert not end and not cap
            ref = np.clip(ref+stride*u,lo,hi)
            j += 1
        state = O.save(a)
        records = [trial(m,pt,c,eye,prev,ref,state,delay) for m,delay in zip(models,[6,10,6,6],strict=True)]
        if c['trained'] is not None:
            z = _read(F.ROOT/f"case-{c['trained']:02}.json.gz")
            assert all(records[0][k]==z[k] for k in ('tape','replay','release'))
        O.load(a,state)
        rows.append(dict(case=c,records=records))
    return rows


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    base = V.motor('paired').extra
    prior = V.motor('base')
    examples = list(F.lessons(base,_read(F.PLAN)['cases']))
    for r in p['jobs']:
        if r['slot']!=slot:
            continue
        f = path(r['i'])
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        m,ids = U.augment(base,examples,r['id'],False)
        rotated,check = U.augment(base,examples,r['id'],True)
        new,other = U.augment(prior,examples,r['id'],False)
        assert ids==check==other and r['id'] not in ids
        family = B.W.L.family if r['n']<=2 else V.H.family if r['n']==4 else F.C.G.Z.family
        with (patch.object(P,'family',family),patch.object(S.M.C.core,'draw',P.draw),
              S.C.NEAR.local.partner.enabled([]),P.broadened(a)):
            rows = point(r,[m,m,rotated,new])
        _write(f,dict(protocol=_hash(PLAN),job=r,ids=ids,rows=rows,cpu=process_time()-start))
        print(r['i'],[[z['case']['paid']]+[v['replay']['legal'] for v in z['records']] for z in rows],
              round(process_time()-start,2),flush=True)


def report():
    p = _read(PLAN)
    rows,files,cpu = [],[],0.
    for r in p['jobs']:
        f = path(r['i'])
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['job']==r and r['id'] not in z['ids']
        files.append(_hash(f))
        for c,q in zip(r['cases'],z['rows'],strict=True):
            assert c==q['case']
            assert all(digest_json(v['tape'])==v['replay']['commands'] for v in q['records'])
            rows.append(dict(i=r['i'],**c,legal=[v['replay']['legal'] for v in q['records']]))
        cpu += z['cpu']
    y = np.array([q['legal'] for q in rows],bool)
    base = np.array([q['paid'] for q in rows],bool)
    a,b,c,d = y.sum(axis=0)
    lost = base&~y[:,0]
    opened = sum(k and not r['leg'] for r,k in zip(rows,lost,strict=True))
    ok = a>=base.sum()+4 and lost.sum()<=2 and not opened and a>=max(b,c)+2
    stats = dict(n=len(rows),base=int(base.sum()),legal=y.sum(0).tolist(),loss=int(lost.sum()),
        open=int(opened),advance=bool(ok),prior=bool(a>d))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,files=files,cpu=cpu))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(sys.argv[2]))
