"""Decompose TT934 lateral failures into choice and available movements."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt934_early_games as Y,tt927_left_exact as A
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

R,G = A.R,Y.G
S,O,B,P = R.S,R.O,R.B,R.P
ROOT = Path('artifacts/tt936_lateral_options')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(Y.PLAN)
    files = [Path(q.__file__) for q in (Y,A,R,B,G,O)]
    files += [Path(__file__),Y.PLAN,Y.ROOT/'summary.json',Y.ROOT/'early.json']
    jobs = []
    with Y.context():
        for i,h in zip(Y.INDICES,_read(Y.ROOT/'early.json')['files'],strict=True):
            f = G.path('early',i)
            assert _hash(f)==h
            files.append(f)
            g = _read(f)
            mem = G.Memory('carry',g['start'])
            for j,pt in enumerate(g['points']):
                cases = []
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    e = c['eligibility']
                    assert digest_json(mem.state())==w['memory']
                    key = 'route' if e.get('route') else 'right' if e.get('right') else None
                    if key:
                        assert Y.F.Z.aperture(w)<1.25
                        cases.append(dict(parent=i,leg=k,t=w['t'],paid=c['legal'],key=key,use=e[key]['use'],
                            arrival=B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])))
                    mem.update(e,c['legal'])
                if cases:
                    jobs.append(dict(f=str(f),i=i,j=j,cases=cases))
            assert mem.state()==g['end']
    assert sum(len(r['cases']) for r in jobs)==21
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,
        method='Every left and right TT934 early movement decision '
        'which was not interrupted by the high motion. Force both '
        'choices at the original public cue. Clone the camera. Keep '
        'timing fit and sensor feedback, reissue both native controls '
        'to award. Match factual controls and selection. Exclude any '
        'post-action unequal bounce as TT927. Score matched results by '
        'side, including gains lost by switching on prior wins. '
        'No roster or online evaluation credit.',
        gate='If at least four of seven recorded failures can be '
        'fixed by movement choice, evaluate a new selector from prior '
        'practice only. Otherwise prioritize new movement production. '
        'No choice from observed future information.'))


def path(i,j):
    return ROOT/f'pair-{i:02}-{j:02}.json.gz'


def trial(m,pt,c,eye,prev,ref,state,memory,special):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    w = pt['windows'][c['leg']]
    sensor = B.clone(eye,wide,rig)
    O.load(a,state)
    mem = G.Memory('carry',memory)
    name = 'choose' if c['key']=='route' else 'choose_right'
    original = getattr(mem,name)
    setattr(mem,name,lambda key: dict(original(key),use=special))
    move = G.Select(m,mem)
    tape = []
    active = True
    for j in range(170):
        q = a.joints.copy()
        _,x,_,_,_ = sensor.step(c['t']+j,wide,q)
        if j==0:
            assert w['ticks'][0]==dict(x=x.tolist(),q=q.tolist(),ref=ref.tolist())
        if x is not None and x[4]>.85:
            active = False
        if active:
            u = move.step(j,x,q,prev,ref,(stride,lo,hi))
            tape.append(u.tolist())
        else:
            u = np.zeros(6)
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    assert move.choice[c['key']]['use']==special
    o = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    d = a.point_placements()['delivered'][c['leg']]
    h = B.W.A.receipts.arrival(a.events,d)
    diff = {}
    if h!=c['arrival']:
        assert special!=c['use']
        src = pt['placements']['delivered'][c['leg']]
        assert digest_json(src['far_contact'])==digest_json(d['far_contact'])
        assert B.W.A.receipts.arrival(a.events,src)==c['arrival']
        x,y = src['near_bounce'],d['near_bounce']
        assert x['step']>c['t']
        diff = {k:float(np.max(np.abs(np.subtract(x[k],y[k])))) for k in x if digest_json(x[k])!=digest_json(y[k])}
        assert diff and set(diff)<=set(('spin','velocity','ball','location'))
    replay = O.branch(dict(c,arrival=h),state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(o['legal'],j+1,digest)
    return dict(tape=tape,choice=move.choice,replay=replay,arrival=h,diff=diff)


def point(m,job):
    g = _read(Path(job['f']))
    pt = g['points'][job['j']]
    mem = G.Memory('carry',g['start'])
    for old in g['points'][:job['j']]:
        for c in old['credit']:
            mem.update(c['eligibility'],c['legal'])
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = B.W.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    rows = []
    j = cursor = 0
    for c in job['cases']:
        k = c['leg']
        while cursor<k:
            credit = pt['credit'][cursor]
            mem.update(credit['eligibility'],credit['legal'])
            cursor += 1
        assert digest_json(mem.state())==pt['windows'][k]['memory']
        while j<c['t']:
            prev = a.joints.copy()
            eye.step(j,wide,prev)
            u = np.array(pt['actions'][j])
            end,cap,_ = O.advance(a,u)
            assert not end and not cap
            ref = np.clip(ref+stride*u,lo,hi)
            j += 1
        state = O.save(a)
        records = [trial(m,pt,c,eye,prev,ref,state,mem.state(),wing) for wing in (False,True)]
        O.load(a,state)
        base = records[int(c['use'])]
        assert base['choice']==pt['credit'][k]['eligibility'] and base['replay']['legal']==c['paid']
        assert base['tape']==pt['actions'][j:j+len(base['tape'])]
        rows.append(dict(case=c,records=records))
    return rows


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    S.C.worker([3])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = G.motor('combined')
    data,files,cpu = [],[],0.
    with G.context(a),S.C.NEAR.local.partner.enabled([]):
        for job in p['jobs']:
            f = path(job['i'],job['j'])
            if not f.exists():
                t = process_time()
                rows = point(m,job)
                _write(f,dict(protocol=_hash(PLAN),job=job,rows=rows,cpu=process_time()-t))
            z = _read(f)
            assert z['job']==job and z['protocol']==_hash(PLAN)
            for c,r in zip(job['cases'],z['rows'],strict=True):
                assert c==r['case']
                assert all(v['replay']['commands']==digest_json(v['tape']) for v in r['records'])
                data.append(dict(c,legal=[v['replay']['legal'] for v in r['records']],
                    matched=all(v['arrival']==c['arrival'] for v in r['records'])))
            files.append(_hash(f))
            cpu += z['cpu']
            print(job['i'],len(data),round(cpu,1),flush=True)
    results = {}
    for key in ('route','right'):
        rows = [r for r in data if r['matched'] and r['key']==key]
        results[key] = dict(n=len(rows),paid=sum(r['paid'] for r in rows),
            ordinary=sum(r['legal'][0] for r in rows),special=sum(r['legal'][1] for r in rows),
            capacity=sum(any(r['legal']) for r in rows))
    ok = sum(v['capacity']-v['paid'] for v in results.values())>=4
    print(results,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,rows=data,stats=results,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
