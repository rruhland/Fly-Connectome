"""CL1461. Compare two bounce grading conventions on unchanged saved motion."""
from contextlib import closing
from hashlib import sha256
from itertools import takewhile
import re
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

ROOT = Path('artifacts/cl1461_flight_credit')
OLD = ROOT.parent/'cl598_side_transfer'
NEW = ROOT.parent/'cl1439_spin_ambiguity'
ROLES = ('half','static','empty','success','aligned')


def credit(hits):
    def streak(predicate):
        return len(list(takewhile(predicate,hits[1:])))
    return dict(touch=len(hits)>1,
                rise=streak(lambda x:x['rise']>=.045),
                power=streak(lambda x:x['rise']>=.045 and x['lift']>.05),
                disk=streak(lambda x:x['radius']<=.076 and x['rise']>=.045 and x['lift']>.05),
                active=sum(x['rise']>=.045 and x['lift']>.05 for x in hits[1:]))


def plane(p,n,c,last_n,last_c,dt):
    gap = (p-c)@n
    return float(((p-last_c)@last_n-gap)/dt),float(np.linalg.norm(p-c-gap*n))


def limits(actions,stride):
    step = np.asarray(actions)[:,:5]*stride[:5]*4096/(2*np.pi)
    assert np.max(abs(step[1::2]))<1e-9
    np.testing.assert_allclose(step[1:],np.rint(step[1:]),rtol=0,atol=1e-8)
    counts = np.rint(step[1:]).astype(int)
    peak = int(abs(counts.cumsum(0)).max())
    breach = np.flatnonzero((abs(counts.cumsum(0))>34).any(1))
    return dict(peak=peak,step=int(abs(counts).max()),first_breach=int(breach[0]+1) if breach.size else None)


def reissue(w,d,spin=0):
    from scripts.experimental.tt1060_bounce_world import CENTER
    tape = d['record']['tape']
    a = w.arena
    def release():
        a.ball[:] = CENTER+d['release'][0]
        a.velocity[:] = d['release'][1]
        a.data.qvel[a._ball_dof+3] = spin
    with patch.object(a,'_opening',release):
        w.reset(tape['seed'])
    np.testing.assert_array_equal(a.spin,[spin,0,0])
    blade = a._racket_ids[1]
    dt = a.model.opt.timestep
    hits = []
    normal = center = None
    original = a._contacts
    def observe(incoming):
        nonlocal normal,center
        size = len(a.events)
        original(incoming)
        n = a.data.geom_xmat[blade].reshape(3,3)[:,2].copy()
        if n[2]<0:
            n = -n
        c = a.data.geom_xpos[blade].copy()
        for event in a.events[size:]:
            if event['kind']=='contact':
                p = np.array(event['impact'])
                v,r = plane(p,n,c,normal,center,dt)
                hits.append(dict(lift=v,radius=r,rise=0.,height=float(p[2]),time=event['time']))
        if hits:
            h = hits[-1]
            h['rise'] = max(h['rise'],float(a.ball[2]-h['height']))
        normal,center = n,c
    with patch.object(a,'_contacts',observe):
        for u in tape['actions']:
            if w.step(u):
                break
    recorded = w.record()
    result = dict(spin=spin,hits=hits,**credit(hits))
    if not spin:
        assert recorded['events']==tape['events']
        assert recorded['ticks']==tape['ticks'] and recorded['time']==tape['time']
        proof = d['record']['proof']['impacts']
        for x,y in zip(hits,proof,strict=True):
            assert x['time']==y['start']
            if 'rise' in y:
                assert abs(x['rise']-y['rise'])<1e-9
        result.update(old=d['record']['stats']['credited'],
                      **limits(tape['actions'],w.limits[0]))
    return result


def build(d):
    from scripts.experimental import tt19_so101 as body,tt1064_clear_grasp as neck
    from scripts.experimental.tt1060_bounce_world import BounceWorld
    with (patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(d['twist'])),
          neck.longer_neck()):
        return BounceWorld(physics=d['condition'][0])


def load(path,requested):
    assert sha256(path.read_bytes()).hexdigest()==requested[str(path)]
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())


def stats(rows):
    return {k:sum(x[k] for x in rows) for k in ('touch','rise','power','disk','active')}


KIN = Path('scripts/continual/action_identity.cjs')


def pose(q,twist,coef):
    a,s,e,w,r = q
    r += np.deg2rad(twist)
    c,h = np.cos,np.sin
    k = np.array([0.,0.,1.])
    l = np.array([c(a),-h(a),0.])
    v = np.array([h(a),c(a),0.])
    basis = [[1,0,0],[0,1,0],k,l,v]
    for t in (-s,-s-e,-s-e-w):
        up = -v*h(t)+k*c(t)
        basis.extend([v*c(t)+k*h(t),up])
    basis.extend([l*c(r)+up*h(r),-l*h(r)+up*c(r)])
    return coef.T@np.array(basis)


def recorded(d,coef):
    record = d['record']
    tape = record['tape']
    history = record['history']
    assert tape['events'][0]['spin']==[0.,0.,0.]
    contacts = [e for e in tape['events'] if e['kind']=='contact']
    hits = []
    for e,y in zip(contacts,record['proof']['impacts'],strict=True):
        assert e['time']==y['start']
        # Contact event time is the end of a 480 Hz solve. Its pose is at the beginning.
        t = (round(e['time']*480)-1)//8
        assert 0<t<len(history)
        p = np.array(e['impact'])
        n = np.array(e['normal'])
        off = p-e['center']
        radius = float(np.linalg.norm(off-n*(off@n)))
        def speed(i):
            a,b = pose(history[i-1][1],d['twist'],coef)
            c,f = pose(history[i][1],d['twist'],coef)
            return plane(p,f,c,b,a,1/60)[0]
        before = speed(t)
        around = speed(t+1) if t+1<len(history) else None
        hits.append(dict(lift=before,radius=radius,rise=y.get('rise',0.),around=around,
                         ratio=y['launch_vz']/(-y['incoming']) if 'launch_vz' in y and y['incoming']<0 else None))
    alt = [dict(x,lift=x['around'] if x['around'] is not None else x['lift']) for x in hits]
    return dict(hits=hits,old=record['stats']['credited'],overlap=credit(alt)['power'],
                **limits(tape['actions'],np.full(5,5.2/60)),**credit(hits))


def verify():
    d = json.loads(gzip.decompress((OLD/'half-0.json.gz').read_bytes()))
    with closing(build(d)) as w:
        measured = reissue(w,d)
    np.testing.assert_allclose([x['lift'] for x in measured['hits']],
                               json.loads((ROOT/'reference.json').read_text()),atol=1e-9,rtol=0)
    print(measured['power'],process_time())


def main():
    src,base = OLD/'results.json', NEW/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path('tests/test_cl1461_credit.py'),ROOT/'AMENDMENT.md',ROOT/'reference.json',KIN,src,base}
    files.update(Path('scripts/experimental')/name for name in
                 ('tt19_so101.py','tt1060_bounce_world.py','tt1064_clear_grasp.py','tt4_arena.py',
                  'tt29_rally_physics.py','tt1063_bounce_replay.py'))
    files.update(Path('scripts/continual')/name for name in ('side_transfer.py','drift_echo.py',
                 'gravity_axis.py','first_drop_benchmark.py','as_placed.py','sliding_impact.inc'))
    prior = json.loads(src.read_text())
    old = {k:[] for k in ROLES}
    coef = np.array(json.loads(re.search(r'const coef=(\[.*?\]);',KIN.read_text(),re.S)[1])).reshape(-1,2)
    for i in range(4):
        data = {}
        for role in ROLES:
            path = OLD/f'{role}-{i}.json.gz'
            files.add(path)
            data[role] = load(path,prior['pins'])
            assert data[role]['role']==role
        for role,d in data.items():
            assert all(d[k]==data['half'][k] for k in ('release','condition','twist'))
            r = recorded(d,coef)
            assert r['old']==prior['rows'][i][role]['flights']
            old[role].append(r)
    reference = np.array(json.loads((ROOT/'reference.json').read_text()))
    error = {k:abs(reference-[x[k] for x in old['half'][0]['hits']]).tolist()
             for k in ('lift','around')}
    modern,opening = {},{}
    pins = json.loads(base.read_text())['pins']
    for material in ('cl1434','cl1420'):
        path = NEW/f'{material}.json'
        files.add(path)
        rows = load(path,pins)['rows']
        opening[material] = dict(lift=float(np.median([r['checks'][0][0][0] for r in rows])),
                                 rise=float(np.median([r['checks'][0][0][1] for r in rows])),
                                 powered_speed=sum(r['checks'][0][0][0]>.05 for r in rows))
        modern[material] = [dict(seed=r['seed'],**credit([
            dict(lift=v,rise=z,radius=b) for v,z,b,*_ in r['checks'][0]])) for r in rows]
    summary = {k:stats(v) for k,v in {**old,**modern}.items()}
    for k in ROLES:
        summary[k]['overlap'] = sum(r['overlap'] for r in old[k])
        summary[k]['legacy'] = sum(r['old'] for r in old[k])
        assert summary[k]['legacy']==prior['totals'][k]
    print(summary,process_time())
    paths = sorted({p.resolve().relative_to(Path.cwd()) for p in files})
    result = dict(old=old,modern=modern,opening=opening,reference_error=error,summary=summary,
                  pins={str(p):sha256(p.read_bytes()).hexdigest() for p in paths},cpu=process_time())
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__ == '__main__':
    import sys
    verify() if '--verify' in sys.argv else main()
