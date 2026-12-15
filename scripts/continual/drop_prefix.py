"""CL218. Evaluate the table motion model on ordinary early bounce commands."""
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import first_motion_score as first, mapping_drop as prior, wrist_scale as link
from .mapping_drop import old,drop,_read,_write,digest

ROOT = Path('artifacts/cl218_drop_prefix')
STEP = 2*np.pi/4096
N = first.motor.OBSERVE


def reported(q,gain):
    q = np.array(q,dtype=float)
    q[4] = link.convert(q[4],1./gain)
    return q


def physical(u,ref,limits,gain):
    return link.actuate(np.asarray(u)[None],ref[4],np.asarray(limits),gain)[0]


def sight(frame):
    from scripts.experimental.tt1061_wrist_bounce import _sight
    s = _sight(frame)
    return None if s is None else [*s.center,float(s.radius)]


def prefix(study,w,frame,gain,amount):
    q,r,u,actions = [],[],[],[]
    with old.controller(amount):
        _,command = drop.j.policy(study,w.limits,0,'frozen')
        for t in range(N+1):
            q.append(reported(w.arena.joints,gain))
            r.append(reported(w.arena.data.ctrl[w._axes],gain))
            if t==N:
                break
            z = sight(w.rgb()['wrist'] if t else frame)
            u.append(command(q[t].copy(),r[t].copy(),z))
            actions.append(physical(u[-1],r[t],w.limits,gain))
            done = w.step(actions[-1])
            assert not done
    assert not any(e['kind']=='contact' for e in w.record()['events'])
    return dict(q=np.array(q)[:,:5].tolist(),ref=r[0][:5].tolist(),
                public=np.array(u)[:,:5].tolist(),actions=np.array(actions).tolist())


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1061_wrist_bounce as world,tt1060_bounce_world as physics
    start = process_time()
    meta = prior.ROOT/f'run-{slot}.json'
    files = {meta,ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(m.__file__) for m in (first,first.motor,study,world,physics,link))
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    z,reader = prior.load(files)
    rows = []
    for panel,catalog in enumerate(prior.CATALOGS):
        for i,profile in enumerate(prior.PROFILES):
            pos = prior.KEYS.index((slot,i))
            idx = panel*8+pos
            path = prior.ROOT/f'{idx}-six.json.gz'
            files.add(path)
            d = _read(path)
            trial = d['trial']
            with patch.object(old,'ANGLES',catalog.TOOLS),old.scene(slot):
                w = world.WristWorld(view='wrist',physics=profile)
            with closing(w):
                for j,gain in enumerate(link.GAINS):
                    w.reset(prior.SEED+idx)
                    frame = w.rgb()['wrist']
                    bank = prior.banks(z,panel,pos)
                    amount = prior.moves(bank,reader,frame,z['table'][panel,pos,0,3])[0]['six']
                    assert amount==d['amount']
                    rec = prefix(study,w,frame,gain,amount)
                    if not j:
                        np.testing.assert_array_equal(rec['actions'],trial['actions'][:N])
                        np.testing.assert_array_equal(rec['q'],[v[0][:5] for v in d['history'][:N+1]])
                    contact = next(e['time'] for e in trial['events'] if e['kind']=='contact')
                    rows.append(dict(index=idx,amount=amount,scale=j,nominal_contact=contact,**rec))
    _write(ROOT/f'prefix-{slot}.json',dict(rows=rows,cpu=process_time()-start,
           limits=np.asarray(w.limits).tolist(),ready=physics.READY[4],
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def models():
    _,_,_,ids,_,files = first.source.load()
    _,_,q,_,r,_,_,pins = first.practice.prior.samples()
    files.update(pins)
    order = np.arange(len(q))%9
    assert len(ids)==103
    model = {k:first.practice.practice(q,r,order,ix) for k,ix in [('one',ids[:1]),('diverse',ids)]}
    peak = float(np.quantile(first.learner.peak(q[ids,order[ids],:N+1]),.95))
    return dict(**model,cap=None),peak,files


def grade():
    start = process_time()
    model,peak,files = models()
    files.update(Path(o.__file__) for o in (first,first.source,first.grid,first.motor))
    files.update([ROOT/'PROTOCOL.md',Path(__file__)])
    rows,cpu = [],0.
    for slot in range(4):
        path = ROOT/f'prefix-{slot}.json'
        files.add(path)
        part = _read(path)
        assert all(digest(f)==v for f,v in part['pins'].items())
        rows.extend(part['rows'])
        cpu += part['cpu']
    q,r,u = [np.array([d[k] for d in rows]) for k in ('q','ref','public')]
    q = STEP*np.rint(q/STEP)
    est,choices = first.decide(q,r,u,np.asarray(part['limits']),model,peak)
    ready = part['ready']
    choices['reset'] = np.argmin(abs((link.HOME+(ready-link.HOME)/np.array(link.GAINS))-q[:,0,4,None]),axis=1)
    choices['nominal'] = np.zeros(len(q),int)
    actual = np.array([d['scale'] for d in rows])
    ix = np.array([d['index'] for d in rows])
    assert len(set(zip(ix,actual)))==len(rows)==48
    groups = {}
    for k,mask in [('sham',actual==0),('A',(ix<8)&(actual>0)),('B',(ix>=8)&(actual>0)),
                   ('low',actual==1),('high',actual==2)]:
        groups[k] = {n:int((v[mask]==actual[mask]).sum()) for n,v in choices.items()}
    ok = all(groups[k]['diverse']>=v for k,v in [('A',12),('B',12),('sham',14)])
    return dict(passed=ok,groups=groups,scale=actual.tolist(),index=ix.tolist(),
        choices={k:v.tolist() for k,v in choices.items()},est={k:v.tolist() for k,v in est.items()},
        movement=np.percentile(np.ptp(q[:,:,4],axis=1),[0,50,100]).tolist(),
        contact=np.percentile([d['nominal_contact'] for d in rows],[0,50,100]).tolist(),
        cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        out = grade()
        _write(ROOT/'results.json',out)
        print(out['groups'],out['movement'],out['contact'],out['cpu'])
