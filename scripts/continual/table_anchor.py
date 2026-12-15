"""CL219. Apply a learned table coordinate correction to a wrist-only drop."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import drop_prefix as base, prefix_check as inference
from .drop_prefix import link,prior,old,drop,first,_read,_write,digest

ROOT = Path('artifacts/cl219_table_anchor')
PROFILES = [dict(zip(drop.FIELDS,p,strict=True)) for p in (
    (.947,1.125,1.195,.925,1.135,.895,1.045,1),(1.065,.915,1.185,.945,.885,1.115,.945,2))]
SEED = 31699000
START = first.motor.START


def design(panel,local):
    pos = local%8
    slot,i = prior.KEYS[pos]
    if local>=8:
        return slot,(slot+panel)%2,0
    return slot,i,1+(slot+i+panel)%2


def identify(model,history,commands,limits):
    q = np.array([v[0][:5] for v in history[:base.N+1]])
    q = base.STEP*np.rint(q/base.STEP)
    r = np.array(history[0][1][:5])
    u = np.array(commands[:base.N])[:,:5]
    scale = inference.infer(model,q,r,u,np.array(limits))
    return int(np.argmin(abs(first.learner.GAINS-scale)))


def actor(study,limits,choice):
    estimate = link.GAINS[choice]
    state,step = drop.j.policy(study,limits,0,'frozen')
    def command(tick):
        q,r,z = tick
        u = step(base.reported(q,1./estimate),base.reported(r,1./estimate),z)
        u[4] /= estimate
        assert abs(u).max()<=.8 and u[5]==0.
        return u
    return state,command


def replay(study,rec,scale,model):
    limits = np.array(rec['limits'])
    history = rec['history']
    public = []
    b,command = actor(study,limits,rec['initial'])
    for j,(tick,u) in enumerate(zip(history,rec['trial']['actions'],strict=True)):
        if j==START and rec['initial']!=rec['final_choice']:
            observed = identify(model,history[:j],public,limits)
            assert observed==rec['final_choice']
            b,command = actor(study,limits,observed)
            for t in history[:j]:
                command(t)
        public.append(command(tick))
        np.testing.assert_array_equal(base.physical(public[-1],tick[1],limits,scale),u)
    np.testing.assert_array_equal(public,rec['public'])
    assert drop.j.state(b)==rec['final']
    assert identify(model,history,public,limits)==rec['inferred']


def play(study,w,frame,scale,initial,model,switch):
    b,command = actor(study,w.limits,initial)
    history,public,rgb = [],[],sha256()
    final = initial
    for i in range(prior.CAP):
        if i==START and switch:
            final = identify(model,history,public,w.limits)
            b,command = actor(study,w.limits,final)
            for tick in history:
                command(tick)
        img = w.rgb()['wrist'] if i else frame
        rgb.update(img.tobytes())
        tick = [base.reported(w.arena.joints,scale).tolist(),
                base.reported(w.arena.data.ctrl[w._axes],scale).tolist(),base.sight(img)]
        history.append(tick)
        public.append(command(tick))
        if w.step(base.physical(public[-1],tick[1],w.limits,scale)):
            break
    t = w.record()
    assert len(history)>START
    assert t['ticks']==prior.CAP or t['reason']
    assert all(e['time']*60>START for e in t['events'] if e['kind']=='contact')
    return dict(history=history,trial=t,rgb=rgb.hexdigest(),public=np.array(public).tolist(),
                limits=np.asarray(w.limits).tolist(),initial=initial,final_choice=final,
                inferred=identify(model,history,public,w.limits),final=drop.j.state(b))


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1063_bounce_replay as audit
    from scripts.experimental import tt1061_wrist_bounce as world,tt1060_bounce_world as physics
    start = process_time()
    models,_,files = base.models()
    model = models['diverse']
    files.update([ROOT/'PROTOCOL.md',Path(__file__)])
    files.update(Path(m.__file__) for m in (study,audit,world,physics,base,first,first.source,link,inference))
    z,reader = prior.load(files)
    summaries = []
    for panel,catalog in enumerate(prior.CATALOGS):
        guard = prior.geometry(slot,panel,files,audit)
        for i,profile in enumerate(PROFILES):
            with patch.object(old,'ANGLES',catalog.TOOLS),old.scene(slot):
                w,other = [world.WristWorld(view='wrist',physics=profile) for _ in range(2)]
            with closing(w),closing(other):
                for m in (w.arena.model,other.arena.model):
                    prior.verify_camera(m,guard,profile)
                for local in range(12):
                    s,j,g = design(panel,local)
                    if (s,j)!=(slot,i):
                        continue
                    idx = panel*12+local
                    pos = local%8
                    bank = prior.banks(z,panel,pos)
                    for k in range(4):
                        if k==3 and not guess:
                            break
                        w.reset(SEED+idx)
                        rgb = w.rgb()['wrist']
                        if k==0:
                            path = ROOT/f'frame-{idx}.npz'
                            files.add(path)
                            np.savez_compressed(path,rgb=rgb)
                            frame = rgb.copy()
                            amount = prior.moves(bank,reader,rgb,z['table'][panel,pos,0,3])[0]['six']
                        np.testing.assert_array_equal(rgb,frame)
                        with old.controller(amount):
                            d = play(study,w,rgb,link.GAINS[g],k%3,model,k==3)
                            replay(study,d,link.GAINS[g],model)
                        if k==0:
                            blind = d
                            guess = d['inferred']
                        if k==3:
                            assert d['final_choice']==guess
                            assert blind['trial']['actions'][:START]==d['trial']['actions'][:START]
                            assert blind['history'][:START+1]==d['history'][:START+1]
                        proof = drop.j.s.base.verify(other,d['trial'],guard,audit)
                        path = ROOT/f'{idx}-{k}.json.gz'
                        _write(path,dict(**d,proof=proof,amount=amount))
                        files.add(path)
                        summaries.append([idx,k,d['trial']['score'],d['trial']['reason']])
                        print(slot,summaries[-1],round(process_time()-start,2),flush=True)
    _write(ROOT/f'run-{slot}.json',dict(cpu=process_time()-start,summary=summaries,ready=physics.READY[4],
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
