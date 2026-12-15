"""CL157. Simulate three physical placements and three optical registrations."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import support,unseen_capture as test,unseen_choices_score as prior,live_stand
from .stroke_choices import arc,advance,windup,stand,cap,LEAD,_read,_write,digest

ROOT = Path('artifacts/cl157_lateral_mount')
PLAN = ROOT/'PROTOCOL.md'
OFFSETS = np.array([0.,-.045,.045])


def setup(t,core):
    from scripts.experimental import tt20_fixture as fx,tt37_opponent as live
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    initial = t.L.setup
    with patch.object(t.L,'setup',lambda _:initial(core)):
        a,m,sim,stock = stand.setup(t)
    stock.close()
    models = [(a,sim,ArmClearance(a.model))]
    box = fx._box
    for dx in OFFSETS[1:]:
        def translated(parent,name,position,*args,**kwargs):
            if name=='cl026_support':
                position = np.asarray(position)+[dx,0,0]
            return box(parent,name,position,*args,**kwargs)
        with (patch.object(live_stand,'DELTA',stand.DELTA+[dx,0,0]),
              patch.object(fx,'_box',translated),live_stand.arena_context()):
            b = live.arena()
        engine = t.L.P.cache._env(b).engine.predict
        for model in (b.model,engine.model):
            np.testing.assert_allclose(model.body('learner_base').pos,a.model.body('learner_base').pos+[dx,0,0])
            assert model.geom('cl026_support').pos[0]==dx
        assert b.model.geom('cl026_support').id in engine.second
        models.append((b,engine,ArmClearance(b.model)))
    return m,models


def registered(w,dx):
    def packet(t):
        if t['x'] is None:
            return t
        x = np.array(t['x'],float)
        x[0] -= dx
        return dict(t,x=x)
    return dict(w,ticks=[packet(t) for t in w['ticks']],pre=[packet(t) for t in w['pre']])


def movements(w,d,limits,opt):
    windows = [registered(w,x) for x in OFFSETS]
    moves,forecasts = [],[]
    for v in windows:
        cue = opt.flight(v['pre'][LEAD-d['lead']]['x'])
        move = arc.preparation(dict(early=cue,lead=d['lead'],u=d['u']),v,limits)
        moves.append(move)
        forecasts.append(opt.flight(v['ticks'][0]['x']))
    return windows,np.array(moves),forecasts


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    from scripts.experimental import tt20_fixture as fx,tt29_arm_clearance as guard
    start = process_time()
    practice,transfer,_,files = prior.load()
    files.update([PLAN,Path(__file__),F.BANK,prior.ROOT/'results.json'])
    files.update(Path(o.__file__) for o in (support,prior,live_stand,test,cap,advance,advance.a,
                  windup,arc,arc.tracking,stand,t.A,long,F,opt,fx,guard,F.Q.K,F.Q.T,F.W.M,F.Q.L))
    with np.load(F.BANK) as f:
        bank = dict(f)
    m,models = setup(t,core)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]):
        for panel,(src,roster) in enumerate(((cap,practice),(test,transfer))):
            path = src.ROOT/f'cuts-{slot}.npz'
            files.update([path,path.with_suffix('.json')])
            with np.load(path) as f:
                s = dict(f)
            for j,(i,k,p) in enumerate(src.points(files)):
                if j%4!=slot:
                    continue
                d = {key:v[j] for key,v in roster.items()}
                assert i==d['index'] and k==d['leg'] and p['card']['id']==d['launch']
                n, = np.flatnonzero(s['i']==i)
                args = (np.zeros_like(m.actor.gain),s['q'][n],s['prev'][n],s['ref'][n],m.limits[0])
                c = long.P.cache._Cut(s['state'][n],bool(s['received'][n]),args)
                latch,pad = bool(s['latch'][n]),d['start_pad']
                windows,moves,forecasts = movements(p['windows'][k],d,m.limits,opt)
                z = np.pad(moves[:,pad:],((0,0),(0,32),(0,0)))
                trials = []
                for h,(a,sim,clear) in enumerate(models):
                    delta = np.array([OFFSETS[h],0.,0.])
                    cut = support.translate(models[0][0],a,c,delta)
                    assert not clear.violations(a.data,update=False)
                    with (t.L.P.T.course(a),patch.object(advance,'LEAD',LEAD-pad),
                          patch.object(windup,'LEAD',LEAD-pad)):
                        state = windup.measure(a,sim,cut,latch,z)[1]
                        u = z.copy()
                        for r,(v,f,b) in enumerate(zip(windows,forecasts,state)):
                            u[r,LEAD-pad:] = arc.issue(F,opt,bank,v,f,b[:5],b[5:],m.limits)[0][-1]
                        assert abs(u).max()<.800000001
                        out,_ = advance.extended(a,sim,cut,latch,u)
                        labels = [out['legal']]
                        for dz in (-.001,.001):
                            moved = t.A.shifted(a,cut,dz)
                            labels.append(advance.extended(a,sim,moved,latch,u)[0]['legal'])
                        outcome = np.stack(labels,axis=1).astype(bool)
                        if h==0:
                            np.testing.assert_allclose(u[0],d['u'][d['fixed'],pad:],atol=1.e-10,rtol=0.)
                            np.testing.assert_array_equal(outcome[0],d['outcome'][d['fixed']])
                        trials.append(dict(outcome=outcome,approach=out['approach'],state=state,
                                           u=np.pad(u,((0,0),(pad,0),(0,0)))))
                row = {key:d[key] for key in ('index','launch','group','leg','estimate','onset','at_cue')}
                rows.append(dict(panel=panel,**row,**{key:np.stack([r[key] for r in trials]) for key in trials[0]}))
                if len(rows)%10==0:
                    print(slot,len(rows),round(process_time()-start,1),flush=True)
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    for a,_,_ in models:
        a.close()


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
