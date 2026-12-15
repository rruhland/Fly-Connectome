"""CL167. Carry only the roll observed on the opening table stroke to a wrist-only drop."""
from contextlib import closing
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import single_table as table, visual_calibration as prior
from .single_table import ROOT,PLAN,TOOLS,_read,_write,digest,live,context,setup,protocol,audit,impulse_roll,reader
from .visual_calibration import drop,old

CAP = 120
SEED = 31667100
PROFILES = [dict(zip(drop.FIELDS,p,strict=True)) for p in (
    (.91,1.12,1.18,.92,1.13,.94,1.04,1),(1.085,.92,1.24,.89,.88,1.09,.96,2))]
ROLES = ('write','zero','sign','vision')


def amounts(arm,shift,ticks,start,packets):
    m = reader.encounter(arm,shift,ticks)
    if m is None:
        return [None]*3
    targets,_ = reader.labels(m['time'],start,packets[:5])
    return [impulse_roll.angle(arm,m['q'],y-m['incoming']) if np.isfinite(y).all() else None
            for y in targets]


def check(slot,files):
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    arm = body.Arm()
    limits_file = live.base.deck.live_wing.w.m.cap.DATA
    files.update([body.MODEL,F.BANK,limits_file,reader.gap.DATA,live.sensor.entry.DATA])
    files.update(Path(o.__file__) for o in (body,live,audit,reader,reader.gap,impulse_roll))
    with (np.load(F.BANK) as f,np.load(limits_file) as g,np.load(reader.gap.DATA) as v,
          np.load(live.sensor.entry.DATA) as old):
        bank,limits,shift = dict(f),g['limits'],v['shift']
        np.testing.assert_array_equal(shift,old['shift'])
    with context(),setup():
        folder = live.folder(slot,'zero')
        assert protocol(slot,'zero')==_read(folder/'protocol.json')
        original = live.protocol
        def build(i,name):
            with patch.object(live,'protocol',original):
                return protocol(i,name)
        with patch.object(live,'protocol',build):
            games,_,_,cpu = audit.group(slot,'zero',files,arm,shift,F,bank,limits)
    rows = []
    for i,g in enumerate(games):
        files.add(folder/f'fixed-{i:02}.json.gz')
        p = audit.audit.live_score.first(g)
        w = p['windows'][0]
        angles = amounts(arm,shift,w['ticks'],w['t'],w.get('outgoing',[]))
        rows.append(dict(launch=p['card']['id'],legal=p['credit'][0]['legal'],angles=angles))
    return rows,cpu


def corrections(estimate,frame,model):
    amount = estimate if estimate is not None else 0.
    return dict(write=amount,zero=0.,sign=float(.12*np.sign(amount)),
                vision=model.predict(prior.feature(frame)))


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study,tt1063_bounce_replay as audit
    from scripts.experimental import tt1061_wrist_bounce as world
    start = process_time()
    files = {PLAN,Path(__file__)}
    files.update(Path(o.__file__) for o in (table,prior,prior.h,prior.prior,prior.live,prior.prior.s,
                drop,old,drop.j,study,audit,world,drop.j.s,drop.j.s.base))
    rows,cpu = check(slot,files)
    model = prior.train(files)[0]['carry']
    with patch.object(old,'ANGLES',TOOLS),old.scene(slot):
        guard = audit.audit_cad()
    settings = old.fit.sim.check(guard.model,TOOLS[slot]/.06)
    assert settings==_read(ROOT/f'case-{slot}/zero/direct/geometry.json')['settings']
    for i,row in enumerate(rows):
        index = 4*slot+i
        profile = PROFILES[i%2]
        with patch.object(old,'ANGLES',TOOLS),old.scene(slot):
            w,other = [world.WristWorld(view='wrist',physics=profile) for _ in range(2)]
        with closing(w),closing(other),patch.object(old,'CAP',CAP):
            for m in (w.arena.model,other.arena.model):
                for name in ('pos','quat','size'):
                    np.testing.assert_allclose(getattr(m.geom('learner_racket'),name),
                                               getattr(guard.model.geom('learner_racket'),name))
                np.testing.assert_allclose(m.body('learner_paddle').mass,[.115*profile['paddle_mass']])
                np.testing.assert_allclose(m.body('learner_wrist_camera').pos,[.006,.054,-.035])
                assert m.camera('tt19_wrist').fovy[0]==124.
            for role in ROLES:
                w.reset(SEED+index)
                frame = w.rgb()['wrist']
                if role=='write':
                    first = frame.copy()
                    moves = corrections(row['angles'][1],first,model)
                    path = ROOT/f'first-{index}.npz'
                    files.add(path)
                    np.savez_compressed(path,rgb=first)
                np.testing.assert_array_equal(first,frame)
                with old.controller(moves[role]):
                    d = drop.j.play(study,w,frame,0,'frozen')
                    drop.j.reissue(study,d)
                proof = drop.j.s.base.verify(other,d['trial'],guard,audit)
                path = ROOT/f'{index}-{role}.json.gz'
                files.add(path)
                _write(path,dict(**d,amount=moves[role],method=role,proof=proof))
                print(index,role,round(moves[role],4),d['trial']['score'],d['trial']['reason'],
                      round(process_time()-start,2),flush=True)
    _write(ROOT/f'run-{slot}.json',dict(cpu=process_time()-start,table_cpu=cpu,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
