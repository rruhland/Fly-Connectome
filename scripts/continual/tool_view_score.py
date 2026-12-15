"""CL138. Reconstruct optics and evaluate selected RGB regions after scoring."""
from contextlib import closing
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tool_view as job, grip_recall as other, switched_capture as cap
from .tool_view import ROOT,PLAN,live,h,prior,ROLES,digest,_read,_write

drop = h.drops.job
view = live.self_view


def masks(renderer,m):
    import mujoco as mj
    renderer.enable_segmentation_rendering()
    try:
        s = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    ids = np.where(s[:,:,1]==mj.mjtObj.mjOBJ_GEOM,s[:,:,0],-1)
    jaw = [m.body(k).id for k in ('learner_gripper','learner_moving_jaw_so101_v1')]
    gripper = np.flatnonzero(np.isin(m.geom_bodyid,jaw))
    return ids==m.geom('learner_racket').id,ids==m.geom('learner_handle').id,np.isin(ids,gripper)


def overlap(mask,truth):
    shared = int((mask&truth).sum())
    return dict(pixels=int(mask.sum()),visible=int(truth.sum()),shared=shared,
                precision=shared/max(1,int(mask.sum())),recall=shared/max(1,int(truth.sum())))


def compare(rgb,renderer,m):
    red,largest,local = job.regions(rgb)
    blade,handle,grip = masks(renderer,m)
    return dict(blade=overlap(red,blade),largest=overlap(largest,handle),
                local=overlap(local,handle),gripper=int(grip.sum()))


def audit(slot,files):
    import mujoco as mj
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt1061_wrist_bounce as world
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    files.update([w.G.S.C.NEAR.source.PLAN,live.CAMERA,Path(w.__file__),Path(world.__file__),Path(far.__file__)])
    cfg = dict(_read(live.CAMERA)['camera'],vertical_fov_deg=124.)
    folder = live.folder(slot,'carry')
    with (cap.scene(0,slot),live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a,_),patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        live.base.old.base.check(a.model,live.ANGLES[slot]/.06)
        a.model.camera('tt19_wrist').fovy[0] = 124.
        views = view.c.WristViews(mj,a,cfg,None)
        axes,origin = views.axes,np.array(views.aperture)
        table = []
        for i in range(4):
            g = _read(folder/f'fixed-{i:02}.json.gz')
            p = g['points'][0]
            a.launch(p['shot'],card=p['card'])
            rgb = view.capture(mj,views,np.eye(3))
            np.testing.assert_array_equal(rgb,prior.frame(folder,i,g))
            table.append(compare(rgb,views.renderer,a.model))
        dimensions = {k:(a.model.geom(k).pos.copy(),a.model.geom(k).size.copy())
                      for k in ('learner_racket','learner_handle')}
    with drop.old.scene(slot):
        arena = world.WristWorld(view='wrist',physics=drop.PROFILES[slot])
    with closing(arena):
        arena.reset(drop.SEED+slot)
        frame = arena.rgb()['wrist']
        path = drop.ROOT/f'first-{slot}.npz'
        files.add(path)
        with np.load(path) as f:
            np.testing.assert_array_equal(frame,f['rgb'])
        a = arena.arena
        cam,grip = a.data.camera('tt19_wrist'),a.data.body('learner_gripper')
        R = grip.xmat.reshape(3,3)
        diff = R.T@cam.xmat.reshape(3,3)
        pose = R.T@(cam.xpos-grip.xpos)
        for name,(pos,size) in dimensions.items():
            np.testing.assert_allclose(pos,a.model.geom(name).pos)
            np.testing.assert_allclose(size,a.model.geom(name).size)
        assert frame.shape==(288,384,3) and a.model.camera('tt19_wrist').fovy[0]==124.
        return dict(table=table,drop=compare(frame,a._view_renderer(),a.model),
                    eye=pose.tolist(),eye_error_mm=float(1000*np.linalg.norm(pose-origin)),
                    axis_error=float(abs(diff-axes).max()),axes=diff.tolist())


def panel(dataset,role,files,memory):
    rows = []
    proof = dataset.ROOT/'results.json'
    files.add(proof)
    pins = _read(proof)['pins']
    for slot,i in prior.ORDER:
        path = dataset.folder(slot,role)
        meta = path/'fixed.json'
        src = path/f'fixed-{i:02}.json.gz'
        files.update([meta,src,path/f'grip-{i:02}.npz'])
        assert digest(meta)==pins[str(meta)] and digest(src)==_read(meta)['files'][i]
        feature = job.features(prior.frame(path,i,_read(src)))
        choices = {r:job.direction(memory,feature,r) for r in ROLES}
        rows.append(dict(slot=slot,index=i,feature=feature,choices=choices,
                         correct={r:a*dataset.ANGLES[slot]>0 for r,a in choices.items()}))
    return dict(rows=rows,correct={r:sum(bool(x['correct'][r]) for x in rows) for r in ROLES},
                losses=sum(x['correct']['original'] and not x['correct']['local'] for x in rows))


def report():
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    start = process_time()
    files = {PLAN,Path(__file__),drop.ROOT/'results.json',h.ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (job,prior,prior.vision,prior.vision.v.cap,cap,view,view.c,
                 live,live.base.stand,drop,drop.old,h,h.drops,other,prior.job))
    memory = job.examples(files)
    old = _read(h.ROOT/'results.json')
    assert [[x[1:],v] for x,v,_ in memory]==old['samples']
    panels = dict(cl088=panel(prior.job,'zero',files,memory),cl101=panel(other,'reset',files,memory))
    observations = []
    for slot in range(4):
        with np.load(drop.ROOT/f'first-{slot}.npz') as f:
            feature = job.features(f['rgb'])
        assert feature[1:]==old['drop'][slot]
        choices = {r:job.direction(memory,feature,r) for r in ROLES}
        observations.append(dict(feature=feature,choices=choices))
    result = h.drops.report()
    assert result==_read(drop.ROOT/'results.json')
    for slot,row in enumerate(observations):
        tape = result['rows'][slot]['direction']
        assert np.sign(tape['amount'])==np.sign(drop.old.ANGLES[slot])
        row['correct'] = {r:a==tape['amount'] for r,a in row['choices'].items()}
        row['matched_flights'] = tape['flights'] if row['correct']['local'] else None
        row['audit'] = audit(slot,files)
    passed = all(v['losses']<=1 for v in panels.values()) and all(
        r['audit']['drop']['local']['precision']>=.9 and (r['matched_flights'] or 0)>=10 for r in observations)
    return dict(panels=panels,memory=memory,rows=observations,passed=passed,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['cpu'])
    for k,v in d['panels'].items():
        print(k,v['correct'],v['losses'])
    for r in d['rows']:
        print(r['choices'],r['matched_flights'],r['audit']['drop'],r['audit']['eye_error_mm'],r['audit']['axis_error'])
