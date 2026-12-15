"""CL037. Recover rotation of a wrist lens by observing the tool in RGB."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.spatial.transform import Rotation

from . import compact_view as c
from .early_recovery import digest
from .response_screen import read

ROOT = Path('artifacts/cl037_self_view')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'frames.npz'
DEGREES = np.array([[5,-3,4],[-4,6,-5],[3,4,-7],[-6,-3,6]])
RAYS = np.diag([1.,-1.,-1.])
FOCAL = 144/np.tan(np.deg2rad(62.))
EARLY = (0,2,4,6)
LATER = tuple(range(30,101,10))


def orientation(image):
    """Racket axis frame in the location-independent unit viewing sphere."""
    red,green,blue = image.astype(float).transpose(2,0,1)
    y,x = np.nonzero((red>36)&(red>3.*green)&(red>2.*blue))
    if len(y)<250 or x.min()==0 or y.min()==0 or x.max()==383 or y.max()==287:
        return None
    vectors = np.column_stack((x+.5-192.,y+.5-144.,np.full(len(y),FOCAL)))
    inv = 1./np.linalg.norm(vectors,axis=1)
    directions = vectors*inv[:,None]
    weight = inv**3
    normal = weight@directions
    normal /= np.linalg.norm(normal)
    flat = directions-(directions@normal)[:,None]*normal
    axis = np.linalg.eigh((flat.T*weight)@flat)[1][:,-1]
    if axis[0]<0:
        axis = -axis
    return np.column_stack((axis,np.cross(normal,axis),normal))


def project(mat):
    left,_,right = np.linalg.svd(mat)
    return left@np.diag([1.,1.,np.linalg.det(left@right)])@right


def reference(frames):
    accepted = [r for rgb in frames if (r:=orientation(rgb)) is not None]
    if not accepted:
        raise ValueError('No visible reference tool')
    return project(sum(accepted))


def estimates(template,frames):
    count = 0
    total = np.zeros((3,3))
    for rgb in frames:
        view = orientation(rgb)
        if view is not None:
            total += template@view.T
            count += 1
        yield (project(total) if count else np.eye(3)),count


def rotation(slot):
    return Rotation.from_rotvec(np.deg2rad(DEGREES[slot])).as_matrix()


def radians_to_deg(estimate,truth):
    return float(np.rad2deg(Rotation.from_matrix(estimate.T@truth).magnitude()))


def capture(mj,views,correction):
    a = views.arena
    a._color_roles()
    mj.mj_kinematics(a.model,a.data)
    mj.mj_camlight(a.model,a.data)
    camera = a.data.camera(views.camera.id)
    frame = views.gripper.xmat.reshape(3,3)
    pose = camera.xpos.copy(),camera.xmat.copy()
    groups = a.model.geom_group[views.hidden].copy()
    fov = float(views.camera.fovy[0])
    try:
        camera.xpos[:] = views.gripper.xpos+frame@views.aperture
        camera.xmat[:] = (frame@views.axes@RAYS@correction@RAYS).ravel()
        views.camera.fovy[0] = 124.
        a.model.geom_group[views.hidden] = views.hidden_group
        renderer = views.renderer
        renderer.update_scene(a.data,camera=views.camera.id,scene_option=views.options['compact'])
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        return renderer.render().copy()
    finally:
        camera.xpos[:],camera.xmat[:] = pose
        a.model.geom_group[views.hidden] = groups
        views.camera.fovy[0] = fov


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    import mujoco as mj
    from scripts.experimental import so101_replay_capture as replay
    plan = c.ROOT/'protocol.json'
    cfg = read(plan)
    src = cfg['sources']['table']
    path = Path(src['path'])
    assert digest(path)==src['sha256']
    p = read(path)['points'][src['point']]
    original,shifted = [],[]
    with replay.table_world('wrist',1) as (a,_):
        views = c.WristViews(mj,a,cfg['camera'],None)
        a.launch(p['shot'],card=p['card'])
        a.partner.reset(seed=p['card']['seed'])
        for tick,cmd in enumerate(p['actions']):
            if tick in EARLY:
                original.append(capture(mj,views,np.eye(3)))
            if tick in LATER:
                shifted.append([capture(mj,views,rotation(i)) for i in range(len(DEGREES))])
            end,cap,_ = replay.H.C.O.advance(a,cmd)
            assert not cap and end==(tick+1==len(p['actions']))
        assert replay.digest_json(a.events)==replay.digest_json(p['events'])
        assert replay.digest_json(a.point_placements())==p['placements']
    np.savez_compressed(DATA,original=original,shifted=np.swapaxes(shifted,0,1))
    files = [path,plan,DATA,PLAN,Path(__file__),Path(c.__file__),Path(replay.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start,
                           commands=len(p['actions'])),indent=2,allow_nan=False)+'\n')


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(f)==v for f,v in meta['pins'].items())
    with np.load(DATA) as d:
        template = reference(d['original'])
        rows = []
        for i,frames in enumerate(d['shifted']):
            errors = []
            for r,count in estimates(template,frames):
                errors.append(radians_to_deg(r,rotation(i)))
            rows.append(dict(estimate=r.tolist(),usable=count,errors=errors,
                             initial=radians_to_deg(np.eye(3),rotation(i))))
    final = np.array([r['errors'][-1] for r in rows])
    return dict(rows=rows,reference=template.tolist(),advance=bool((final<1.5).sum()>=3 and final.max()<3))


if __name__=='__main__':
    run()
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['advance'],[(r['usable'],r['errors'][0],r['errors'][-1]) for r in out['rows']])
