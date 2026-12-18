"""CL557. Synthetic readout under independent image and registration errors."""
from dataclasses import replace
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np
from scipy.ndimage import gaussian_filter
from . import grid_pose as tool,plane_check_score as prior
from .grid_pose import ROOT,plane,Rotation


def scene(camera,arm,q,angle,yaw,rng):
    pose = prior.mount.Survey(arm,angle).pose(q)[0]
    n = pose[3:]
    x = np.cross(n,[0.,1.,0.])
    x /= np.linalg.norm(x)
    axes = Rotation.from_rotvec(n*np.deg2rad(yaw)).apply([x,np.cross(n,x)])
    origin = pose[:3]+.006*n+rng.uniform(-.002,.002,size=2)@axes
    corners = camera.project(origin+tool.XY[tool.CORNERS]@axes)[:,:2]
    lo,hi = np.floor(corners.min(0)-12).astype(int),np.ceil(corners.max(0)+12).astype(int)
    y,x = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    grid = np.stack((x,y),axis=-1)
    image = np.full((480,640),110.)
    total = np.zeros_like(y,float)
    for delta in (np.indices((4,4)).reshape(2,-1).T-1.5)/4:
        rays = camera.ray(grid+delta)
        d = (origin-camera.eye)@n/(rays@n)
        xy = (camera.eye-origin+rays*d[:,:,None])@axes.T
        dots = np.clip(np.rint(xy/.011),-4,4)*.011
        inside = np.max(abs(xy),axis=2)<.05
        dark = np.sum((xy-dots)**2,axis=2)<.003**2
        total += np.where(inside,np.where(dark,27.,229.),110.)/16
    image[y,x] = gaussian_filter(total,.65)+rng.normal(0.,3.,size=x.shape)
    return np.rint(image).clip(0,255).astype(np.uint8),corners+rng.uniform(-1.,1.,size=(4,2))


def report():
    from scripts.experimental import tt18_view as lens
    start = process_time()
    path = prior.grid.ROOT/'case-0.json.gz'
    pattern = ROOT/'dots.svg'
    assert pattern.read_text()==tool.template()
    files = {path,Path(__file__),pattern,ROOT/'PROTOCOL.md',plane.snapshot_replay.ROOT/'table.npz'}
    files.update(Path(m.__file__) for m in (prior,prior.grid,prior.grid.prior,plane,tool,
                 prior.mount,plane.snapshot_replay,plane.snapshot_replay.body,plane.camera_replay,lens))
    with gzip.open(path) as f:
        q = np.array(json.load(f)['survey']['q'])
    arm = plane.snapshot_replay.restore().arm
    rows = []
    for i,rig in enumerate(prior.grid.prior.RIGS):
        cam = prior.camera(rig)
        changed = replace(cam,rotation=cam.rotation@Rotation.from_euler('y',.5,degrees=True).as_matrix())
        for angle in (-1.2,-.6,.6,1.2):
            for yaw in (0.,29.):
                for j in range(4):
                    gray,corners = scene(cam,arm,q,angle,yaw,np.random.default_rng([557,len(rows)]))
                    row = dict(rig=i,angle=angle,yaw=yaw,trial=j)
                    for key,lens in (('correct',cam),('shift',changed)):
                        try:
                            result = tool.measure(lens,gray,corners,arm,q)
                            row[key] = dict(result,error=result['roll_deg']-angle)
                        except ValueError as e:
                            row[key] = dict(rejected=str(e))
                    rows.append(row)
    summary = []
    for i in (0,1):
        for key in ('correct','shift'):
            group = [r[key] for r in rows if r['rig']==i]
            a = [abs(r['error']) for r in group if 'error' in r]
            stats = np.percentile(a,[50,95,100]).tolist() if a else None
            summary.append(dict(rig=i,registration=key,n=len(a),errors=stats,
                passed=len(a)>=.9*len(group) and stats[0]<=.3 and stats[-1]<=.6))
    cpu = process_time()-start
    print(cpu,summary)
    result = dict(summary=summary,rows=rows,cpu=cpu,
           pins={str(p.resolve().relative_to(Path.cwd())):plane.snapshot_replay.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
