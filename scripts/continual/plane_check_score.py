"""CL556. Simulated outline shift versus independent planar landmarks."""
from pathlib import Path
from time import process_time
import gzip
import json
import numpy as np
from scipy.spatial import Delaunay
from . import plane_check as plane, cause_grid as grid
from .plane_check import mount_view as mount

ROOT = Path('artifacts/cl556_plane_check')
SHAPES = ((152,152,12,0),(150,157,14,0),(152,152,14,0),(150,157,14,30))


def camera(rig):
    eye = np.array([0.,-.994,1.1044])+rig.outside
    forward = np.array([0.,0.,.13])-rig.outside
    forward /= np.linalg.norm(forward)
    right = np.cross(forward,[0,0,1])
    right /= np.linalg.norm(right)
    return plane.camera_replay.lens(dict(eye=eye,rotation=np.stack([right,np.cross(forward,right),forward]),
                                     focal=240./np.tan(np.deg2rad(rig.vertical_fov/2))))


def silhouette(cam,point,frame,shape):
    w,h,d,angle = shape
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    edge = ((mount.directions(360)*[w/2000,h/2000])@np.array([[c,s],[-s,c]]))@frame[:2]
    shell = np.vstack([point+edge+i*d/2000*frame[2] for i in (-1,1)])
    pixels = cam.project(shell)[:,:2]
    x,y = np.meshgrid(*(np.arange(a,b+1) for a,b in zip(
        np.floor(pixels.min(0)).astype(int),np.ceil(pixels.max(0)).astype(int))))
    inside = Delaunay(pixels).find_simplex(np.stack((x,y),axis=-1))>=0
    image = np.zeros((480,640,3),np.uint8)
    image[y[inside],x[inside],0] = 240
    return image


def report():
    from scripts.experimental import tt18_view as lens
    start = process_time()
    path = grid.ROOT/'case-0.json.gz'
    files = {path,Path(__file__),ROOT/'PROTOCOL.md',plane.snapshot_replay.ROOT/'table.npz'}
    files.update(Path(m.__file__) for m in (grid,grid.prior,plane,mount,plane.snapshot_replay,
                 plane.snapshot_replay.body,plane.camera_replay,lens))
    with gzip.open(path) as f:
        q = np.array(json.load(f)['survey']['q'])
    arm = plane.snapshot_replay.restore().arm
    rows = []
    for i,rig in enumerate(grid.prior.RIGS):
        cam = camera(rig)
        for theta in (-1.2,-.6,.6,1.2):
            pose = mount.Survey(arm,theta).pose(q)[0]
            p,n = pose[:3],pose[3:]
            a = np.cross(n,[0.,1.,0.])
            a /= np.linalg.norm(a)
            frame = np.stack([a,np.cross(n,a),n])
            outlines = [mount.measure(silhouette(cam,p,frame,shape),cam,q,arm) for shape in SHAPES]
            uv = cam.project(p+.006*n+plane.DOTS@frame)[:,:2]
            rng = np.random.default_rng([556,i,len(rows)])
            noise = rng.normal(size=(16,9,2))
            errors = {}
            for scale in (0.,.25,.75):
                angles = [plane.angle(arm,q,plane.fit(cam,v)[0]) for v in uv+scale*noise]
                errors[str(scale)] = (np.array(angles)-theta).tolist()
            rows.append(dict(rig=i,roll=theta,outline=outlines,grid=errors))
    summary = []
    for i in (0,1):
        group = [r for r in rows if r['rig']==i]
        outline = np.array([[abs(v[0]-r['roll']) for v in r['outline']] for r in group])
        scores = {k:np.percentile(np.abs([r['grid'][k] for r in group]),[50,95,100]).tolist()
                  for k in group[0]['grid']}
        summary.append(dict(median=np.median(outline,axis=0).tolist(),worst=outline.max(0).tolist(),
                            errors=scores,passed=scores['0.25'][0]<=.3 and scores['0.25'][2]<=.6))
    cpu = process_time()-start
    print(cpu,summary)
    result = dict(shapes=SHAPES,summary=summary,rows=rows,cpu=cpu,
           pins={str(f.resolve().relative_to(Path.cwd())):plane.snapshot_replay.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
