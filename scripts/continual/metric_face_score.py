"""CL484. Analytic calibration errors on the two CL466 sensor geometries."""
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from scipy.spatial.transform import Rotation
from . import metric_face as job, face_check_score as prior

ROOT = Path('artifacts/cl484_metric_face')


def sample(root, slot, files):
    rng = np.random.default_rng(484+slot)
    meta = json.loads((root/'frames.json').read_text())[0]
    pair = [job.plain.lens(meta[k]) for k in ('outside','wrist')]
    rotations = [Rotation.from_rotvec(np.deg2rad(axis*2.)).as_matrix() for axis in np.eye(3)]
    slipped = [job.plain.lens(dict(meta['wrist'], rotation=r@pair[1].rotation)) for r in rotations]
    world = rotations[0]
    common = [job.plain.lens(dict(eye=world@cam.eye, rotation=cam.rotation@world.T, focal=cam.focal))
              for cam in pair]
    path = prior.source.ROOT/f'online-{slot}.json.gz'
    files.add(path)
    q = np.asarray(prior.transfer_audit.load(path)[0]['record']['history'][0][1])
    arm = prior.source.snapshot.restore().arm
    samples = {k:[] for k in ('half','noisy','x','y','z','undersize','common')}
    for roll in (-6.,0.,6.):
        joint = q+np.eye(5)[4]*np.deg2rad(roll)
        c,n = arm.pose(joint)[0].reshape(2,3)
        x = arm.tangent(joint)[3:,4]
        x /= np.linalg.norm(x)
        for pitch in (-3.,0.,3.):
            normal = Rotation.from_rotvec(x*np.deg2rad(pitch)).apply(n)
            normal /= np.linalg.norm(normal)
            if normal[2]<0:
                normal = -normal
            # Build the physical target independently of the fitter.
            a = np.arange(8)*np.pi/4+.13
            radial = np.cos(a)[:,None]*x+np.sin(a)[:,None]*np.cross(normal,x)
            def pixels(radius):
                points = c+.006*normal+radius*radial
                projected = [cam.project(points) for cam in pair]
                assert all((p[:,2]>0).all() for p in projected)
                return np.column_stack([v[:,:2] for v in projected])
            uv, small = pixels(.05), pixels(.0485)
            def record(key, observed, cams):
                d = job.fit(*cams, observed)
                err = job.plain.angle(np.asarray(d['normal']), normal) if d['issue'] is None else None
                samples[key].append((d['issue'],err))
            for _ in range(10):
                noise = rng.normal(size=uv.shape)*.5
                record('half', uv+noise, pair)
                record('noisy', uv+3*noise, pair)
                for key, camera in zip('xyz', slipped):
                    record(key, uv+noise, [pair[0], camera])
                record('undersize', small+noise, pair)
                record('common', uv+noise, common)
    return {k:prior.stats(v) for k,v in samples.items()}


def report(roots):
    start = process_time()
    assert len(roots)==2
    files = {Path(__file__), ROOT/'PROTOCOL.md', prior.source.snapshot.ROOT/'table.npz',
             prior.source.snapshot.ROOT/'checkpoint.json', Path('scripts/experimental/tt18_view.py')}
    files.update(Path(m.__file__) for m in (job,job.plain,prior,prior.camera_replay,prior.source,
                                           prior.source.snapshot,prior.source.snapshot.body,prior.transfer_audit))
    cases = [sample(root, i, files) for i,root in enumerate(roots)]
    for case in cases:
        print(case)
    clean = all(c['half']['available']>=81 and c['half']['degrees'][1]<1. for c in cases)
    drift = all(sum(c[k]['available'] for k in 'xyz')<=27 for c in cases)
    out = dict(cases=cases, clean=clean, drift=drift, cpu=process_time()-start,
               pins={str(f.resolve().relative_to(Path.cwd())):prior.source.snapshot.digest(f) for f in files})
    print(clean, drift, out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__=='__main__':
    report(list(map(Path,sys.argv[1:])))
