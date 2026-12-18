"""CL483. Analytical projections on simulated CL466 registered views."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from scipy.spatial.transform import Rotation
from . import face_check as job, camera_replay, six_seconds as source, transfer_audit

ROOT = Path('artifacts/cl483_face_check')


def stats(rows):
    errors = [error for issue, error in rows if issue is None]
    return dict(n=len(rows), available=len(errors), issues=dict(Counter(issue for issue,e in rows if issue)),
                degrees=np.percentile(errors, [50,95,100]).tolist() if errors else None,
                over_two=sum(value>2. for value in errors))


def sample(root, slot, files):
    rng = np.random.default_rng(483+slot)
    meta = json.loads((root/'frames.json').read_text())[0]
    cams = [job.lens(meta[k]) for k in ('outside','wrist')]
    slipped = dict(meta['wrist'])
    slipped['rotation'] = (Rotation.from_rotvec(np.deg2rad([2.,0.,0.])).as_matrix() @ cams[1].rotation)
    wrong = job.lens(slipped)
    path = source.ROOT/f'online-{slot}.json.gz'
    files.add(path)
    row = transfer_audit.load(path)[0]['record']['history'][0]
    q = np.asarray(row[1])
    arm = source.snapshot.restore().arm
    a = np.arange(8)*np.pi/4
    samples = {k:[] for k in ('exact','half','noisy','slip','swap')}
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
            y = np.cross(normal, x)
            points = c+.006*normal+.05*(np.cos(a)[:,None]*x+np.sin(a)[:,None]*y)
            projections = [camera.project(points) for camera in cams]
            assert all((p[:,2]>0).all() for p in projections)
            uv = np.column_stack([p[:, :2] for p in projections])
            def record(key, pixels, lens):
                r = job.check(cams[0], lens, pixels)
                error = job.angle(np.asarray(r['normal']),normal) if r['issue'] is None else None
                samples[key].append((r['issue'], error))
            record('exact', uv, cams[1])
            swapped = uv.copy()
            swapped[[0,1], 2:] = swapped[[1,0], 2:]
            record('swap', swapped, cams[1])
            for _ in range(20):
                noise = rng.normal(size=uv.shape)
                record('half', uv+.5*noise, cams[1])
                record('noisy', uv+1.5*noise, cams[1])
                record('slip', uv+.5*noise, wrong)
    return {k:stats(v) for k,v in samples.items()}


def report(roots):
    assert len(roots)==2
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', source.snapshot.ROOT/'table.npz',
             source.snapshot.ROOT/'checkpoint.json', Path('scripts/experimental/tt18_view.py')}
    files.update(Path(m.__file__) for m in (job,camera_replay,source,source.snapshot,
                                           source.snapshot.body,transfer_audit))
    cases = [sample(root, i, files) for i,root in enumerate(roots)]
    for case in cases:
        print(case)
    def passes(case):
        clean = case['exact']
        half = case['half']
        return (clean['available']==9 and clean['degrees'][2]<1.e-6 and
                half['available']>=.9*half['n'] and half['degrees'][0]<1 and half['degrees'][1]<2)
    report = dict(cases=cases, passed=all(map(passes, cases)), cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):source.snapshot.digest(f) for f in files})
    print(report['passed'], report['cpu'])
    (ROOT/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__=='__main__':
    report(list(map(Path, sys.argv[1:])))
