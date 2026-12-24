"""Post hoc CL896 audit using simulator-only projected rim points."""
import json
from pathlib import Path
from time import process_time
import numpy as np
from .empty_translation_score import ROOT, audit, direction, predict, job


def ideal(r):
    import cv2
    i = r['seed']-896000
    _, rig, _, angle, offset = job.configuration(i, r['panel'])
    camera = rig.table()
    move = job.motion(r['mode'], (0, -1, 1)[i%3])
    samples = []
    for stop in move['hold']:
        pose = move['trace'][stop-1]['steps'][-1][2:]
        # Nominal pitch projection at the last physics substep of the hold.
        rotation = job.unseen_mount.rotation(np.degrees(np.arcsin(pose[4])))
        tip = pose[:3]+rotation@offset
        blade = rotation@job.unseen_mount.rotation(angle)
        top = tip+.006*blade[:, 2]
        rim = camera.project(top+.076*job.camera.CIRCLE@blade[:, :2].T)
        center, (d, m), a = cv2.fitEllipse(rim.astype(np.float32))
        samples.append([[0, *center, a-90, d/2, m/2]]*5)
    return direction(move['sensors'], samples)


def report():
    start = process_time()
    files = {Path(__file__)}
    result = audit.load(ROOT/'results.json', files)
    rows = []
    for r in result['rows']:
        if r['panel'] not in ('nominal', 'shifted', 'wide'):
            continue
        v = ideal(r)
        y = predict(result[r['mode']]['model'], v['features'])
        rows.append(dict(seed=r['seed'], mode=r['mode'], panel=r['panel'], target=r['angle'],
                         measured=r['learned'], ideal=y, direct=v['direct']))
    d = dict(rows=rows, cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    (ROOT/'diagnostic.json').write_text(json.dumps(d, allow_nan=False)+'\n')
    print(d['cpu'], [r for r in rows if abs(r['measured']-r['target'])>2])


if __name__ == '__main__':
    report()
