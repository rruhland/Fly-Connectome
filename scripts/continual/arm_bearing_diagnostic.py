"""CL837. Post-screen isolation. No model changes."""
import gzip
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch

import cv2
import numpy as np
from . import arm_bearing as actor, arm_bearing_study as study

ROOT = actor.ROOT


def generate():
    from . import gripper_reference as base
    observer = actor.Bearing(cv2.imread(str(actor.TEMPLATE)))
    body = base.Body()
    data = {k: [] for k in ('clutter', 'both', 'posture')}
    try:
        for seed in range(837501, 837525):
            args = list(study.draw(seed))
            rng = np.random.default_rng(seed+44000)
            dark, light = rng.uniform(57., 74.), rng.uniform(148., 196.)
            direction = rng.normal(size=3)
            offset = direction/np.linalg.norm(direction)*rng.uniform(.004, .007)
            posture = np.zeros(5)
            posture[[2, 4]] = rng.choice([-1., 1.], size=2)
            for name in data:
                pose = posture if name == 'posture' else np.zeros(5)
                altered = args.copy()
                if name == 'both':
                    altered[5] = light
                with patch.object(base, 'READY', base.READY+np.deg2rad(pose)):
                    frames = study.render(body, *altered, 5, dark=dark if name == 'both' else 35.,
                                          mount=offset if name == 'both' else np.zeros(3),
                                          clutter=name == 'clutter')
                data[name].append(dict(seed=seed, angle=args[2], posture=pose.tolist(),
                                       first=sha256(frames[0].tobytes()).hexdigest(),
                                       **study.evidence(observer, frames)))
            if seed == 837501:
                altered = args.copy()
                altered[5] = light
                frames = study.render(body, *altered, 5, dark=dark, mount=offset, clutter=True)
                cv2.imwrite(str(ROOT/'false.png'), frames[0])
                frames = study.render(body, *altered, 5, dark=dark, mount=offset)
                cv2.imwrite(str(ROOT/'matched.png'), frames[0])
    finally:
        body.close()
    raw = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
    (ROOT/'contrasts.json.gz').write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))


def report():
    raw = (ROOT/'contrasts.json.gz').read_bytes()
    data = json.loads(gzip.decompress(raw))
    model = json.loads((ROOT/'results.json').read_text())['models']
    rows, scores = {}, {}
    for k, sample in data.items():
        rows[k], scores[k] = study.summarize(sample, model)
    original = json.loads(gzip.decompress((ROOT/'observations.json.gz').read_bytes()))['panels']
    # Difference under clutter on the same arm. Per-patch contributions use
    # exactly the centered coordinates and coefficients in the observer.
    a, b = data['both'][0], original['combined'][0]
    assert a['seed'] == b['seed'] == 837501
    for record, name in ((a, 'matched'), (b, 'false')):
        image = cv2.imread(str(ROOT/(name+'.png')))
        assert sha256(image.tobytes()).hexdigest() == record['first']
    delta = np.subtract(b['bearing'], a['bearing'])
    contribution = delta*model['bearing']['coef']
    assert np.isclose(contribution.sum(), actor.predict(model['bearing'], np.array(b['bearing'])) -
                      actor.predict(model['bearing'], np.array(a['bearing'])))
    # Exploratory attribution on the accepted paired images. No correction applied.
    fresh = json.loads((ROOT/'results.json').read_text())['rows']['fresh']
    diffs = np.array([[pose['posture'][2], pose['posture'][4], r['bearing']-ref['bearing']]
                      for pose, r, ref in zip(data['posture'], rows['posture'], fresh, strict=True)
                      if r['used'] and ref['used']])
    beta = np.linalg.lstsq(diffs[:, :2], diffs[:, 2], rcond=None)[0]
    posture = dict(n=len(diffs), opposite=int(np.sum(np.sign(diffs[:, 2]) == -diffs[:, 0])),
                   elbow=float(beta[0]), wrist=float(beta[1]))
    return dict(hash=sha256(raw).hexdigest(), scores=scores, rows=rows, seed=a['seed'], posture=posture,
                relative_motion_delta=delta[:-4].reshape(-1, 2).tolist(),
                patch_delta=contribution[:-4].reshape(-1, 2).sum(axis=1).tolist(),
                geometry_delta=float(contribution[-4:].sum()))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    start = process_time()
    generate()
    out = report()
    (ROOT/'diagnostic.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    for k, s in out['scores'].items():
        print(k, s['used'], s['bearing'])
    print('Patch changes', out['patch_delta'])
    print('CPU', process_time()-start)
