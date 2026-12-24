"""CL805. Register public scene features before recalling a flight vertical."""
from base64 import b64decode, b64encode
from hashlib import sha256
import json
from math import atan2, degrees
from statistics import mean, median
from time import process_time
from unittest.mock import patch

import numpy as np
from . import scene_vertical as study, learned_ready_score as audit

ready, sim = study.ready, study.sim
ROLES = ('bank', 'latest', 'first', 'raw', 'reversed', 'previous', 'pooled', 'reset')


def pack(a):
    return b64encode(a.tobytes()).decode('ascii')


def features(image):
    import cv2
    # Exclude the lower part of the scene where the paddle is visible.
    gray = cv2.cvtColor(image[:image.shape[0]//2], cv2.COLOR_BGR2GRAY)
    detector = cv2.ORB_create(nfeatures=550, fastThreshold=10, edgeThreshold=14)
    points, desc = detector.detectAndCompute(gray, None)
    if desc is None or len(points) < 12:
        return None
    xy = np.array([k.pt for k in points], dtype='<f4')
    return dict(size=list(gray.shape[::-1]), xy=pack(xy), desc=pack(desc))


def register(old, new):
    import cv2
    if old is None or new is None:
        return None
    def keys(f):
        return np.frombuffer(b64decode(f['desc']), np.uint8).reshape(-1, 32)
    def xy(f):
        return np.frombuffer(b64decode(f['xy']), '<f4').reshape(-1, 2)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    pairs = [m for m in matcher.match(keys(old), keys(new)) if m.distance <= 60]
    if len(pairs) < 12:
        return None
    src = xy(old)[[m.queryIdx for m in pairs]]
    dst = xy(new)[[m.trainIdx for m in pairs]]
    mat, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                      ransacReprojThreshold=2.5, maxIters=1000, confidence=.995)
    if mat is None or not np.isfinite(mat).all() or mask.sum() < max(12, .30*len(pairs)):
        return None
    valid = mask.ravel() > 0
    for loc, f in [(src, old), (dst, new)]:
        if np.any(np.ptp(loc[valid], axis=0) < np.array([.30,.22])*f['size']):
            return None
    if not .75 <= np.linalg.norm(mat[:, 0]) <= 1.3:
        return None
    return dict(inliers=int(mask.sum()), candidates=len(pairs),
                rotation=degrees(atan2(mat[1,0], mat[0,0])))


def observe(key, angle, level):
    # Capture the same decoded frames as the ellipse detector, once.
    frames = []
    stream = study.OPTICS.Stream
    original = stream.image
    def record(*args):
        im = original(*args)
        frames.append(im)
        return im
    with patch.object(stream, 'image', record):
        angles = ready.empty_view(key, angle, level)
    assert len(frames) == 5
    return angles, features(frames[0])


def recall(memory, current, angles):
    visual = median(angles) if angles else None
    def estimate(moments):
        return ready.old.Vertical(moments).read(visual)
    matches = []
    for i, entry in enumerate(memory):
        hit = register(entry['key'], current)
        if hit:
            matches.append(dict(hit, index=i))
    best = max(matches, key=lambda item:item['inliers'], default=None)
    predictions = dict.fromkeys(ROLES)
    if memory:
        predictions['previous'] = estimate(memory[-1]['moments'])
        predictions['pooled'] = estimate(np.sum([v['moments'] for v in memory], axis=0))
    if visual is not None:
        for m in matches:
            raw = estimate(memory[m['index']]['moments'])
            guess = raw - m['rotation']
            if m['index'] == len(memory)-1:
                predictions['latest'] = guess
            if m['index'] == 0:
                predictions['first'] = guess
            if m is best:
                predictions.update(bank=guess, raw=raw, reversed=raw+m['rotation'])
    return predictions, best


def learn(memory, current, trace):
    moments = ready.prior.update(trace, [0., 0.])
    if moments[1] <= 1.e-8:
        return memory
    return memory + [dict(key=current, moments=moments)]


def digest(memory):
    return sha256(json.dumps(memory, allow_nan=False, sort_keys=True).encode()).hexdigest()


def score(rows):
    out = dict(n=len(rows))
    for role in ROLES:
        vals = [r['predictions'][role] for r in rows]
        errs = [abs((v or 0.)-r['angle']) for v,r in zip(vals,rows,strict=True)]
        out[role] = dict(available=sum(v is not None for v in vals), mae=mean(errs),
                         within=sum(e<=1 for e in errs), maximum=max(errs))
    return out


def grade(rows):
    later = [r for r in rows if r['j'] not in (0,4)]
    sets = dict(all=rows, later=later, novel=[r for r in rows if r['j'] in (0,4)],
                restored=[r for r in rows if r['j']==7],
                changed=[r for r in later if r['j'] in (2,6,7,8,9)],
                unchanged=[r for r in later if r['j'] in (1,3,5)])
    scores = {k:score(r) for k,r in sets.items()}
    bygroup = [score([r for r in later if r['group']==g]) for g in range(4)]
    s, novel, back = scores['later'], scores['novel'], scores['restored']
    passed = (s['bank']['mae'] <= .6*s['reset']['mae'] and s['bank']['within']>=22
              and not novel['bank']['available'] and back['bank']['mae']<back['latest']['mae']
              and all(b['bank']['mae'] < b['reset']['mae'] for b in bygroup))
    return dict(scores=scores, bygroup=bygroup, passed=passed)


def report():
    import cv2
    cv2.setNumThreads(1)
    rows, groups, waits, hashes = [], [], [], {}
    blank = features(np.full((480,640,3),166,np.uint8))
    with patch.object(sim.motor.long_offer,'LAST',59), sim.play.engine(ready.SCRIPT) as engine:
        for g in range(4):
            path = study.path(g)
            hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
            memory = []
            for r,(key,level,angle,j,camera,room) in zip(sim.play.read(path),study.cases(g),strict=True):
                assert all(r[k]==v for k,v in key.items()) and r['role']=='reset'
                assert (r['level'],r['angle'],r['offer'])==(level,angle,j)
                with study.view(camera,room):
                    angles, current = observe(key,angle,level)
                    assert r['angles']==angles
                    predictions, best = recall(memory,current,angles)
                    assert register(current,blank) is None
                    view, prep = audit.validate(r,key,engine,[0.,0.])
                after = learn(memory,current,r['trace'])
                if level is None:
                    assert after==memory
                    waits.append(dict(seed=r['seed'],allowed=any(t['started'] for t in view['trace']),
                                      wrote=any(any(t['issued']) for t in view['trace']),**prep))
                    continue
                rows.append(dict(group=g,j=j,seed=r['seed'],angle=angle,predictions=predictions,
                                 before=digest(memory),length=len(memory),match=best,
                                 update=after[-1]['moments'] if len(after)>len(memory) else None))
                groups.append(dict(audit.panel_score.metrics(view),group=g,offer=j,**prep))
                memory = json.loads(json.dumps(after,allow_nan=False))
    return dict(grade(rows),rows=rows,groups=groups,hashes=hashes,waits=waits)


if __name__=='__main__':
    t=process_time()
    d=report()
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print(d['scores']['later'],d['scores']['restored']['bank'],d['passed'],process_time()-t)
