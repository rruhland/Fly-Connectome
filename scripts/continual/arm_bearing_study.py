"""CL837. Offline rendering and matched evaluation. No launch or actuator."""
import gzip
from hashlib import sha256
import json
from time import process_time
import cv2
import numpy as np
from . import arm_bearing as actor

ROOT = actor.ROOT
PANELS = ('previous', 'fresh', 'paint', 'mount', 'combined', 'absent')
ROLES = ('bearing', 'lower', 'refit', 'frozen', 'zero')


def render(body, rig, sensor, angle, room, seed, light, jaw, shift,
           count, dark=35., mount=(0., 0., 0.), clutter=False, absent=False):
    from . import gripper_reference as base
    lens = rig.table()
    bg = base.scene_vertical.wall(lens, room)
    if clutter:
        rng = np.random.default_rng(seed+88000)
        for _ in range(32):
            center = tuple(map(int, rng.integers((0, 150), (215, 428))))
            axes = tuple(map(int, rng.integers((4, 4), (26, 16))))
            color = (int(rng.integers(23, 76)),)*3
            cv2.ellipse(bg, center, axes, rng.uniform(0., 180.), 0., 360., color, -1)
    if not absent:
        part = body.model.body('wrist_camera_mount')
        original = part.pos.copy()
        try:
            part.pos[:] = original+mount
            ids, visible = body.render(lens, jaw, shift)
        finally:
            part.pos[:] = original
        bg[visible] = np.where(body.dark[ids[visible], None], np.array([dark+1, dark, dark]), light)
    return list(base.frames(rig, sensor, bg, angle, seed, count))


def evidence(observer, images):
    from . import rigid_landmarks as old
    marks = [old.features(im) for im in images]
    valid = [(a, x) for a, x in marks if a is not None]
    prior = None
    if len(valid)*2 > len(images):
        a, x = zip(*valid)
        prior = (float(np.median(a)), np.median(x, axis=0).tolist())
    record = dict(prior=prior)
    for role, measurements in actor.summarize(observer, images).items():
        x = actor.collect(measurements)
        record[role] = None if x is None else x.tolist()
        record[role+'_match'] = measurements[0][1]
    return record


def draw(seed, training=False, previous=False):
    from . import rigid_landmarks as old
    rig, sensor, angle, light, jaw = old.base.random_view(seed, not training)
    rng = np.random.default_rng(seed+10000)
    if training:
        shift = (0., rng.uniform(-.018, .018), rng.uniform(-.009, .009))
        room = seed-837001+2500
    else:
        shift = old.pivot(angle)+[0., rng.uniform(-.015, .015), rng.uniform(-.006, .006)]
        room = seed-831501+1200 if previous else seed-837501+3000
    return (rig, sensor, angle, room, seed, light, jaw, shift)


def generate():
    from . import gripper_reference as base
    observer = actor.Bearing(cv2.imread(str(actor.TEMPLATE)))
    body = base.Body()
    train, data, previews = [], {}, {}
    try:
        for seed in range(837001, 837385):
            args = draw(seed, training=True)
            rng = np.random.default_rng(seed+44000)
            frames = render(body, *args, 1, dark=rng.uniform(29., 50.), mount=rng.uniform(-.0015, .0015, 3))
            train.append(dict(seed=seed, angle=args[2], **evidence(observer, frames)))
            if seed%64 == 0:
                print('Training', len(train), process_time(), flush=True)
        for panel in PANELS:
            previous = panel == 'previous'
            cases = range(831501, 831533) if previous else range(837501, 837525)
            data[panel] = []
            for seed in cases:
                args = list(draw(seed, previous=previous))
                rng = np.random.default_rng(seed+44000)
                dark, light = rng.uniform(57., 74.), rng.uniform(148., 196.)
                direction = rng.normal(size=3)
                offset = direction/np.linalg.norm(direction)*rng.uniform(.004, .007)
                paint = panel in ('paint', 'combined')
                if paint:
                    args[5] = light
                shift = offset if panel in ('mount', 'combined') else np.zeros(3)
                frames = render(body, *args, 5, dark=dark if paint else 35., mount=shift,
                                clutter=panel in ('combined', 'absent'), absent=panel == 'absent')
                row = dict(seed=seed, angle=args[2], grip=list(args[-1]), mount=shift.tolist(),
                           first=sha256(frames[0].tobytes()).hexdigest(), **evidence(observer, frames))
                data[panel].append(row)
                previews[panel, seed] = cv2.imencode('.png', frames[0])[1].tobytes()
            print('Captured', panel, process_time(), flush=True)
    finally:
        body.close()
    raw = json.dumps(dict(training=train, panels=data), allow_nan=False, separators=(',', ':')).encode()
    (ROOT/'observations.json.gz').write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    return previews


def fit(records):
    from . import rigid_landmarks as old
    prior = json.loads((old.ROOT/'results.json').read_text())
    models = {k: actor.fit([(r[k], r['angle']) for r in records]) for k in ('bearing', 'lower')}
    models['refit'] = old.base.fit([(r['prior'], r['angle']) for r in records if r['prior'] is not None])
    models['frozen'] = prior['models'][0]
    return models


def summarize(records, models):
    from . import gripper_reference as base
    rows = []
    for r in records:
        target = r['angle']
        scores = dict(zero=0.)
        for k in ('lower', 'bearing'):
            scores[k] = actor.predict(models[k], None if r[k] is None else np.asarray(r[k]))
        for k in ('refit', 'frozen'):
            scores[k] = 0. if r['prior'] is None else base.predict(
                models[k], (r['prior'][0], np.asarray(r['prior'][1])))
        rows.append(dict(seed=r['seed'], angle=target, used=r['bearing'] is not None,
                         lower_used=r['lower'] is not None, old_used=r['prior'] is not None,
                         match=None if r['bearing_match'] is None else r['bearing_match']['strength'],
                         **scores))

    def metrics(k):
        error = np.array([abs(r[k]-r['angle']) for r in rows])
        return dict(mae=float(error.mean()), within=int(sum(error <= 1.)), above_two=int(sum(error > 2.)),
                    worst=float(error.max()), worst_seed=rows[int(np.argmax(error))]['seed'])
    summary = {k: metrics(k) for k in ROLES}
    score = summary['bearing']
    used = sum(r['used'] for r in rows)
    summary.update(n=len(rows), used=used, lower_used=sum(r['lower_used'] for r in rows),
                   old_used=sum(r['old_used'] for r in rows))
    summary['passed'] = bool(used >= .90*len(rows) and score['within'] >= .75*len(rows)
                             and not score['above_two'] and score['mae'] < min(
                                 1., summary['zero']['mae'], summary['frozen']['mae']))
    return rows, summary


def replay():
    raw = (ROOT/'observations.json.gz').read_bytes()
    data = json.loads(gzip.decompress(raw))
    models = fit(data['training'])
    rows, scores = {}, {}
    for k, sample in data['panels'].items():
        rows[k], scores[k] = summarize(sample, models)
    scores['absent']['passed'] = scores['absent']['used'] == 0
    return dict(hash=sha256(raw).hexdigest(), template_hash=sha256(actor.TEMPLATE.read_bytes()).hexdigest(),
                models=models, rows=rows, scores=scores, passed=all(s['passed'] for s in scores.values()))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    start = process_time()
    previews = generate()
    out = replay()
    (ROOT/'model.json').write_text(json.dumps(out['models']['bearing'], indent=2, allow_nan=False)+'\n')
    (ROOT/'results.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    for panel, scores in out['scores'].items():
        s = scores['bearing']
        print(panel, scores['used'], s, scores['passed'])
        (ROOT/(panel+'.png')).write_bytes(previews[panel, s['worst_seed']])
    print('CPU', process_time()-start)
