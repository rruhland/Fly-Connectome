"""CL1436 synthetic stationary camera comparison."""
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median
from time import process_time

import cv2
import numpy as np

from . import desk_cameras as cam, second_peak as review

ROOT = Path('artifacts/cl1436_second_peak')
G = 9.81


def frames(g, j):
    rng = np.random.default_rng(143600 + g)
    u = rng.uniform
    d, y, z = u(.52, .63), u(-.035, .035), u(.16, .20)
    rig = cam.Rig(table_at=(d, y, z), table_aim=(-1., -y/d, u(-.10, -.055)),
                  table_f=u(500, 585))
    sensor = cam.Sensor(gain=u(.82, 1.), quality=int(u(73, 95)), shutter=u(.012, .023),
                        samples=3)
    e1 = (.54, .61)[g % 2]
    sign = (-1 if (g//2)%2 else 1) * (-1 if j in (2, 3) else 1)
    e2 = round(e1 + .10*sign, 2) if j < 6 else 0.
    seed = 1436000 + 10*g + (j-2 if j in (2, 3) else j)
    rng = np.random.default_rng(seed)
    u = rng.uniform
    camera = cam.Stream(rig, sensor, False, seed)
    h, release = u(.19, .275), u(.28, .328)
    origin = np.array([u(-.012, .012), u(-.012, .012), .026])
    drift = np.array([u(-.024, .024), u(-.024, .024), 0.])
    a = sqrt(2*h/G)
    b = a + 2*e1*a
    c = b + 2*e2*e1*a
    assert np.linalg.norm((origin+c*drift)[:2]) < .076

    def sample(stamp):
        t = max(0., stamp-release)
        if t < a:
            height = h - .5*G*t*t
        elif t < b:
            height = .5*G*(t-a)*(b-t)
        elif t < c:
            height = .5*G*(t-b)*(c-t)
        else:
            height = 0.
        ball = origin + t*drift + height*cam.UP
        return cam.Frame(ball, np.zeros(3), np.eye(3), ball if t == 0 else None)

    # Same fixed duration for every law. Frame identity checked through last shared exposure.
    images = []
    for i in range(45):
        camera.index = i
        images.append(camera.image(.024*i, sample))
    prefix = sha256()
    for i, frame in enumerate(images):
        if sensor.exposure(.024*i)[-1] <= release + b:
            prefix.update(frame)
    return dict(g=g, j=j, e1=e1, e2=e2, seed=seed, prefix=prefix.hexdigest(),
                h=h, peak1=release+a*(1+e1)+sensor.age, peak2=release+b+e2*e1*a+sensor.age), images


def generate():
    rows = {24: [], 48: []}
    for g in range(8):
        for j in range(7):
            case, images = frames(g, j)
            for ms, group in rows.items():
                marks = list(review.passive_view.track(images[::ms//24]))
                value = review.observe(marks, ms/1000)
                group.append(dict(case, value=value, marks=marks))
        for group in rows.values():
            panel = group[-7:]
            for i in range(2):
                assert panel[i]['prefix'] == panel[i+2]['prefix']
            for row, prediction in zip(panel, review.forecast(r['value'] for r in panel), strict=True):
                row['prediction'] = prediction
        print(g, process_time(), flush=True)
    return rows


def scores(group):
    def measure(rows):
        seen = [r for r in rows if 'second' in r['value']]
        first = [r for r in rows if 'first' in r['value']]
        err = [abs(r['e2'] - r['value']['second']) for r in seen]
        signs = [(r['e2']-r['e1'])*(r['value']['second']-r['value']['first']) > 0 for r in seen]
        confident = [r for r in seen if (s := r['value']['limits']) and s[0]*s[1] > 0]
        right = sum((r['e2']-r['e1'])*r['value']['limits'][0] > 0 for r in confident)
        return dict(n=len(rows), opening=len(first), seen=len(seen), correct=sum(signs),
                    certain=len(confident), robust=right, median=median(err) if err else None,
                    first_median=median(abs(r['e1']-r['value']['first']) for r in first) if first else None)

    def compare(rows):
        errors = {k: [abs(r['prediction'][k]-r['e2']) for r in rows]
                  for k in ('current', 'latest', 'pooled')}
        differences = [a-b for a, b in zip(errors['current'], errors['latest'], strict=True)]
        return dict(n=len(rows), wins=sum(d > 0 for d in differences),
                    losses=sum(d < 0 for d in differences), **{k: mean(v) for k, v in errors.items()})

    rows = [r for r in group if r['j'] < 6]
    controls = [r for r in group if r['j'] == 6]
    pairs = [(rows[i]['value'], rows[i+2]['value'], rows[i]['e2']-rows[i+2]['e2'])
             for i in range(len(rows)) if rows[i]['j'] < 2]
    matched = [(a, b, change) for a, b, change in pairs if 'second' in a and 'second' in b]
    phases = dict(first=[0], repeat=[1, 3, 5], switch=[2], restore=[4], all=range(6))
    forecast = {k: compare([r for r in rows if r['j'] in js]) for k, js in phases.items()}
    omit = [compare([r for r in rows if r['g'] != g]) for g in range(8)]
    return dict(all=measure(rows), by_law={str(e): measure([r for r in rows if r['e2'] == e])
                                          for e in (.44, .51, .64, .71)},
                false=sum('second' in r['value'] for r in controls),
                same_opening=sum(a.get('first') == b.get('first') for a, b, _ in pairs),
                matched=len(matched), ordered=sum((a['second']-b['second'])*c > 0 for a, b, c in matched),
                forecast=forecast, omit=omit)


def main():
    cv2.setNumThreads(1)
    rows = generate()
    result = dict(rows=rows, summaries={ms: scores(group) for ms, group in rows.items()})
    app = review.passive_view
    files = [ROOT/'PROTOCOL.md', Path(__file__), Path('tests/test_second_peak.py')]
    files += [Path(m.__file__) for m in (review, cam, app, app.view, app.view.marks)]
    result.update(pins={str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
                        for p in files if p.is_file()}, cpu=process_time(), opencv=cv2.__version__,
                  numpy=np.__version__)
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False, default=float)+'\n')
    print(result['summaries'], result['cpu'])


if __name__ == '__main__':
    main()
