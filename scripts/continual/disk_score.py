"""CL897. Evaluate angle predictions without passing any fixture label."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import disk_practice as learn, disk_capture as capture, empty_translation_score as old
from .disk_practice import ROOT, MODES
from .empty_translation_score import audit, job

LABELS = ('nominal', 'shifted', 'wide')
COUNT = 32768


def vector(views):
    stages = (views[0]+views[3], views[1], views[2])
    if min(map(len, stages)) < 3:
        return None
    return np.array([np.median(np.array(v)[:, 1:], axis=0) for v in stages])


def design(packets, mode, passive=False):
    modes = MODES if mode == 'both' else (mode,)
    return np.column_stack([learn.relative(packets[k], passive) for k in modes])


def practice():
    holds = {m:job.motion(m, 0)['sensors'][:3] for m in MODES}
    fits = {}
    for narrow in (True, False):
        x, y = learn.synthesize(COUNT, holds, narrow)
        for mode in (*MODES, 'both'):
            params = fits.setdefault(mode, {})
            params['narrow' if narrow else 'broad'] = learn.train(design(x, mode), y)
            if not narrow:
                params['passive'] = learn.train(design(x, mode, True), y)
    return fits


def read(data, mode, models, baseline):
    modes = MODES if mode == 'both' else (mode,)
    packets = {}
    result = dict(zero=0., prior=0., direct=0., passive=0., narrow=0., broad=0., used=False)
    for k in modes:
        views, sensors = data[k]
        v = vector(views)
        if v is None:
            return result
        packets[k] = v[None]
        r = old.direction(sensors, views)
        result['prior'] += old.predict(baseline[k]['model'], r['features'])/len(modes)
        result['direct'] += r['direct']/len(modes)
    result['used'] = True
    for method, fit in models.items():
        result[method] = float(learn.predict(fit, design(packets, mode, method == 'passive'))[0])
    return result


def grade(rows):
    n = len(rows)
    def score(k):
        err = abs(np.array([r['angle']-r[k] for r in rows]))
        return dict(mae=float(err.mean()), within=int(sum(err <= 1)), above=int(sum(err > 2)),
                    worst=float(err.max()), panel=[float(err[[r['panel']==p for r in rows]].mean()) for p in LABELS])
    scores = {k:score(k) for k in ('zero', 'prior', 'direct', 'passive', 'narrow', 'broad')}
    used = sum(r['used'] for r in rows)
    s = scores['broad']
    passed = (n == 36 and used >= 33 and s['within'] >= 27 and not s['above'] and
              max(s['panel']) < 1 and s['mae'] < min(scores[k]['mae'] for k in ('zero', 'passive', 'direct')))
    return dict(scores=scores, used=used, passed=passed)


def report():
    start = process_time()
    files = {Path(m.__file__) for m in (learn, capture, old, job, audit)} | {Path(__file__)}
    sets = [audit.load(ROOT/f'views-{slot}.json', files) for slot in range(4)]
    inputs = {}
    for j, (i, panel, mode) in enumerate(capture.cases()):
        r = sets[j%4]['rows'][j//4]
        assert (r['seed'], r['panel'], r['mode']) == (i+896000, panel, mode)
        assert r['sensors'] == job.motion(mode, r['sign'])['sensors']
        inputs.setdefault((r['seed'], panel, r['angle']), {})[mode] = r['views'], r['sensors']
    baseline = audit.load(old.ROOT/'results.json', files)
    assert len(inputs) == 36
    result = {}
    for mode, params in practice().items():
        rows = [dict(seed=seed, panel=p, angle=angle, **read(x, mode, params, baseline))
                for (seed, p, angle), x in inputs.items()]
        result[mode] = dict(rows=rows, models=params, **grade(rows))
        s = result[mode]
        print(mode, s['passed'], s['used'], {k:round(v['mae'], 3) for k,v in s['scores'].items()},
              s['scores']['broad'])
    result.update(n=COUNT, cpu=sum(d['cpu'] for d in sets)+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    print(result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
