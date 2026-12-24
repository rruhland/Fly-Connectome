"""CL884. Compare same-launch optimization with other launches' adjustments."""
from pathlib import Path
from time import process_time
import numpy as np

from . import motion_reuse as job
from .motion_reuse import ROOT, audit


def arrays(rows, mode):
    def matrix(name, width=0):
        missing = [np.nan]*width if width else np.nan
        return np.array([[[v if v is not None else missing for v in r[name]]
                          for r in item[mode]] for item in rows]).swapaxes(1, 2)
    return matrix('legal'), matrix('tick'), matrix('exit', 3)


def summarize(rows, mode):
    a, t, v = arrays(rows, mode)
    own = np.eye(len(a), dtype=bool)
    orig = a[:, :1, 0]
    speed = v[:, 1:, 0, 1]-v[:, :1, 0, 1]
    legal = a[:, 1:, 0]
    five = a[:, 1:].all(2)
    result = dict(original=int(orig.sum()))
    for group, mask in [('self', own), ('others', ~own)]:
        paired = speed[mask & np.isfinite(speed)]
        result[group] = dict(n=int(mask.sum()), contact=int(np.isfinite(t[:, 1:, 0][mask]).sum()),
                             legal=int(legal[mask].sum()), stable=int(five[mask].sum()),
                             displaced=int((mask & orig & ~legal).sum()),
                             paired=len(paired), forward=float(np.median(paired)),
                             faster=int((paired > 0).sum()),
                             openings=int((mask & legal).any(1).sum()),
                             robust=int((mask & five).any(1).sum()),
                             max_legal=int((mask & legal).sum(0).max()),
                             max_robust=int((mask & five).sum(0).max()))
    return result


def sensitivity(rows):
    a, tick, v = arrays(rows, 'medium')
    i = np.arange(len(rows))
    a, tick, v = (x[i, i+1] for x in (a, tick, v))
    losses = a[:, :1] & ~a[:, 1:]
    changed = abs(tick[:, 1:]-tick[:, :1]) > 1.e-8
    delta = v[:, 1:]-v[:, :1]
    summary = dict(legal=a.sum(0).tolist(), three=int(a[:, :3].all(1).sum()), five=int(a.all(1).sum()),
                   losses=losses.sum(0).tolist(), contact_lost=int((losses & ~np.isfinite(tick[:, 1:])).sum()))
    for label, group in [('same', ~changed), ('changed', changed)]:
        ok = a[:, :1] & group & np.isfinite(tick[:, 1:])
        d = delta[losses & ok & np.isfinite(delta).all(2)]
        summary[label] = dict(n=int(ok.sum()), lost=int((losses & ok).sum()), readable=len(d),
                              median=np.median(d, axis=0).tolist() if len(d) else None,
                              norm=float(np.median(np.linalg.norm(d, axis=1))) if len(d) else None)
    return summary


def report():
    start = process_time()
    files = {Path(__file__), Path(job.__file__), Path(audit.__file__)}
    lessons = audit.load(job.LESSONS/'results.json', files)['rows']
    rows, cpu = [], 0.
    for slot in range(4):
        run = audit.load(ROOT/f'case-{slot}.json.gz', files)
        old = audit.load(job.source.ROOT/f'case-{slot}.json.gz', files)
        cpu += run['cpu']
        for r, s in zip(run['rows'], [s for s in old['rows'] if s['leg']==0], strict=True):
            i = r['game']
            ref = lessons[i]
            assert r['key'] == ref['key'] == s['key'] and r['id'] == ref['id'] == s['id']
            for mode in job.source.LEVELS:
                assert r[mode][0]['exit'][0] == s[mode]['exits'][0]
                base = s[mode]['awards'][0]
                assert [h['legal'][0] and base[0] for h in r[mode][:3]] == base
            assert r['medium'][0]['exit'][i+1] == ref['exits'][1]
            own = ref['awards'][1]
            assert r['awards'][i+1][0] == own[0]
            assert [y and own[0] for y in r['awards'][i+1][:3]] == own
            rows.append(r)
    rows.sort(key=lambda r:r['game'])
    assert [r['game'] for r in rows] == list(range(24))
    assert len({r['id'] for r in rows}) == 24
    for mode in job.source.LEVELS:
        a, t, v = arrays(rows, mode)
        assert a.shape == (24, 25, 5) and a.dtype == np.bool_
        assert np.isfinite(t[a]).all() and np.isfinite(v[a]).all()
    result = {mode:summarize(rows, mode) for mode in job.source.LEVELS}
    result['sensitivity'] = sensitivity(rows)
    result['reuse_available'] = result['medium']['others']['robust'] >= 8
    print(result)
    result.update(cpu=cpu+process_time()-start, pins={str(f.resolve().relative_to(Path.cwd())):
                  audit.digest(f) for f in files})
    job.teacher.job.worker._write(ROOT/'results.json', result)


if __name__ == '__main__':
    report()
