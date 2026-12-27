"""CL1760. Allow model updates on every sample and vary their use during movement."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import strike_projection as matched
from .strike_projection import base, study, capture

ROOT = Path('artifacts/cl1760_strike_revision')
PRED = matched.SOURCE
MOVES = matched.ROOT/'results.json.gz'
SCHEDULES = ('active','held','early','late','once')
MODELS = ('reset','local')


def bind(x, y, mask):
    """Apply the response just read to the affected rows of the affine motor."""
    z = np.clip((y-.45)/.32,-1.5,1.5)
    x[:,mask,2::11] += x[:,mask,3::11]*z[:,None,:]
    x[:,mask,3::11] = 0.


def revisions(play, e, initial):
    f = e['r']
    p, = e['p']
    k, stop, cut = f['start'], e['stop'], e['cut']
    count = len(initial)
    if k is None:
        k = stop = cut = len(f['tape'])
    assert k <= cut <= stop
    boundary = cut-k
    x = np.repeat(base.fit.baseline(e)[None], count, axis=0)
    assert np.count_nonzero(x[:,:,4::11]) == 0 and np.count_nonzero(x[:,:,5::11]) == 0
    assert not x.reshape(count, stop-k, 35)[:,:,2:].reshape(count, stop-k, 3, 11)[:,:,:,2:].any()
    entry = initial[:,:24].reshape(count,3,8)[:,:,:3].sum(2)

    def drive(features):
        m = initial.copy()
        u, q = play(p, e, features, m, detail=True)
        return u, q[:,:,:3], q[:,:,3:6], m[:,:24]

    full = drive(x)
    held = x.copy()
    bind(held, entry, slice(None))
    late = x.copy()
    bind(late, entry, slice(boundary))
    delayed = drive(late)
    early, once = x.copy(), held.copy()
    if cut < stop:
        # The observation on this tick is already available. The two passes
        # implement exactly the previous common public prefix in each case.
        bind(early, full[2][:,cut], slice(boundary,None))
        once[:,boundary:] = x[:,boundary:]
        bind(once, delayed[2][:,cut], slice(boundary,None))
    out = [full, drive(held), drive(early), delayed, drive(once)]
    for i, j, n in ((2,0,cut+1),(3,1,cut),(4,3,cut+1)):
        np.testing.assert_array_equal(out[i][0][:,:n], out[j][0][:,:n])
        np.testing.assert_array_equal(out[i][1][:,:n], out[j][1][:,:n])
    return [np.concatenate(z) for z in zip(*out, strict=True)]


def validate(e, cmd):
    k, stop = e['r']['start'], e['stop']
    if k is None or stop < len(e['tape']):
        base.fit.motor.check_commands(e, cmd)
    else:
        assert abs(cmd).max() <= 34 and abs(cmd[:,:,1:4]-e['origin']).max() <= 34
        assert abs(np.diff(cmd, axis=1)).max() <= 8
        assert np.all(abs(np.diff(cmd[:,k-2:stop,1:4], n=2, axis=1)) <= e['x'][:, :1])


def grade(sim, e, cmd):
    p, = e['p']
    values = []
    for s in range(-6,7):
        h = sim(base.fit.timing.desynchronize(p,s), cmd, e['setup'])
        values.append([base.run.fit.prev.count(h, e['deadline'], mm) for mm in (45,50)])
    return np.array(values).transpose(1,0,2)


def one(play, sim, e, data, record):
    start = base.run.start(2)
    start[:,:24] = np.asarray(data['initial'])[[0,3]]
    u, q, body, final = revisions(play, e, start)
    validate(e, u)
    n, high = grade(sim, e, u)
    for j, stored in enumerate(('active','fixed')):
        old = record[stored]
        part = slice(2*j, 2*j+2)
        np.testing.assert_array_equal(u[part,:,1:4], old['pitch'][:2])
        for v, key in ((n,'phases'), (high,'high_phases')):
            np.testing.assert_array_equal(v[:,part], np.asarray(old[key])[:,:2])
    f, k, cut = e['r'], e['r']['start'], e['cut']
    if k is None:
        turns, issued, tail = [np.zeros(len(u),int)]*3
    else:
        turns, issued, tail = base.motion.motion(e,q,u)[1:]
    first = [next((j-cut for j,a in enumerate(cmd) if not np.array_equal(a, u[i%2,j])), None)
             for i,cmd in enumerate(u)]
    return dict(panel=data['panel'], seed=f['seed'], offer=f['offer'], start=k,
                cut=cut, stop=e['stop'], first=first, pitch=u[:,:,1:4].astype(int), final=final,
                hits=n[6], high=high[6], phases=n, high_phases=high, floor=n.min(0),
                strong=high.min(0), turns=turns, issued=issued, tail=tail)


def summarize(rows):
    hits = np.array([r['hits'] for r in rows])
    baseline = hits[:,np.arange(hits.shape[1])%2]
    delta = hits-baseline
    return dict(n=len(rows), peak=np.max([r['tail'] for r in rows], 0),
                gains=delta.clip(min=0).sum(0), losses=(-delta).clip(min=0).sum(0),
                lost=((baseline>0) & (hits==0)).sum(0), opening=(hits>0).sum(0),
                pairs=(hits>1).sum(0),
                changed=np.sum([[c is not None for c in r['first']] for r in rows], 0),
                **{k:np.sum([r[k] for r in rows],0)
                   for k in ('hits','high','floor','strong','turns','issued')})


def inputs():
    return [ROOT/'PROTOCOL.md', Path(__file__), PRED, MOVES, study.MARGIN, base.fit.FIT,
            *base.run.sources(), *(Path(m.__file__) for m in (base, study, matched,
            base.fit, base.fit.timing, base.fit.motor, base.motion, base.films, base.films.film))]


def episodes(files):
    inputs = []
    for path in (PRED, MOVES):
        d = json.loads(gzip.decompress(path.read_bytes()))
        assert base.src.pins(list(map(Path,d['pins']))) == d['pins']
        inputs.append(d['rows'])
    w = np.array(json.loads(base.run.BASE.read_bytes())['models']['free']['w'])
    for (panel,f,row), data, record in zip(study.streams(files), *inputs, strict=True):
        assert f['seed'] == data['seed'] == record['seed']
        assert data['panel'] == record['panel'] == panel
        p = np.asarray(f['params'])
        e = base.films.film.example(f, row, 'recent', w)
        e.update(p=[p], setup=base.fit.law.calibration('constant', p[109], 2., 0.))
        yield e, data, record


def write(root, data, files):
    data.update(pins=base.src.pins(files), cpu=capture.score.past.job.base.cpu())
    payload = json.dumps(data, default=lambda v:v.tolist(), allow_nan=False).encode()
    with (root/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(payload,mtime=0))


def main():
    files = inputs()
    with base.fit.runtime() as (play, sim):
        rows = [one(play, sim, e, data, record) for e,data,record in episodes(files)]
    labels = [a+'_'+b for a in SCHEDULES for b in MODELS]
    stats = {name:summarize(part) for name,part in [('all',rows), ('recent',rows[72:]),
             ('new',rows[120:]), ('first',[r for r in rows if not r['offer']])]}
    write(ROOT,dict(labels=labels,stats=stats,rows=rows),files)


if __name__ == '__main__':
    main()
