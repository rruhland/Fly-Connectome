"""CL1756. Separate visible and initially invisible parts of motor learning."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import strike_lookup as study
from .strike_lookup import base, source, ref, capture

ROOT = Path('artifacts/cl1756_strike_projection')
SOURCE = study.ROOT/'results.json.gz'
MODES = ('reset', 'local', 'visible', 'orthogonal')


def split(reset, local):
    delta = (local-reset).reshape(3, 8)
    visible = np.zeros_like(delta)
    visible[:, :3] = delta[:, :3].mean(axis=1, keepdims=True)
    return np.stack([reset, local, reset+visible.ravel(), local-visible.ravel()])


def run(prior, f, row, e, play, sim, record, standard):
    bank = prior.propose(source.state(row, 'table', None, source.learned()))
    np.testing.assert_array_equal(bank[:,:24], record['initial'])
    w = split(bank[0,:24], bank[3,:24])
    initial = bank[:4].copy()
    initial[:,:24] = w
    p, = e['p']
    x = np.repeat(base.fit.baseline(e)[None], 4, axis=0)
    original, _ = play(p, e, x[:1], standard)
    np.testing.assert_array_equal(original[0], e['tape'])
    observed = np.array([r['encoder'] for r in row['trace'][16:]])/ref.STEP
    k, stop = f['start'], f['stop']
    mae = None
    if k is not None:
        end = min(k+5, stop, len(observed)-1)
        du = np.diff(original[0,k-1:end,1:4], axis=0)
        q = observed[k:end+1]
        mae = ref.errors(w, du, q).mean(1)
        np.testing.assert_array_equal(mae[:2], np.asarray(record['mae'])[[0,3]])
        prior.teach(bank[0,:24], du, q)
    scores = {}
    for role in ('active', 'fixed'):
        cmd, pos = play(p, e, x.copy(), initial.copy(), **({} if role == 'active' else dict(learning='fixed')))
        if role == 'active':
            np.testing.assert_array_equal(cmd[:2,:,1:4], np.asarray(record['pitch'])[[0,3]])
        else:
            np.testing.assert_array_equal(cmd[[0,1]], cmd[[3,2]])
        if k is None or stop < len(observed):
            base.fit.motor.check_commands(e, cmd)
        else:
            assert abs(cmd).max() <= 34 and abs(cmd[:,:,1:4]-e['origin']).max() <= 34
            assert abs(np.diff(cmd, axis=1)).max() <= 8
            assert np.all(abs(np.diff(cmd[:,k-2:stop,1:4], n=2, axis=1)) <= e['x'][:, :1])
        first = [next((i-k for i, a in enumerate(t) if not np.array_equal(a, cmd[0,i])), None)
                 for t in cmd]
        if first[3] is not None:
            assert first[3] >= 1
        if k is None:
            turns, issued, tail = [np.zeros(4, int)]*3
        else:
            turns, issued, tail = base.motion.motion(e, pos, cmd)[1:]
        grades = []
        for s in range(-6,7):
            h = sim(base.fit.timing.desynchronize(p,s), cmd, e['setup'])
            grades.append([base.run.fit.prev.count(h, e['deadline'], mm) for mm in (45,50)])
        n, high = np.array(grades).transpose(1,0,2)
        if role == 'active':
            for values, name in ((n,'phases'),(high,'high_phases')):
                np.testing.assert_array_equal(values[:,:2], np.asarray(record[name])[:,[0,3]])
        scores[role] = dict(mae=mae, pitch=cmd[:,:,1:4].astype(int), first=first,
                     changed=[int(d is not None) for d in first], phases=n, high_phases=high,
                     hits=n[6], high=high[6], floor=n.min(0), strong=high.min(0),
                     turns=turns, issued=issued, tail=tail)
    return scores


def main():
    files = [ROOT/'PROTOCOL.md', Path(__file__), Path(study.__file__), SOURCE,
             study.MARGIN, source.TRAIN, base.fit.FIT, *base.run.sources(),
             *(Path(m.__file__) for m in (base, source, ref, capture, base.fit, base.motion))]
    data = json.loads(gzip.decompress(SOURCE.read_bytes()))
    assert base.src.pins(list(map(Path, data['pins']))) == data['pins']
    w = np.array(json.loads(base.run.BASE.read_bytes())['models']['free']['w'])
    rows, prior = [], study.Memory()
    with base.fit.runtime() as (play, sim):
        for (name, f, row), record in zip(study.streams(files), data['rows'], strict=True):
            if not f['offer']:
                standard = base.run.start(1)
            assert name == record['panel'] and f['seed'] == record['seed']
            p = np.array(f['params'])
            e = base.films.film.example(f, row, 'recent', w)
            e.update(p=[p], setup=base.fit.law.calibration('constant', p[109], 2., 0.))
            outcome = run(prior, f, row, e, play, sim, record, standard)
            rows.append(dict(panel=name, seed=f['seed'], **outcome))
    stats = {role:{k:study.summary([r[role] for r in subset])
                   for k, subset in [('all',rows), ('recent',rows[72:]), ('new',rows[120:])]}
             for role in ('active','fixed')}
    output = dict(stats=stats, modes=MODES, rows=rows, pins=base.src.pins(files),
                  cpu=capture.score.past.job.base.cpu())
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(output, default=lambda x:x.tolist(),
                                        allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
