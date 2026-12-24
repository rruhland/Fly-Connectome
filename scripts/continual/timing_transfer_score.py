"""CL943. Compare previously practiced choices on disjoint smoother movements."""
from pathlib import Path
from time import process_time

import numpy as np

from . import timing_transfer as job, response_credit as policy
from .timing_transfer import ROOT, digest, load, worker


def inputs(files):
    records = [load(ROOT/f'case-{i}.json.gz', files) for i in range(4)]
    limits = np.array(records[0]['limits'])
    rows = sorted([r for d in records for r in d['rows']], key=lambda r: (r['game'], r['leg']))
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 137
    assert all(d['limits'] == limits.tolist() for d in records)
    for r in rows:
        batch = job.choices(np.array(r['tape']))
        assert job.prior.stamp(batch) == r['stamp']
        np.testing.assert_array_equal(batch[:, :6], np.repeat(batch[:1, :6], 4, axis=0))
        np.testing.assert_allclose(abs(np.diff(batch, axis=1, prepend=0., append=0.)).sum((1, 2)),
                                   r['variation'])
    prior = load(policy.ROOT/'results.json', files)
    practice, _ = policy.practice.load(files)
    launches = np.array([r['id'] for r in rows])
    seen = set(load(policy.job.ROOT/'results.json', files)['launch']) | set(practice['launch'])
    assert not set(launches) & (seen | set(prior['launch']))
    models = policy.motion.practice(practice['q'], practice['ref'])
    prefix = np.array([r['q'] for r in rows]).reshape(-1, 7, 5)
    ref = np.repeat([r['ref'] for r in rows], 4, axis=0)
    cmd = np.repeat([r['tape'][:6] for r in rows], 4, axis=0)
    x = policy.response(models, prefix, ref, cmd, limits).reshape(-1, 4, 4)
    act = policy.motion.choose(policy.motion.errors(models, prefix, ref, cmd, limits))
    rule = np.where(act == 0, 0, act-3).reshape(-1, 4)
    return rows, prior, x, rule, sum(d['cpu'] for d in records)


def grade(rows, prior, x, rule, switches):
    training, pay = np.array(prior['train']), np.array(prior['pay'])
    launches = np.array([r['id'] for r in rows])
    game = np.array([r['game'] for r in rows])
    award = np.array([r['outcome'] for r in rows])
    variation = np.array([r['variation'] for r in rows])
    i = np.arange(len(rows))
    choice = {}
    for k in policy.ROLES:
        streams = []
        for rotation in range(4):
            h = (rotation+(game//4 if switches else 0*game))%4
            def receipt(j, a):
                return award[j, h[j], a, 0]
            log = policy.play(training, pay, x[i, h], launches, rule[i, h], k, receipt)
            pick = np.array([r['pick'] for r in log])
            streams.append(pick)
        picks = np.stack(streams, axis=1)
        if switches:
            picks = np.take_along_axis(picks, (np.arange(4)[None, :]-game[:, None]//4)%4, axis=1)
        choice[k] = picks
    baseline = award[:, :, 0, 0]
    assert baseline[:, 0].sum() == 113
    stats = {}
    def selected(k):
        return award[i[:, None], np.arange(4)[None, :], choice[k]]
    for k, pick in choice.items():
        y = selected(k)
        won, stable = y[:, :, 0], y.all(2)
        delta = selected('carry')[:, :, 0].astype(int)-won
        best = max([0]+[int(delta[game == j].sum()) for j in range(24)])
        stats[k] = dict(legal=int(won.sum()), stable=int(stable.sum()), by_body=won.sum(0).tolist(),
            robust=stable.sum(0).tolist(), saved=(won & ~baseline).sum(0).tolist(),
            lost=(~won & baseline).sum(0).tolist(), without_best=int(delta.sum())-best,
            moves=int((choice['carry'] != pick).sum()), variation=float(variation[i[:, None], pick].mean()))
    a = stats['carry']
    def beats(k, gain):
        return a['legal'] >= stats[k]['legal']+gain and a['stable'] >= stats[k]['stable']
    strongest = max(policy.ROLES[-4:], key=lambda k: (stats[k]['legal'], stats[k]['stable']))
    return dict(stats=stats, choices={k: v.tolist() for k, v in choice.items()},
        transfer=beats(strongest, 1) and beats('rule', 1), stock=a['lost'][0] <= 1,
        smooth=a['variation'] <= 1.1*stats['lead0']['variation'],
        update=all(beats(k, 2) for k in ('fixed', 'reset', 'cold')) and stats['fixed']['without_best'] > 0)


def main():
    start = process_time()
    files = {Path(__file__), Path(job.__file__), Path(policy.__file__), Path(policy.motion.__file__),
             Path(policy.motion.dynamics.__file__), Path(policy.practice.__file__)}
    rows, prior, x, rule, cpu = inputs(files)
    result = {}
    for name, switches in [('separate', False), ('switch', True)]:
        result[name] = z = grade(rows, prior, x, rule, switches)
        print(name, z['transfer'], z['update'], z['stock'], z['smooth'])
        for k, v in z['stats'].items():
            print(k, v['legal'], v['stable'], v['by_body'], v['lost'], round(v['variation'], 3))
    worker._write(ROOT/'results.json', dict(**result, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
