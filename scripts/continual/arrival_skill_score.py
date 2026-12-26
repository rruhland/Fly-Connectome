"""CL1527. Reissue the trained rate readout and matched identification controls."""
import json
from pathlib import Path

import numpy as np

from . import arrival_skill_run as fit
from .arrival_skill_run import ROOT, ROLES, STRESS

THRESHOLDS = (.035, .04, .045, .05, .055)


def clips(ex, command):
    r, o = ex['r'], ex['origin']
    start, stop = r['start'], r['stop']
    x = command[start-2:stop, 1:4]
    limit = np.where(np.arange(start, stop) < r['k'], 7, 4)
    abrupt = abs(np.diff(x, n=2, axis=0)) > limit[:, None]
    assert np.max(abs(x)) <= 34 and np.max(abs(x-o)) <= 34
    assert np.max(abs(np.diff(x, axis=0))) <= 8
    assert np.all(~abrupt | (abs(x[2:]) == 34) | (abs(x[2:]-o) == 34))
    return int(abrupt.any(1).sum())


def run(ex, sim, w):
    r = ex['r']
    p = np.array(r['params'])
    deadline = (r['stop']+p[107])/30
    u = fit.controls(ex, np.tile(w, (len(ROLES), 1)), np.arange(len(ROLES)))
    np.testing.assert_array_equal(u[0], r['commands'][0])
    if ex['ratio'] >= fit.actor.LIMIT:
        assert np.all(u == u[:1])
    h = fit.play(sim, r, u)
    assert (h[:, :, 0, :] == h[:, :1, 0, :]).all()
    n = fit.powered(h, deadline)
    assert n[0, 0] == len(list(filter(lambda k: k, np.cumprod(
        [v > .05 and z >= .045 and t < deadline for v, z, _, t, _ in r['checks'][0][1:]]))))
    motion = []
    for cmd in u:
        score = fit.audit.motion(p, cmd, r['start'], r['stop'])
        score['clips'] = clips(ex, cmd)
        motion.append(score)
    return dict(panel=ex['panel'], group=r['group'], offer=r['offer'], seed=r['seed'],
                cue=ex['cue'], ratio=ex['ratio'], weak=bool(p[109] == .62), deadline=deadline,
                taps=ex['taps'].tolist(), error=ex['error'].tolist(), hits=n.tolist(),
                thresholds=[fit.powered(h[0], deadline, z).tolist() for z in THRESHOLDS],
                motion=motion, contacts=h[0, :, :5].tolist(),
                pitch=u[:, ex['cue']:r['stop'], 1:4].astype(int).tolist())


def report(rows):
    runs = np.array([r['hits'] for r in rows])
    nominal = runs[:, 0]
    weak = np.array([r['weak'] for r in rows])
    offer = np.array([r['offer'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    delta = nominal-nominal[:, :1]
    error = np.abs([r['error'] for r in rows])
    up = np.array([r['contacts'] for r in rows])[:, :, 2]
    common = weak & (up[:, :, 3] > 0).all(1)
    motion = []
    for i in range(len(ROLES)):
        values = [r['motion'][i] for r in rows]
        m = dict(clips=sum(v['clips'] for v in values),
                 hold=float(np.median([v['hold_deg'] for v in values])),
                 worst=max(v['hold_deg'] for v in values))
        for key in ('issued', 'measured'):
            m[key] = {a: float(np.median([v[key][a] for v in values]))
                      for a in ('speed', 'jerk_per_speed', 'path_deg')}
            for a in ('reversals', 'rapid', 'axis_turns'):
                m[key][a] = np.sum([v[key][a] for v in values], axis=0).tolist()
        motion.append(m)
    hits = runs.sum(0)
    pairs = (runs[weak] >= 2).sum(0)
    lost = ((nominal[:, :1] > 0) & (nominal == 0)).sum(0)
    lost_pair = ((nominal[weak, :1] >= 2) & (nominal[weak] < 2)).sum(0)
    proceed = bool(pairs[0, 1] >= pairs[0, 0]+2 and not lost_pair[1] and
                   hits[0, 1] > max(hits[0, 0], hits[0, 2]) and not lost[1] and
                   motion[1]['measured']['rapid'] <= motion[0]['measured']['rapid'] and
                   motion[1]['hold'] <= motion[0]['hold'] and (pairs[1:, 1] > pairs[1:, 0]).all())
    return dict(advance=proceed, n=len(rows), eligible=sum(r['ratio'] < fit.actor.LIMIT for r in rows),
                hits=hits.tolist(), counts=[(nominal >= k).sum(0).tolist() for k in (1, 2, 3, 4, 8)],
                median=np.median(nominal, axis=0).tolist(),
                weak_pairs=pairs.tolist(), weak_hits=runs[weak].sum(0).tolist(),
                lost_openings=lost.tolist(), lost_weak_pairs=lost_pair.tolist(),
                gain=np.maximum(delta, 0).sum(0).tolist(), loss=np.maximum(-delta, 0).sum(0).tolist(),
                first=nominal[offer == 0].tolist(),
                steps=[nominal[offer == i].sum(0).tolist() for i in np.unique(offer)],
                rooms=[nominal[groups == i].sum(0).tolist() for i in range(4)],
                thresholds=np.sum([r['thresholds'] for r in rows], axis=0).tolist(),
                error=error.mean((0, 2, 3)).tolist(), error_first=error[offer == 0].mean((0, 2, 3)).tolist(),
                common_third=int(common.sum()), third_mean=up[common].mean(0).tolist(), motion=motion)


def main():
    model = ROOT/'fit.json'
    master = json.loads(model.read_text())
    assert master['pins'] == fit.prefixes.pins([Path(p) for p in master['pins']])
    w = np.array(master['w'])
    files = [Path(__file__), model, fit.screen.PREFIX, Path(fit.audit.__file__),
             Path(fit.audit.archive.__file__), Path(fit.audit.archive.motion.__file__)]
    doc = dict(roles=ROLES, spin=STRESS, thresholds=THRESHOLDS)
    with fit.ref.fork.runtime() as sim:
        for key in ('practice', 'screen'):
            cases = list(fit.examples(files, evaluate=key == 'screen'))
            check = fit.ref.fork.verify(sim, [ex['r'] for ex in cases])
            rows = [run(ex, sim, w) for ex in cases]
            info = report(rows)
            print(key, info, flush=True)
            if key == 'screen':
                assert info['n'] == 24 and info['hits'][0][0] == 26
            doc[key] = dict(proof=check, rows=rows, summary=info)
    doc.update(pins=fit.prefixes.pins(files), cpu=fit.ref.job.cpu())
    with (ROOT/'results.json').open('x') as f:
        json.dump(doc, f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
