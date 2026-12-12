"""Test whether an archive of successful practice repairs adds usable movements."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import tt1158_coached_archive as D

A, B, C = D.A, D.B, D.C
ROOT = Path('artifacts/tt1159_coached_transfer')
PLAN = ROOT / 'protocol.json'
TRIALS = ROOT / 'trials.json.gz'
SUMMARY = ROOT / 'summary.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = C.verify()
    p['pins'].update(A.pins([Path(__file__), D.LESSONS, D.SUMMARY, C.MOTOR, C.OPTICS, C.ORDER,
                             C.TRIALS, C.PLAN]))
    A.write(PLAN, dict(pins=p['pins'], radius=p['radius'],
        method='Exploratory after TT1157. Compare active 24 after coaching, only '
        'verified repairs, all paid natural responses, and all paid plus verified '
        'repairs. Measure optical coverage with at least one or five distinct launches '
        'and matched TT1105 transfers of the four nearest drives from distinct '
        'launches. Count first neighbor losses and overlap of motor availability. '
        'All approaches including every failed practice shot give a hypothetical '
        'upper bound for optical proximity alone. Hold every original +6 body, '
        'encoder feedback active, no time alignment or optical recomputation. '
        'Known historical labels. No live use of alternatives or training state.',
        decision='For a follow-up on teacher acquisition seek at least four net '
        'additional recoverable misses on the compact or full archive, no increase '
        'in nearest-choice losses for that comparison, and some net gain on both '
        'rosters. Report the compact and unlimited cases independently.'))


def group_masks(data, lessons):
    paid = data['paid']
    ids = np.arange(len(paid))
    repaired = np.isin(ids, lessons['rows'])
    return dict(active24=np.isin(ids, lessons['active'][:24]), repairs=repaired,
                natural=paid, enriched=paid|repaired, hypothetical=np.ones(len(ids), bool))


def nearest(distance, mask, episode):
    """One movement per measured launch, with four tries per arrival."""
    idx = np.flatnonzero(mask)
    return np.stack([B.first_per_launch(idx[np.argsort(d[idx])], episode, 4) for d in distance])


def practice(inputs, rows, distance, masks, radius):
    paid = np.array([r['paid'] for r in rows])
    episode = inputs['episode']
    report = {}
    for name, mask in masks.items():
        counts = np.array([len(set(episode[mask & (d <= radius)])) for d in distance])
        report[name] = dict(responses=int(mask.sum()), launches=len(set(episode[mask])),
                            counts=counts.tolist(), stats={})
        for label, m in C.groups(rows):
            report[name]['stats'][label] = dict(
                one=int(np.sum((counts >= 1) & ~paid & m)),
                five=int(np.sum((counts >= 5) & ~paid & m)),
                win_one=int(np.sum((counts >= 1) & paid & m)))
    return report


def differences(rows, previous, current):
    paid = np.array([r['paid'] for r in rows])
    a, b = previous.any(2)[:,0], current.any(2)[:,0]
    out = {}
    for label, m in C.groups(rows):
        out[label] = dict(added=int((m & ~paid & b & ~a).sum()),
                          lost=int((m & ~paid & a & ~b).sum()),
                          extra_nearest_losses=int((m & paid & ~current[:,0,0]).sum()
                              - (m & paid & ~previous[:,0,0]).sum()))
    n = out['pooled']
    out['gate'] = n['extra_nearest_losses'] <= 0 and n['added']-n['lost'] >= 4 and all(
        out[k]['added'] > out[k]['lost'] for k in C.TAGS)
    return out


def run(core):
    p = A.load(PLAN)
    assert all(A.digest(f) == h for f,h in p['pins'].items())
    with np.load(A.PUBLIC) as f, np.load(D.LESSONS) as lessons:
        inputs, repairs = dict(f), dict(lessons)
    donors = np.load(A.MOTORS)
    assert np.all(~inputs['paid'][repairs['rows']])
    donors[repairs['rows']] = repairs['drive']
    rows = C.held()
    masks = group_masks(inputs, repairs)
    dist = cdist(np.array([r['key'] for r in rows]), inputs['key'])
    coverage = practice(inputs, rows, dist, masks, p['radius'])
    print({k:v['stats']['pooled'] for k,v in coverage.items()}, flush=True)
    order = {k:nearest(dist,mask,inputs['episode']) for k,mask in masks.items() if k!='hypothetical'}
    with np.load(C.ORDER) as saved:
        old = saved['active'][:,0]
    prev, logs = [], []
    labels = {k:[] for k in order}
    from . import tt1130_crossed_swings as X
    teacher = X.A
    arena = teacher.X.R._world(core)
    with teacher.H.U.Y.course(arena), teacher.H.S.C.NEAR.local.partner.enabled([]):
        sim = teacher.H.A.L.F.native.Rollout(arena, 1)
        targets = X.responses(sim)
        active = targets[C.TAGS[0]] + targets[C.TAGS[1]]
        old_rows = A.load(C.TRIALS)
        for i, (t, prior, r) in enumerate(zip(active, old_rows, rows, strict=True)):
            assert prior['source'] == t.name and prior['launch']==t.launch==r['launch']
            assert prior['original']==t.paid==r['paid']
            union = np.unique(np.concatenate([x[i] for x in order.values()]))
            y,_ = X.assess(sim, t, t, np.concatenate((t.drive[None], donors[union])))
            assert y[0] == t.paid
            repeated = dict(zip(prior['rows'], prior['legal'], strict=True))
            check = [j for j,k in enumerate(union) if k in repeated]
            assert all(repeated[union[j]] == y[j+1] for j in check)
            prev.append([repeated[j] for j in old[i]])
            logs.append(dict(source=t.name, rows=union.tolist(), legal=y[1:], repeated=len(check),
                             nearest={k:x[i].tolist() for k,x in order.items()}))
            for name, indices in order.items():
                labels[name].append(np.asarray(y[1:])[np.searchsorted(union, indices[i])])
    A.write(TRIALS, logs)
    arrays = {k:np.stack(v)[:,None,:] for k,v in labels.items()}
    score = C.motor_summary(rows, arrays)
    pair = dict(compact=differences(rows, np.array(prev)[:,None,:], arrays['active24']),
                full=differences(rows, arrays['natural'], arrays['enriched']))
    report = dict(protocol=A.digest(PLAN), trials=A.digest(TRIALS), stats=score, coverage=coverage,
                  comparisons=pair, original=len(logs), repeated=sum(r['repeated'] for r in logs),
                  attempts=sum(len(r['rows']) for r in logs), cpu=process_time())
    A.write(SUMMARY, report)
    print({k:v['pooled']['mean'] for k,v in score.items()}, pair, report['cpu'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--core', type=int, default=1)
    args = parser.parse_args()
    if not PLAN.exists():
        design()
    run(args.core)
