"""Score frozen archives against held historical flights with matched motor budgets."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import tt1156_active_collection as B

A = B.A
ROOT = Path('artifacts/tt1157_collection_transfer')
PLAN = ROOT / 'protocol.json'
ORDER = ROOT / 'nearest.npz'
OPTICS = ROOT / 'optical.json'
MOTOR = ROOT / 'summary.json'
TRIALS = ROOT / 'trials.json.gz'
TAGS = ['TT969+6', 'TT994+6']
HISTORICAL = [Path('artifacts/tt991_novel_transfer/protocol.json'),
              Path('artifacts/tt1021_unusual_referee/protocol.json')]
CROSSED = Path('artifacts/tt1130_crossed_swings/protocol.json')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    summary = A.load(B.SUMMARY)
    assert summary['protocol'] == A.digest(B.PLAN) and summary['indices'] == A.digest(B.SELECTED)
    study = A.load(B.PLAN)
    paths = [Path(__file__), *HISTORICAL, CROSSED, B.PLAN, B.SELECTED, B.SUMMARY]
    paths += [Path(b['f']) for f in HISTORICAL for b in A.load(f)['jobs']]
    registered = A.load(CROSSED)['pins']
    registered.update(study['pins'])
    registered.update(A.pins(paths))
    A.write(PLAN, dict(study, pins=registered))


def verify():
    p = A.load(PLAN)
    assert all(A.digest(f) == v for f,v in p['pins'].items())
    return p


def held():
    prior = A.load(A.SUMMARY)['points']
    ids = {v['launch'] for v in prior}
    prints = {v['fingerprint'] for v in prior}
    rows = []
    for name, path in zip(TAGS, HISTORICAL, strict=True):
        for b in A.load(path)['jobs']:
            pt = A.load(b['f'])['points'][b['j']]
            assert pt['shot']['id'] not in ids and A.finger(pt['shot']) not in prints
            for c in b['cases']:
                w = pt['windows'][c['k']]
                x = A.optics.views(np.array([w['ticks'][6]['x']]))[0]
                np.testing.assert_allclose(c['key'], x, atol=1.e-11, rtol=0)
                assert pt['credit'][c['k']]['legal'] == c['paid']
                rows.append(dict(tag=name, launch=pt['shot']['id'], leg=c['k'], key=c['key'], paid=c['paid']))
    assert [sum(r['tag']==t for r in rows) for t in TAGS] == [53, 77]
    return rows


def groups(rows):
    for label in [*TAGS, 'pooled']:
        mask = np.array([label == 'pooled' or r['tag'] == label for r in rows])
        yield label, mask


def distribution(y):
    return dict(mean=float(np.mean(y)), min=int(np.min(y)), max=int(np.max(y)),
                q05_50_95=np.quantile(y,[.05,.50,.95]).tolist())


def coverage(paid, counts):
    return dict(wins=len(paid)-int(np.sum(~paid)), faults=int(np.sum(~paid)),
                win_one=distribution((counts[paid]>=1).sum(0)),
                fault_one=distribution((counts[~paid]>=1).sum(0)),
                fault_five=distribution((counts[~paid]>=5).sum(0)))


def optics():
    p = verify()
    rows = held()
    y = np.array([v['paid'] for v in rows])
    with np.load(A.PUBLIC) as f:
        d = cdist(np.array([v['key'] for v in rows]), f['key'])
        paid = f['paid']
        episode = f['episode']
    stats, near = {}, {}
    with np.load(B.SELECTED) as selections:
        for name, repetitions in p['comparisons'].items():
            archive = selections[name]
            assert np.all(paid[archive]) and len(archive)>=repetitions
            assert all(len(set(episode[r])) == len(r) for r in archive)
            for budget in p['budgets']:
                idx = archive[:, :budget]
                within = (d[:, idx] <= p['radius']).sum(-1)
                results = {label: coverage(y[mask], within[mask]) for label,mask in groups(rows)}
                stats.setdefault(str(budget), {})[name] = results
                if budget == p['budgets'][0]:
                    pool = idx[:repetitions]
                    order = np.argsort(d[:, pool], axis=2)[:, :, :4]
                    near[name] = np.take_along_axis(pool[None], order, axis=2)
    np.savez_compressed(ORDER, **near)
    primary = stats[str(p['budgets'][0])]
    def covered(name, group):
        return primary[name][group]['fault_one']['mean']
    gate = all(covered('active',g)*2 >= primary['active'][g]['faults'] and
               covered('active',g) > covered('unusual',g) for g in TAGS)
    gate &= covered('active','pooled') >= 1.5*covered('uniform','pooled')
    report = dict(protocol=A.digest(PLAN), nearest=A.digest(ORDER), stats=stats, advance=gate, cpu=process_time())
    A.write(OPTICS, report)
    print({b:{n:[v[g]['fault_one']['mean'] for g in TAGS] for n,v in modes.items()}
           for b,modes in stats.items()}, gate, flush=True)


def motor_summary(rows, labels):
    paid = np.array([r['paid'] for r in rows])
    summary = {}
    for name, y in labels.items():
        summary[name] = {}
        for group, mask in groups(rows):
            wins, fails = mask & paid, mask & ~paid
            counts = dict(nearest_saved=y[fails, :, 0].sum(0).tolist(),
                          nearest_lost=(~y[wins, :, 0]).sum(0).tolist(),
                          possible=y[fails].any(2).sum(0).tolist(),
                          no_winning_drive=(~y[wins].any(2)).sum(0).tolist())
            counts['mean'] = {k: float(np.mean(v)) for k,v in counts.items()}
            summary[name][group] = counts
    return summary


def motor(core):
    p = verify()
    first = A.load(OPTICS)
    assert first['protocol']==A.digest(PLAN) and first['nearest']==A.digest(ORDER)
    archive = np.load(A.MOTORS)
    with np.load(ORDER) as f:
        near = dict(f)
    held_rows = held()
    from . import tt1130_crossed_swings as X
    teacher = X.A
    arena = teacher.X.R._world(core)
    logs, masks = [], {k:[] for k in near}
    with teacher.H.U.Y.course(arena), teacher.H.S.C.NEAR.local.partner.enabled([]):
        sim = teacher.H.A.L.F.native.Rollout(arena, 1)
        targets = X.responses(sim)
        active = targets[TAGS[0]] + targets[TAGS[1]]
        assert len(active) == len(held_rows)
        for i, (r,t) in enumerate(zip(held_rows, active, strict=True)):
            assert (r['launch'],r['leg'],r['paid'])==(t.launch,t.leg,t.paid)
            np.testing.assert_allclose(r['key'], t.key, rtol=0, atol=1.e-11)
            union = np.unique(np.concatenate([bank[i].ravel() for bank in near.values()]))
            issued = np.concatenate((t.drive[None], archive[union]))
            legal, separated = X.assess(sim, t, t, issued)
            assert r['paid'] == legal[0]
            logs.append(dict(launch=t.launch, leg=t.leg, source=t.name, original=legal[0],
                             rows=union.tolist(), legal=legal[1:], separated=separated[1:]))
            for name, bank in near.items():
                masks[name].append(np.asarray(legal[1:])[np.searchsorted(union, bank[i])])
            if (i+1)%25 == 0:
                print(i+1, sum(len(r['rows']) for r in logs), round(process_time(),1), flush=True)
    A.write(TRIALS, logs)
    scores = motor_summary(held_rows, {k:np.stack(v) for k,v in masks.items()})
    a,b = [scores[n]['pooled']['mean'] for n in ['active','uniform']]
    passed = a['possible'] >= b['possible']+4 and a['nearest_lost'] <= b['nearest_lost']
    out = dict(protocol=A.digest(PLAN), optical=A.digest(OPTICS), trials=A.digest(TRIALS),
               original_agreement=len(logs), unique=sum(len(v['rows']) for v in logs),
               slots=sum(np.size(v) for v in masks.values()), stats=scores,
               gate=passed, advance=passed and first['advance'], cpu=process_time())
    A.write(MOTOR, out)
    print({n:v['pooled']['mean'] for n,v in scores.items()}, passed, out['cpu'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stages', nargs='+', choices=['design','optics','motor'])
    parser.add_argument('--core', type=int, default=1)
    args = parser.parse_args()
    for stage in args.stages:
        if stage == 'motor':
            motor(args.core)
        else:
            globals()[stage]()
