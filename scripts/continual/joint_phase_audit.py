"""CL1636. Exploratory counterfactuals on the existing independent-phase interventions."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import joint_phase_score as score
from .joint_phase_score import NOVEL, OTHER, ROOT, phase, run, src, study, table, train, cpu

LOCK = "1d779e2d0640223a5624632b0aa9fc0d8d6af4abcc6248fc8bff380dc288de95"


def motion(e, p, event, key):
    tape = e['tape'].copy()
    tape[:, 1:4] = event['table'][key]['pitch']
    q = run.audit.archive.measured(p, tape)[:-1, 1:4]
    return study.receipts(tape, q, event['start'])


def audit(history, events, models, games, name):
    group = history[0]['r']['group']
    a, b = (score.condition(history[0], code, None) for code in (name, OTHER[name]))
    table_set = games[2 * group]
    trained = study.apply_table(study.table_receipts(a, table_set))
    controls = dict(carry=deepcopy(trained), frozen=deepcopy(trained), empty=phase.Response(),
                    wrong=study.apply_table(study.table_receipts(b, table_set)), recent=phase.Response())
    own = deepcopy(trained)
    output = []
    for e, event in zip(history, events, strict=True):
        assert event['seed'] == e['r']['seed'] and event['start'] == e['r']['start']
        row = dict(seed=event['seed'], panel=e['panel'], group=group, offer=event['offer'],
                   arm=name, choice=event['table']['carry']['choice'], probe=event['probe'])
        if event['start'] is not None:
            lo = event['start']
            visual = phase.optics(e['frames'][0])
            estimate = phase.values(models['all'], visual, own.evidence())
            assert estimate.argmax() == row['choice']
            own.learn(*motion(e, a, event, 'carry'))
            # The common comparison deliberately uses a different movement.
            du, enc = motion(e, a, event, 'base')
            x, y = phase.increments(du, enc)
            n = e['stop'] - lo
            assert 0 < n <= len(y)
            errors = {}
            for key, control in controls.items():
                pred = np.einsum('tij,ij->ti', x, control.coefficients())
                gap = abs(y - pred)[:n]
                errors[key] = [gap[:5].mean(), gap.mean()]
                if key == 'recent':
                    controls[key] = phase.Response()
                if key != 'frozen':
                    controls[key].learn(du, enc)
            row.update(values=estimate, errors=errors, active_steps=n)
        output.append(row)
    return output


def aggregate(rows, practice):
    # One row across response assignments, with no arm identity in the readout.
    n = len(NOVEL)
    assert len(rows) == 48 and all(len(group) == n for group in rows)
    for batch in rows:
        assert tuple(r['arm'] for r in batch) == NOVEL
        assert len({(r['seed'], r['panel'], r['group']) for r in batch}) == 1
        assert len({'errors' in r for r in batch}) == 1
    groups = np.array([batch[0]['group'] for batch in rows])
    values = np.array([[r['probe'] for r in batch] for batch in rows])
    chosen = np.array([[r['choice'] for r in batch] for batch in rows])
    active = np.array(['errors' in row[0] for row in rows])
    observed = values[active]
    prediction = np.array([[r['values'] for r in batch] for batch in rows if 'errors' in batch[0]])
    effect = observed - observed[:, :, :1]
    x = (prediction - prediction.mean(axis=1, keepdims=True))[:, :, 1:]
    y = (effect - effect.mean(axis=1, keepdims=True))[:, :, 1:]
    rank = (observed > np.take_along_axis(observed, chosen[active, :, None], axis=2)).sum(axis=2) + 1
    correspondence = dict(mean_product=(x * y).mean(), slope=(x * y).sum() / (x * x).sum(),
                          correlation=(x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()),
                          mean_best_tie_rank=rank.mean(), top_tied=(rank == 1).sum(),
                          improvable=(observed.max(2) > observed.min(2)).sum(),
                          below_top=(rank > 1).sum())

    def result(index):
        selected = np.broadcast_to(index, chosen.shape)
        h = np.take_along_axis(values, selected[..., None], axis=2)[..., 0]
        d = h - values[:, :, 0]
        return dict(hits=h.sum(), pairs=(h >= 2).sum(), gain=d.clip(min=0).sum(),
                    loss=(-d).clip(min=0).sum(), by_group=[h[groups == k].sum() for k in range(4)])

    training = np.array([r['hits'] for r in practice])
    earlier = training.sum(axis=(0, 1)).argmax()
    h = dict(unmodified=result(0), practice_index=earlier, practice=result(earlier),
             best_single=result(values.sum(axis=(0, 1)).argmax()),
             best_arm=result(values.sum(axis=0).argmax(axis=1)),
             best_arrival=result(values.sum(axis=1).argmax(axis=1)[:, None]),
             best_all=result(values.argmax(axis=2)))
    rotated = [result(np.roll(chosen, k, axis=1)) for k in range(n)]
    pooled = np.zeros_like(chosen)
    assigned = np.zeros_like(chosen)
    for k in range(4):
        training = values[groups != k].sum(axis=0)
        pooled[groups == k] = training.sum(axis=0).argmax()
        assigned[groups == k] = training.argmax(axis=1)
    cv = dict(pooled=result(pooled), matched=result(assigned),
              wrong=result(assigned[:, [NOVEL.index(OTHER[k]) for k in NOVEL]]),
              choices=assigned[::12], common=pooled[::12, 0])
    errors = {}
    for key in ('carry', 'frozen', 'empty', 'wrong', 'recent'):
        errors[key] = {}
        for tag, offers in [('first', (0,)), ('later', (1, 2, 3, 4, 5)), ('all', tuple(range(6)))]:
            selected = [r['errors'][key] for batch in rows for r in batch
                        if 'errors' in r and r['offer'] in offers]
            errors[key][tag] = np.mean(selected, axis=0)
    return dict(errors=errors, correspondence=correspondence, rotated=rotated, bounds=h, omitted=cv)


def main(dest=ROOT / 'audit.json.gz'):
    if dest.exists():
        raise FileExistsError(dest)
    protocol = ROOT / 'AUDIT.md'
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    fit = study.read(ROOT / 'fit.json.gz')
    screen = study.read(ROOT / 'results.json.gz')
    files = [Path(k) for k in screen['pins']]
    assert src.pins(files) == screen['pins']
    files += [Path(__file__), protocol, ROOT / 'results.json.gz']
    models = {k: {p: np.array(v) for p, v in raw.items()} for k, raw in fit['models'].items()}
    games, _ = table.requests(table.TEST)
    archive = {(s['group'], s['panel'], s['name']): s['events']
               for s in screen['rows'] if not s['surprise']}
    rows = []
    for history in train.histories(files, True):
        g, panel = history[0]['r']['group'], history[0]['panel']
        cases = [audit(history, archive[g, panel, key], models, games, key) for key in NOVEL]
        rows.extend(zip(*cases, strict=True))
    results = aggregate(rows, fit['rows'])
    carry = screen['stats']['primary']['table']['carry']
    assert results['rotated'][0]['hits'] == carry['isolated']
    assert results['rotated'][0]['pairs'] == carry['isolated_pairs']
    study.write(dest, dict(stats=results, rows=rows, pins=src.pins(files), cpu=cpu()))
    print(results, cpu())


if __name__ == '__main__':
    main()
