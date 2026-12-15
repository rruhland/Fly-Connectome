"""CL124. Compare shared action ceilings with residual-based context retrieval."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import load_memory as archive, load_score as score, local_gain
from .load_score import ACTIONS, OTHER, RAPID, digest
from .motion_memory import quantize

ROOT = Path('artifacts/cl124_overlap_response')
CONTROLS = ('previous', 'pooled', 'cold', *ACTIONS)


def opportunity(awards, launch):
    """Separate hindsight choices and one common hindsight choice per arrival."""
    separate = awards.any(2).sum(0)
    common = awards.sum(0).max(1)
    conflicts = separate > common
    omit = min(int(conflicts[launch != k].sum()) for k in set(launch))
    return dict(shared=int(common.sum()), separate=int(separate.sum()),
                fixed=awards.sum((0, 1)).tolist(), conflicts=np.flatnonzero(conflicts).tolist(),
                worst_omit=omit, room=bool(conflicts.sum() >= 3 and omit > 0))


def choices(public, practice):
    # Tape is the ordinary TT2051 plan available before any intervention.
    x = np.column_stack([quantize(public['q0'][:, :5]), public['ref'][:, :5], public['eta'],
                         public['tape'][:, :8].reshape(len(public['eta']), -1)])
    scale = np.maximum(.001, x[OTHER].std(axis=0))
    dist = np.square((x[RAPID, None]-x[None, OTHER])/scale).sum(2)
    neighbors = np.argsort(dist, kind='stable')[:, :16]
    counts = practice[:, neighbors].sum(2)
    return np.concatenate([counts, counts.sum(0, keepdims=True)]).argmax(2)


def steps(q0, encoder, refs):
    q = np.vstack([q0[:5], encoder])
    for t in range(1, 8):
        yield local_gain.packet(q[t-1], q[t], refs[t-1], refs[t]), q[t+1]


def train(public, session):
    bank = local_gain.Local()
    for i in OTHER:
        for obs, after in steps(public['q0'][i], session['encoder'][i, 0], session['ref'][i, 0]):
            bank.write(obs, after)
    return bank


def residual(banks, q0, encoder, refs):
    error = np.zeros(2)
    for obs, after in steps(q0, encoder, refs):
        predictions = np.stack([b.predict(obs) for b in banks])
        error += np.abs(predictions-quantize(after)).mean(1)
    return float((error[0]-error[1])*1000/7)


def play(picks, role, observe, labels=None):
    """Only the supplied control gets a session label. Observe the chosen action."""
    assert (role == 'supplied') == (labels is not None)
    state = 0.
    count = np.ones((2, len(ACTIONS)))
    actions, prior, evidence = [], [], []
    for i in range(picks.shape[1]):
        if role in ACTIONS:
            a = ACTIONS.index(role)
        elif role == 'cold':
            a = int((count[1]/count.sum(0)).argmax())
        elif role == 'supplied':
            a = picks[labels[i], i]
        elif role == 'pooled' or not state:
            a = picks[2, i]
        else:
            a = picks[int(state > 0), i]
        actions.append(int(a))
        prior.append(state)
        win, signal = observe(i, a, role in ('infer', 'previous'))
        count[int(win), a] += 1
        evidence.append(signal)
        state = signal + (.5*state if role == 'infer' else 0.)
    return np.array(actions), np.array(prior), np.array(evidence)


def recognition(values, labels):
    return dict(correct=int((values*(2*labels-1) > 0).sum()), ties=int((values == 0).sum()))


def run_order(labels, block, picks, observe, legal, paired):
    ii = np.arange(len(labels))
    results = {}
    for role in ('infer', 'supplied', *CONTROLS):
        actions, state, evidence = play(picks, role, observe, labels if role == 'supplied' else None)
        win = legal[labels, ii, actions]
        reliable = paired[labels, ii, actions]

        def total(ids):
            return dict(n=len(ids), legal=int(win[ids].sum()), paired=int(reliable[ids].sum()))

        stages = []
        for j in range(3):
            ids = ii[block == j]
            stages.append(dict(first=total(ids[:1]), early=total(ids[:5]), all=total(ids)))
        result = dict(total=total(ii), blocks=stages, actions=actions.tolist(), paired=reliable.tolist())
        if role in ('infer', 'previous'):
            result.update(before=recognition(state, labels), single=recognition(evidence, labels),
                          state=state.tolist(), evidence=evidence.tolist())
        results[role] = result
    carry = np.array(results['infer']['paired'])
    for r in results.values():
        other = np.array(r['paired'])
        r.update(infer_gained=ii[carry & ~other].tolist(), infer_lost=ii[other & ~carry].tolist())
    return results


def fixture(slots, launch, public):
    sessions = [score.load(i)[0] for i in slots]
    legal = np.stack([s['win'] for s in sessions])
    paired = np.stack([s['stress'].all(-1) for s in sessions])
    ceilings = {key: opportunity(y[:, RAPID], launch)
                for key, y in [('legal', legal), ('paired', paired)]}
    picks = choices(public, legal[:, OTHER])
    banks = [train(public, s) for s in sessions]
    block = archive.schedule(launch.tolist())
    orders = []
    for reverse in (0, 1):
        labels = (block % 2) ^ reverse

        def observe(i, action, estimate):
            s = sessions[labels[i]]
            signal = residual(banks, public['q0'][i], s['encoder'][i, action],
                              s['ref'][i, action]) if estimate else 0.
            return s['win'][i, action], signal

        orders.append(run_order(labels, block, picks, observe, legal, paired))

    total = {k: {metric: sum(order[k]['total'][metric] for order in orders)
                 for metric in ('legal', 'paired')} for k in orders[0]}
    carry = total['infer']
    passes = all(carry['paired'] >= total[k]['paired']+3 and carry['legal'] >= total[k]['legal']
                 for k in CONTROLS)
    passes &= all(order['infer']['total']['paired'] > order['pooled']['total']['paired']
                  for order in orders)
    passes &= sum(order['infer']['blocks'][2]['all']['paired'] -
                  order['pooled']['blocks'][2]['all']['paired'] for order in orders) >= 0
    return dict(ceilings=ceilings, orders=orders, total=total, behavioral=passes,
                advance=passes and ceilings['paired']['room'])


def report():
    start = process_time()
    cases = archive.base.ROOT/'cases.json'
    rows = archive.read(cases)['rows']
    for name in ('launch', 'prefix'):
        assert {r[name] for r in rows[:61]}.isdisjoint(r[name] for r in rows[61:])
    launch = np.array([r['launch'] for r in rows[:61]])
    public, _ = score.audit.load('original')
    for role in ('heavy', 'light'):
        other, _ = score.audit.load(role)
        for key in ('q0', 'ref', 'eta', 'tape'):
            np.testing.assert_array_equal(public[key], other[key])
    panels = dict(clamp=fixture((0, 1), launch, public), stand=fixture((2, 3), launch, public))
    files = [Path(__file__), ROOT/'PROTOCOL.md', cases, Path(archive.__file__), Path(score.__file__),
             Path(local_gain.__file__), Path(__file__).with_name('motion_memory.py'),
             *(score.ROOT/f'{i}.json' for i in range(4))]
    return dict(panels=panels, launch=launch.tolist(), block=archive.schedule(launch.tolist()).tolist(),
                advance=all(p['advance'] for p in panels.values()),
                pins={str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files},
                cpu=process_time()-start)


if __name__ == '__main__':
    result = report()
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    print(result['cpu'], result['advance'])
    for k, p in result['panels'].items():
        print(k, p['total'])
        for order in p['orders']:
            print(order['infer']['before'], order['infer']['single'],
                  [r['all']['paired'] for r in order['infer']['blocks']])
