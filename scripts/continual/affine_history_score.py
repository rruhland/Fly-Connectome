"""CL1440. Interleaved local response on CL1430 public tapes, no simulator."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import affine_history as model, transfer_likelihood_score as roster
from . import infer_body, servo_state, feedback_motion, cross_axis

ROOT = Path('artifacts/cl1440_local_response')
MATCHED = ROOT.parent / 'cl1437_matched_transfer/results.json'
PRIOR = roster.table.profile.PRIOR
SOURCES = ('table_return', 'sim_return', 'desk_return')


def measure(key, tape, forecasts, comparison):
    actual = np.diff([q for _, _, q in tape], axis=0)
    assert key == comparison['key'] and len(actual) == comparison['n']
    u = np.array([u for _, u, _ in tape])
    active = np.flatnonzero(abs(u[:-1]).max(axis=1) > 1.e-8)
    ids = slice(active[0], active[0]+5) if active.size else None
    held = np.max(abs(np.diff(u[:-1], axis=0)), axis=1) < 1.e-8
    sharp = ((actual[1:]*actual[:-1] < 0)
             & (np.minimum(abs(actual[1:]), abs(actual[:-1])) >= model.COUNT))
    scores = {}
    for name in forecasts[0]:
        p = np.array([f[name] for f in forecasts[:-1]])
        e = abs(p - actual)
        calls = ((p[1:]*actual[:-1] < 0)
                 & (np.minimum(abs(p[1:]), abs(actual[:-1])) >= model.COUNT))
        scores[name] = dict(all=float(e.mean()), early=float(e[:5].mean()),
                            axes=e.mean(axis=0).tolist(),
                            onset=float(e[ids].mean()) if ids else None,
                            found=int((sharp & calls).sum()), false=int((~sharp & calls).sum()),
                            held_found=int((sharp & calls)[held].sum()))
    assert int(sharp.sum()) == comparison['turns']
    return dict(key=key, n=len(actual), turns=int(sharp.sum()), held=int(sharp[held].sum()),
                scores=scores)


def run(blocks, reference, primary):
    surface, separate = model.Surface(), {}
    if primary:
        memory = infer_body.Memory(json.loads(PRIOR.read_text())['broad'])
    frozen = None
    result = {}
    for name, motions in blocks:
        kind = name.split('_')[0]
        if kind not in separate:
            separate[kind] = model.Surface()
        assisted = separate[kind]
        if name == 'table_return':
            frozen = surface.n
        rows = []
        for (key, tape), ref in zip(motions, reference[name], strict=True):
            surface.begin()
            assisted.begin()
            if primary:
                memory.begin()
            predictions = []
            for t, u, q in tape:
                p = surface.tick(t, u, q, controls=True, frozen=frozen)
                p['isolated'] = assisted.tick(t, u, q)
                if primary:
                    p['cl1354'] = memory.tick(u, q)['recall']
                predictions.append(p)
            if primary:
                memory.finish()
            rows.append(measure(key, tape, predictions, ref))
        result[name] = rows
    return result


def summarize(groups):
    names = list(groups[0][0]['scores'])
    out = {}
    for k in ('all', 'early', 'onset', 'first'):
        rows = {}
        for name in names:
            history, deltas = [], []
            for group in groups:
                if k == 'first':
                    group = group[:1]
                key = 'all' if k == 'first' else k
                valid = [r for r in group if r['scores'][name][key] is not None]
                values = [r['scores'][name][key] for r in valid]
                weights = [r['n'] for r in valid] if k == 'all' else None
                history.append(float(np.average(values, weights=weights)))
                deltas.extend(r['scores'][name][key] - r['scores']['local'][key] for r in valid)
            d = np.array(deltas)
            rows[name] = dict(mae=float(np.mean(history)), histories=history,
                              local_wins=int((d>1.e-12).sum()), local_losses=int((d< -1.e-12).sum()),
                              n=len(d), gain_excluding_best=float(d.sum()-d.max()))
        out[k] = rows
    rows = sum(groups, [])
    out.update({key:sum(r[key] for r in rows) for key in ('turns', 'held')})
    out['calls'] = {name:{k:sum(r['scores'][name][k] for r in rows)
                          for k in ('found', 'false', 'held_found')} for name in names}
    return out


def screens(stats):
    def beats(methods, windows=('all',)):
        return all(stats[s][w]['local']['mae'] < stats[s][w][m]['mae']
                   for s in SOURCES for w in windows for m in methods)
    gates = dict(retention=beats(['uniform', 'constant', 'reset']), sharing=beats(['isolated']),
                 continued=beats(['frozen']), within=beats(['between']))
    if 'cl1354' in stats['table_return']['all']:
        gates['control_followup'] = beats(['cl1354'], ('all', 'early'))
    return gates


def main():
    start = process_time()
    files = {MATCHED, PRIOR, ROOT/'PROTOCOL.md', Path(__file__),
             *(Path(m.__file__) for m in (roster, model, infer_body, feedback_motion, cross_axis, servo_state))}
    groups, evidence = roster.inputs(files)
    ref = json.loads(MATCHED.read_text())
    assert ref['recordings'] == evidence
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}
    for p in pins.keys() & ref['pins'].keys():
        assert pins[p] == ref['pins'][p], p
    data = dict(recordings=evidence, pins=pins, orders={})
    for reverse in (False, True):
        k = 'table60_' + ('desk' if reverse else 'sim')
        histories = []
        for g, group in enumerate(groups):
            blocks = roster.previous.blocks(*group, 1, reverse)
            history = run(blocks, ref['runs'][k][g], not reverse)
            histories.append(history)
            print(k, g, round(process_time()-start, 2), flush=True)
        stats = {s:summarize([h[s] for h in histories]) for s in histories[0]}
        for s in SOURCES:
            print(s, {n:round(v['mae'],5) for n,v in stats[s]['all'].items()}, flush=True)
        data['orders'][k] = dict(histories=histories, stats=stats, screens=screens(stats))
    data['cpu'] = process_time()-start
    (ROOT/'results.json').write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    print(data['cpu'])


if __name__ == '__main__':
    main()
