"""CL1445. Does slope information help a new direction of motion?"""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import affine_history_score as base, affine_support as model, phase_transfer

ROOT = Path('artifacts/cl1445_affine_support')
PREVIOUS = base.ROOT/'results.json'


def run(blocks, history):
    broad = json.loads(base.PRIOR.read_bytes())['broad']['mean']
    generic = phase_transfer.PRIOR[:8]
    shared = model.Calibrated(broad, generic)
    desks = {}
    out = {}
    for name, motions in blocks:
        source = name.split('_')[0]
        if source not in desks:
            desks[source] = model.Calibrated(broad, generic)
        isolated = desks[source]
        rows = []
        for (key, tape), ref in zip(motions, history[name], strict=True):
            shared.begin()
            isolated.begin()
            predictions, evidence = [], []
            for t, u, q in tape:
                pred = shared.tick(t, u, q, controls=True)
                pred['isolated'] = isolated.tick(t, u, q)
                predictions.append(pred)
                evidence.append(shared.evidence)
            r = base.measure(key, tape, predictions, ref)
            for m in ('all', 'early', 'onset', 'axes', 'found', 'false', 'held_found'):
                if r['scores']['local'][m] is not None:
                    np.testing.assert_allclose(r['scores']['local'][m], ref['scores']['local'][m],
                                               rtol=0., atol=1.e-10)
            info = np.array(evidence[:-1])
            r['support'] = {k:dict(below=int((v < 1).sum()), n=v.size,
                                    early=v[:5].tolist(), median=float(np.median(v)))
                            for k, v in zip(('state', 'command'), info.transpose(1, 0, 2), strict=True)}
            # Descriptive error decomposition only. The threshold is one exact match.
            actual = np.diff([q for _, _, q in tape], axis=0)
            errors = {k:abs(np.array([v[k] for v in predictions[:-1]])-actual)
                      for k in ('broad', 'slope', 'fixed', 'local')}
            r['by_support'] = {}
            for state in (False, True):
                for command in (False, True):
                    mask = ((info[:, 0] >= 1) == state) & ((info[:, 1] >= 1) == command)
                    label = f'state{int(state)}_command{int(command)}'
                    r['by_support'][label] = dict(n=int(mask.sum()),
                        absolute_sum={k:float(v[mask].sum()) for k, v in errors.items()})
            rows.append(r)
        out[name] = rows
    return out


def summarize(histories):
    stats = {}
    for key in [*histories[0], 'first_desk', 'first_sim']:
        rows = [[h[key[6:]][0]] if key.startswith('first_') else h[key] for h in histories]
        block = base.summarize(rows)
        # CL1440's helper reports local wins. Report calibrated wins here.
        for window in ('all', 'early', 'onset', 'first'):
            for method, values in block[window].items():
                for old in ('local_wins', 'local_losses', 'gain_excluding_best'):
                    del values[old]
                metric = 'all' if window == 'first' else window
                d = np.array([r['scores'][method][metric] - r['scores']['broad'][metric]
                              for group in rows for r in (group[:1] if window == 'first' else group)
                              if r['scores'][method][metric] is not None])
                values.update(broad_wins=int((d > 1.e-12).sum()), broad_losses=int((d < -1.e-12).sum()))
        stats[key] = block
    return stats


def gates(stats):
    def beats(methods):
        return all(stats['first_desk'][k]['broad']['mae'] < stats['first_desk'][k][m]['mae']
                   for k in ('all', 'early') for m in methods)
    return dict(training=beats(('generic', 'zero')), sharing=beats(('isolated',)),
                advance=all(stats[s]['all']['broad']['mae'] < stats[s]['all']['local']['mae']
                            for s in ('first_desk', *base.SOURCES)))


def main():
    start = process_time()
    prev = json.loads(PREVIOUS.read_bytes())
    files = {PREVIOUS, ROOT/'PROTOCOL.md', Path(__file__), Path(model.__file__), Path(base.__file__),
             Path(base.model.__file__), Path(phase_transfer.__file__), base.PRIOR, Path(base.roster.__file__)}
    groups, recordings = base.roster.inputs(files)
    assert recordings == prev['recordings']
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}
    for p in pins.keys() & prev['pins'].keys():
        assert pins[p] == prev['pins'][p]
    histories = []
    for g, group in enumerate(groups):
        blocks = base.roster.previous.blocks(*group, 1, False)
        histories.append(run(blocks, prev['orders']['table60_sim']['histories'][g]))
        print(g, process_time()-start, flush=True)
    stats = summarize(histories)
    data = dict(pins=pins, recordings=recordings, histories=histories, stats=stats,
                gates=gates(stats), cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    print(data['cpu'], data['gates'])
    for key in stats:
        print(key, {m:round(r['mae'], 5) for m, r in stats[key]['all'].items()})


if __name__ == '__main__':
    main()
