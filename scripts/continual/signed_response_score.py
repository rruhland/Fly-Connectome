"""CL1526. Score fixed forecasts of signed movement on disjoint launches."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import signed_response as model, signed_response_archive as archive

ROOT = Path('artifacts/cl1526_signed_response')
LOCK = 'b37baba6189ee5ef12d89c7c2d1612d2dcfe1c09d972246074f00d77027b3139'
EFFECTS = ('positive', 'negative', 'odd', 'even')
MEASURES = ('speed_m_s', 'loft_deg', 'distance_mm')


def asymmetry(cases, limits):
    """Post-hoc audit of applied and measured changes through the last scored read."""
    examples, ratios = [], []
    for case in cases:
        stop = round(case.forecast[2]*model.HZ)
        if any(min(v) < stop for v in case.steps.values()):
            continue
        levels = model.references(case.ref, case.rate[:, :stop-1], limits)
        stock = case.labels['stock'][:, :stop]
        histories = []
        for z in (levels, stock):
            _, _, odd, even = model.contrasts(np.diff(z, axis=1))
            histories.append(dict(odd=np.linalg.norm(odd), even=np.linalg.norm(even),
                                  even_max=abs(even).max()))
        if all(r['odd'] > 1e-12 for r in histories):
            ratios.append([r['even']/r['odd'] for r in histories])
        if histories[0]['even_max'] < 1e-12 and histories[0]['odd'] > 1e-12:
            examples.append(dict(game=case.game, leg=case.leg, last=stop-1,
                                 commands=histories[0], encoders=histories[1],
                                 matches_medium=np.array_equal(stock, case.labels['medium'][:, :stop])))
    return dict(n=len(ratios), median_even_to_odd=np.median(ratios, axis=0).tolist(),
                mirror=examples)


def evaluate(cases, limits, center, responses, pose, shift):
    rows, unavailable = [], []
    clipped = 0
    for case in cases:
        reads = round(case.forecast[2]*model.HZ)+np.array([-2, -1])
        stop = int(reads[-1])+1
        if any(min(lengths) < stop for lengths in case.steps.values()):
            unavailable.append([case.game, case.leg])
            continue
        rates = case.rate[:, :stop-1]
        commands = np.diff(model.references(case.ref, rates, limits), axis=1)
        clipped += int(np.sum(abs(commands-rates*limits[0]) > 1e-12))

        def metrics(q):
            return model.measure(q, reads, case.forecast, pose, shift)

        forecasts = model.predict(case.prefix, commands, center, responses)
        predictions = {k: model.contrasts(metrics(q)).tolist() for k, q in forecasts.items()}
        # Predictions are complete before looking at any future encoder.
        actual = {k: model.contrasts(metrics(q)).tolist() for k, q in case.labels.items()}
        same = case.labels['stock'][:, :stop] == case.labels['medium'][:, :stop]
        different = np.flatnonzero(~same.all(axis=(0, 2)))
        divergence = int(different[0]) if len(different) else None
        base_error = metrics(forecasts['full'])[0]-metrics(case.labels['stock'])[0]
        rows.append(dict(game=case.game, leg=case.leg, reads=reads.tolist(),
                         divergence=divergence, base_error=base_error.tolist(),
                         forecasts=predictions, actual=actual))
    return rows, dict(unavailable=unavailable, clipped_joint_steps=clipped,
                      diverged_by_read=[sum(r['divergence'] is not None and
                                            r['divergence'] <= r['reads'][j] for r in rows)
                                        for j in range(2)])


def grouped(games, values):
    return np.stack([values[games == g].mean(0) for g in np.unique(games)])


def signs(truth, prediction, games, threshold):
    """Equal weight per launch with support for that sign, then per sign."""
    reports = []
    for direction in (1, -1):
        keep = direction*truth > threshold
        hits = direction*prediction > 1e-10
        rates = [hits[keep & (games[:, None] == g)].mean() for g in np.unique(games)
                 if (keep & (games[:, None] == g)).any()]
        reports.append(dict(n=int(keep.sum()), correct=int(hits[keep].sum()),
                            launches=len(rates), rate=np.mean(rates) if rates else None))
    balanced = np.mean([r['rate'] for r in reports]) if all(r['n'] for r in reports) else None
    return dict(positive=reports[0], negative=reports[1], balanced=balanced)


def summarize(rows, mode):
    if not rows:
        return None
    games = np.array([r['game'] for r in rows])
    truth = np.array([r['actual'][mode] for r in rows])
    summary = dict(cues=len(rows), games=np.unique(games).tolist(),
                   size=grouped(games, abs(truth).mean(2)).mean(0).tolist(),
                   scores={}, comparisons={})
    errors = {}
    for name in rows[0]['forecasts']:
        prediction = np.array([r['forecasts'][name] for r in rows])
        delta = abs(prediction-truth)
        mae = grouped(games, delta.mean(2))
        errors[name] = mae[:, 2]
        summary['scores'][name] = dict(
            mae=mae.mean(0).tolist(), odd_by_launch=mae[:, 2].tolist(),
            odd_by_read=grouped(games, delta[:, 2]).mean(0).tolist(),
            sign=[signs(truth[:, 2, :, j], prediction[:, 2, :, j], games, 1e-10)
                  for j in range(2)],
            substantial_sign=[signs(truth[:, 2, :, j], prediction[:, 2, :, j], games, cutoff)
                              for j, cutoff in enumerate((.02, .25))])
    sign = summary['scores']['full']['sign']
    passed = all(r['balanced'] is not None and r['balanced'] > .5 for r in sign)
    for name in ('diagonal', 'duplicate'):
        difference = errors[name]-errors['full']
        pooled = difference.mean(0)
        ratio = pooled/np.maximum(errors[name].mean(0), 1e-15)
        without_best = ((difference.sum(0)-difference.max(0))/(len(difference)-1)
                        if len(difference) > 1 else np.zeros_like(pooled))
        summary['comparisons'][name] = dict(
            improvement=ratio.tolist(), without_best=without_best.tolist(),
            better=(difference > 0).sum(0).tolist(), worse=(difference < 0).sum(0).tolist())
        passed = passed and (ratio[:2] >= .10).all() and (without_best[:2] > 0).all()
    summary['passes'] = bool(passed)
    return summary


def run():
    start = process_time()
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol) == LOCK
    practice, cases, limits, pose, shift, audit, sources = archive.load()
    center, responses, support = archive.train(practice, limits)
    rows, windows = evaluate(cases, limits, center, responses, pose, shift)
    stock = summarize(rows, 'stock')
    medium = summarize(rows, 'medium')
    clean = summarize([r for r in rows if r['divergence'] is None], 'stock')
    games = np.array([r['game'] for r in rows])
    base = np.array([r['base_error'] for r in rows])
    files = [*sources, protocol, Path(__file__), Path(archive.__file__), Path(model.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())): archive.digest(p) for p in files}
    result = dict(audit=audit, support=support, windows=windows, effects=EFFECTS,
                  measures=MEASURES, center_mae=grouped(games, abs(base).mean(1)).mean(0).tolist(),
                  stock=stock, medium=medium, before_divergence=clean,
                  passes=stock['passes'], rows=rows, pins=pins,
                  exploratory_symmetry=asymmetry(cases, limits),
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    for name, r in stock['scores'].items():
        print(name, r['mae'][2], [s['balanced'] for s in r['sign']])
    print(windows, 'pass', result['passes'], 'cpu', result['cpu'])


if __name__ == '__main__':
    run()
