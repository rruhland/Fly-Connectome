"""CL1531. Reverse the split, refit all controls, test odd and even components."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import signed_response as prior, signed_response_archive as archive
from . import signed_response_score as score, signed_response_state as state

ROOT = Path('artifacts/cl1531_signed_response_state')
LOCK = '7a4fa6cfa227d95b654511ee56dd585e25335d631a92239fb6c1a869d8f0f5bb'


def reverse_split():
    # Reuse the complete CL1526 manifest and trajectory checks. Discard the
    # original allocation before selecting tapes from the opposite archives.
    _, _, limits, pose, shift, first, sources = archive.load()
    games = archive.read(archive.GAMES)['games']
    practice, test = [], []
    for slot in range(4):
        for r in archive.read(archive.PRACTICE/f'training-{slot}.json.gz')['rows']:
            if r['game'] < archive.SPLIT:
                continue
            assert r['id'] in first['test_launches']
            game = games[r['game']]
            tick = game['requests'][r['leg']]['tick']
            ref = np.array(game['points'][0]['obs'][tick][3])
            practice.append(archive.Practice(ref, np.array(r['u']), np.array(r['q']),
                                             r['steps'], r['key'][2]*60))
        for r in archive.read(archive.TRANSFER/f'case-{slot}.json.gz')['rows']:
            if r['game'] >= archive.SPLIT:
                continue
            assert r['id'] in first['practice_launches']
            game = games[r['game']]
            tick = game['requests'][r['leg']]['tick']
            ref = np.array(game['points'][0]['obs'][tick][3])
            prefix = np.array(r['stock']['q'][0][:prior.ORIGIN+1])
            modes = ('stock', 'medium')
            test.append(archive.TestCue(r['game'], r['leg'], ref, np.array(r['commands']),
                                        prefix, np.array(r['key'][:6]),
                                        {m: np.array(r[m]['q']) for m in modes},
                                        {m: r[m]['steps'] for m in modes}))
    assert (len(practice), len(test)) == (first['test_cues'], first['practice_cues'])
    manifest = dict(practice=first['test_launches'], test=first['practice_launches'],
                    practice_cues=len(practice), test_cues=len(test))
    return practice, test, limits, pose, shift, manifest, sources


def gap_support(practice, limits):
    """Post-hoc diagnostic. How far did each predicted reference gap extrapolate?"""
    upper = np.full(5, -np.inf)
    for case in practice:
        stop = min(min(case.steps), int(np.ceil(case.arrival)))-1
        levels = prior.references(case.ref, case.rate[:, :stop], limits)
        gap = (levels[:, prior.ORIGIN+1:]-case.q[:, prior.ORIGIN:stop])/limits[0]
        upper = np.maximum(upper, gap.max(axis=(0, 1)))
    return upper


def add_forecasts(rows, cases, models, limits, pose, shift):
    index = {(c.game, c.leg): c for c in cases}
    for row in rows:
        case = index[row['game'], row['leg']]
        reads = np.array(row['reads'])
        levels = prior.references(case.ref, case.rate[:, :reads[-1]], limits)
        center, trajectories = {}, {}
        for name, response in models.items():
            q = response.predict(case.prefix, levels, limits[0])
            values = prior.measure(q, reads, case.forecast, pose, shift)
            row['forecasts'][name] = prior.contrasts(values).tolist()
            center[name] = values[0]
            trajectories[name] = q
        observed = prior.measure(case.labels['stock'][:1], reads, case.forecast, pose, shift)[0]
        row['state_center_errors'] = {k: (v-observed).tolist() for k, v in center.items()}
        # Diagnose the scored trajectories after prediction. Never feed the
        # held encoders back into the state model or change its clipping rule.
        actual = case.labels['stock'][:, :levels.shape[1]]
        row['exploratory'] = {}
        for name, path in dict(trajectories, measured=actual).items():
            gap = (levels[:, prior.ORIGIN+1:]-path[:, prior.ORIGIN:-1])/limits[0]
            err = abs(path[:, reads]-actual[:, reads])
            row['exploratory'][name] = dict(max_gap=gap.max((0, 1)).tolist(),
                                             max_abs_error=err.max((0, 1)).tolist())


def summarize(rows):
    if not rows:
        return None
    base = score.summarize(rows, 'stock')
    # CL1526's gate concerns a different hypothesis.
    del base['comparisons'], base['passes']
    games = np.array([r['game'] for r in rows])
    even = np.array([r['actual']['stock'][3] for r in rows])
    for name, values in base['scores'].items():
        pred = np.array([r['forecasts'][name][3] for r in rows])
        values['even_sign'] = [score.signs(even[:, :, j], pred[:, :, j], games, 1e-10)
                               for j in range(2)]
        values['even_by_launch'] = score.grouped(games, abs(pred-even).mean(1)).tolist()
    center = {k: np.array([r['state_center_errors'][k] for r in rows])
              for k in ('linear', 'hinges')}
    center['common'] = np.array([r['base_error'] for r in rows])
    base['center_mae'] = {k: score.grouped(games, abs(v).mean(1)).mean(0).tolist()
                          for k, v in center.items()}
    scores = base['scores']
    candidate = scores['hinges']
    passed = all(s['balanced'] is not None and s['balanced'] > .5 for s in candidate['sign'])
    passed &= all(a <= b for a, b in zip(candidate['mae'][2][:2],
                                         scores['diagonal']['mae'][2][:2], strict=True))
    base['even_comparisons'] = {}
    for name in ('diagonal', 'linear', 'zero'):
        other = np.array(scores[name]['even_by_launch'])
        gain = other-candidate['even_by_launch']
        fraction = gain.mean(0)/np.maximum(other.mean(0), 1e-15)
        omit = ((gain.sum(0)-gain.max(0))/(len(gain)-1) if len(gain) > 1 else np.zeros(3))
        base['even_comparisons'][name] = dict(improvement=fraction.tolist(),
                                               without_best=omit.tolist(),
                                               better=(gain > 0).sum(0).tolist(),
                                               worse=(gain < 0).sum(0).tolist())
        passed = passed and min(fraction[:2]) >= .1 and min(omit[:2]) > 0.
    base['passes'] = bool(passed)
    return base


def run():
    start = process_time()
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol) == LOCK
    practice, test, limits, pose, shift, manifest, sources = reverse_split()
    center, fits, support = archive.train(practice, limits)
    models, count = state.train(practice, limits)
    rows, windows = score.evaluate(test, limits, center, fits, pose, shift)
    add_forecasts(rows, test, models, limits, pose, shift)
    stock = summarize(rows)
    clean = summarize([r for r in rows if r['divergence'] is None])
    files = [*sources, protocol, Path(__file__),
             *[Path(m.__file__) for m in (state, archive, prior, score)]]
    pins = {str(p.resolve().relative_to(Path.cwd())): archive.digest(p) for p in files}
    result = dict(manifest=manifest, fit_rows=count, truncated=support['truncated'],
                  windows=windows, measures=score.MEASURES, effects=score.EFFECTS,
                  stock=stock, before_divergence=clean, rows=rows, passes=stock['passes'],
                  max_practice_gap=gap_support(practice, limits).tolist(),
                  pins=pins, cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
    print(count, windows, stock['center_mae'])
    for name, values in stock['scores'].items():
        print(name, np.array(values['mae'][2:]).round(4).tolist(),
              [r['balanced'] for r in values['sign']+values['even_sign']])
    print(result['passes'], result['cpu'])


if __name__ == '__main__':
    run()
