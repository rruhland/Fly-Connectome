"""CL1631. Retrospective exposure and delivery audit of CL1624–27."""
from collections import Counter
from dataclasses import asdict, replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import pause_match_score as match, release_memory as memory

images, window = match.archive, match.timing
panel = images.panel
ROOT = Path('artifacts/cl1631_pause_timing')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def setup(g, second):
    # CL1626 changes gain before study.optics changes focal lengths and rolls.
    index = (g + int(second)) % 4
    rolls = (9., -13., 4., -7.) if second else (-10., 7., 12., -5.)
    mode = ('roll', 'slow')[(g + g//4) % 2]
    with panel.scene.view(index, 162400+g, rolls):
        rig, sensor = panel.scene.sim.motor.prior.rig_for(mode, True)
    if second:
        sensor = replace(sensor, gain=sensor.gain*(.96 if g % 3 else 1.06))
    assert sensor.samples == 11
    return sensor, dict(index=index, mode=mode, sensor=asdict(sensor),
                        side_f=rig.table_f, wrist_f=rig.wrist_f, roll=rolls[index],
                        shift=second and g >= 4)


def scenario(row):
    """Reconstruct timing for grading only. The event is not always a release."""
    seed, kind = row['seed'], row['kind']
    offer = (images.motion_case(seed-200, kind) if seed >= 162600
             else panel.Situation(seed, kind))
    # CL1626 renders swap30 with a perturbed drop path but grades a substitute.
    release = None if kind == 'swap30' else offer.release
    assert release == row['release']
    if release is None:
        assert row['deadline'] is None
    else:
        assert abs(release+offer.arrival-row['deadline']) < 1.e-12
    return offer


def reference(features, index, sensor, offer):
    item = features[index]
    point = item['support']
    stamp = item['stamp'] - point['age']
    end, = [i for i, f in enumerate(features[:index]) if abs(f['stamp']-stamp) < 1.e-10]
    frames = features[end-4:end+1]
    assert len(frames) == 5 and frames[-1]['stamp']-frames[0]['stamp'] <= .21
    marks = np.array([f['mark'] for f in frames])
    origin = np.median(marks, axis=0)
    assert np.ptp(marks[:, :2], axis=0).max() < .18*origin[2]
    np.testing.assert_allclose(origin, point['origin'], rtol=0, atol=1.e-8)
    stamps = [f['stamp'] for f in frames]
    samples = np.array([sensor.exposure(t) for t in stamps])
    assert (samples <= np.array(stamps)[:, None]).all()
    if offer.kind == 'hidden':
        for sample in samples.ravel():
            assert (offer.sample(sample).fingers is None) == (sample > 0.)
    return dict(stamps=stamps, after_zero=(samples > 0).sum(axis=1).tolist(),
                last_exposure=samples[-1].tolist(), stamp=item['stamp'], read=item['read'])


def crossed(history, first, second):
    if first is None or second is None:
        return False
    lo, hi = sorted((first, second))
    return any(r['lock'] and lo < r['gate']['read'] <= hi for r in history)


def inspect_case(row, sensor, scored, learned):
    assert (row['seed'], row['kind']) == (scored['seed'], scored['kind'])
    offer = scenario(row)
    for k in ('release', 'deadline'):
        assert scored[k] == row[k]
    times = {k:scored['times'][k] for k in ('ready','research','motion','full')}
    if learned is not None:
        assert (learned['seed'], learned['kind']) == (row['seed'],row['kind'])
        assert learned['t'] == times['motion']
        for k in ('both','raw_intersection','checked_intersection'):
            times[k] = scored['times'][k]
        for k in ('local','rotated'):
            score = learned['scores'][k]
            cue = learned['t'] if score is not None and score > 0 else None
            times[k] = cue
            times[k+'_intersection'] = match.both(cue, times['research'])
    refs = {}
    flight = window.Flight()
    last = -np.inf
    for i, f in enumerate(row['features']):
        assert last <= f['read'] and f['stamp'] <= f['read']
        # Side images require 9 ms processing and are consumed at 30 Hz.
        assert f['stamp'] + .009 <= f['read']
        assert abs(f['read']*30-round(f['read']*30)) < 1.e-10
        last = f['read']
        flight.read(f, f['stamp'] == row['ready_stamp'])
        for k in ('motion','full'):
            if k not in refs and flight.decided.get(k) is not None:
                assert times[k] == f['read']
                refs[k] = reference(row['features'], i, sensor, offer)
                assert 0 <= f['stamp'] - row['ready_stamp'] <= .080
    for k in ('motion','full'):
        assert flight.decided.get(k) == times[k]
    for gate in ('ready','research'):
        assert row[gate] == times[gate]
        if times[gate] is not None:
            assert [f['read'] for f in row['features']
                    if f['stamp'] == row[gate+'_stamp']] == [times[gate]]
    stale = []
    if learned is not None:
        for k, base in [('raw','ready'), ('checked','both'), ('local','local'), ('rotated','rotated')]:
            assert times[k+'_intersection'] == match.both(times[base], times['research'])
            if crossed(row['history'], times[base], times['research']):
                stale.append(k+'_intersection')
    return dict(seed=row['seed'],kind=row['kind'],release=row['release'],deadline=row['deadline'],
                times=times, refs=refs, crossed=stale)


def summary(rows, k, exclude_crossed=False):
    counts, lead = Counter(), []
    for row in rows:
        t = None if exclude_crossed and k in row['crossed'] else row['times'][k]
        result = window.score.grade(row, t)
        counts[result] += 1
        if result == 'timely':
            lead.append(1000*(row['deadline']-t))
    return dict(counts=[counts[c] for c in ('timely','late','false','silent')],
                median_ms=float(np.median(lead)) if lead else None,
                one_interval=sum(t >= 1000/30 for t in lead),
                fifty_ms=sum(t >= 50 for t in lead))


def contamination(rows):
    records = {}
    for k in ('motion', 'full'):
        records[k] = {}
        for kind in sorted({r['kind'] for r in rows}):
            group = [r for r in rows if r['kind'] == kind and k in r['refs']]
            refs = [r['refs'][k]['after_zero'] for r in group]
            records[k][kind] = dict(available=len(refs),
                last_after_zero=sum(v[-1] > 0 for v in refs),
                last_all_after_zero=sum(v[-1] == 11 for v in refs),
                previous_after_zero=sum(v[-2] > 0 for v in refs),
                first_after_zero=sum(v[0] > 0 for v in refs))
    return records


def run():
    files = [ROOT/'PROTOCOL.md', Path(__file__), Path('tests/test_pause_timing.py')]
    prior = panel.scene.sim.motor.prior
    files += [Path(m.__file__) for m in (match, memory, images, window, window.score,
              window.envelope, panel, panel.sense, panel.scene, panel.scene.study, prior,
              prior.study, panel.optics, panel.separation, panel.panel, images.offsets,
              panel.identity_gap, panel.support_relock)]
    def load(path):
        files.append(path)
        return json.loads(path.read_bytes())
    models = load(memory.ROOT/'results.json')
    learned = models['rows']
    result = {}
    for second, (source, study) in enumerate([(panel.ROOT,window.ROOT),(images.ROOT,images.ROOT)]):
        data = load(study/'results.json')
        scored = data['rows']
        pins = load(source/'results.json')['pins']
        rows, setups = [], []
        for g in range(8):
            path = source/f'room-{g}.json.gz'
            files.append(path)
            assert data['pins'][str(path)] == pins[str(path)] == models['pins'][str(path)] == digest(path)
            block = json.loads(gzip.decompress(path.read_bytes()))
            for p, h in block['pins'].items():
                if ':' not in p:
                    assert digest(Path(p)) == h, p
            cases = block['rows']
            if second and g == 0:
                assert cases.pop(0)['seed'] == 162407
            assert [r['kind'] for r in cases] == list(images.KINDS if second else panel.KINDS)
            assert len({r['prefix'] for r in cases}) == 1
            sensor, config = setup(g, bool(second))
            setups.append(config)
            for r in cases:
                assert r['sensor'] == config['mode'] and r['seed'] == 162400+200*second+g
                n = len(rows)
                rows.append(inspect_case(r, sensor, scored[n], learned[n] if second else None))
        assert len(rows) == len(scored) == (88 if second else 72)
        stats = {k:summary(rows,k) for k in rows[0]['times']}
        if second:
            for k in ('local', 'rotated'):
                for suffix, method in [('', 'only'), ('_intersection', 'intersection')]:
                    assert stats[k+suffix]['counts'] == models['stats']['prior'][k][method]['counts']
        same = {k:summary(rows,k,True) for k in stats if k.endswith('_intersection')}
        result[source.name] = dict(rows=rows, setups=setups, stats=stats, exclude_crossed=same,
                                   exposure=contamination(rows))
        if second:
            result[source.name]['ordinary_by_shift'] = {
                label:{k:summary([r for r in rows if (r['seed'] >= 162604) == shifted and
                                 r['kind'] in ('drop', 'retreat', 'nudge')], k)
                       for k in ('ready', 'motion', 'both')}
                for label, shifted in [('static', False), ('shifted', True)]}
    result['pins'] = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    return result


if __name__ == '__main__':
    result = run()
    result['cpu'] = process_time()
    with (ROOT/'results.json').open('x') as f:
        json.dump(result, f, allow_nan=False, separators=(',',':'))
        f.write('\n')
    print('CPU', result['cpu'])
