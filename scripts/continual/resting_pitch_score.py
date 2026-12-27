"""CL1724. Practice on two old campaigns, evaluate three diverse simulated panels."""
import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from math import asin, cos, degrees, radians, sin
from pathlib import Path
from statistics import mean

from . import resting_pitch as fit

ROOT = Path('artifacts/cl1724_resting_pitch')
SOURCE = ROOT.parent / 'cl1699_paired_spin_drive/recent.json.gz'
OUT = ROOT / 'results.json.gz'
PRACTICE = {'1680':'cl1680_shared_opening/tree', '1684':'cl1684_opening_replication/tree'}
TEST = {'1693':'cl1693_response_trial/erase', '1705':'cl1705_ready_position_trial/prior',
        '1709':'cl1709_plant_switch/prior'}


def angle(setup, mount, measured):
    """Fast impact geometry for scoring, given stationary shoulder, elbow and wrist."""
    assert measured[0] == measured[-1] == 0.
    q = [x+radians(y) for x, y in zip(setup[:5], measured, strict=True)]
    assert setup[6:28:2] == [0.]*11
    # Only the two rotating basis vectors of the last joint have nonzero weights.
    h = cos(q[4])*setup[28] - sin(q[4])*setup[30]
    v = sin(q[4])*setup[28] + cos(q[4])*setup[30]
    y = -sin(q[0])*h + cos(q[0])*sin(sum(q[1:4]))*v
    return degrees(asin(y))+mount


def sensor(row):
    ticks = row['trace'][:10]
    n = sum(len(t['obs']['samples']) for t in ticks)
    lev = row['leveling']
    assert lev['stamp'] <= ticks[-1]['obs']['now']
    return fit.measure(row['x']['wrist'], row['cue']['estimate'], lev['raw'], lev['angle'],
                       ticks, row['detections'][:n])


def history(panel, source, g, geometry, cache, files, models=None):
    p = ROOT.parent / f'{source}-{g}.json.gz'
    files.add(p)
    rows = json.loads(gzip.decompress(p.read_bytes()))
    assert len(rows) == 7 and rows[-1]['level'] is None
    memory = fit.Memory()
    result = []
    for j, r in enumerate(rows):
        public = sensor(r)
        before = asdict(memory)
        estimates = memory.read(public)
        if models:
            estimates.update({k: fit.predict(public, v) for k, v in models.items()})
        # Nothing from the full current film is consumed until the predictions are fixed.
        observation = memory.finish(public, r['detections'])
        assert estimates == {**fit.Memory(**before).read(public),
                             **({k: fit.predict(public, v) for k, v in models.items()} if models else {})}
        if r['fall']:
            assert abs(observation['fall']-r['fall']['angle']) < 1.e-8
        target = angle(geometry, r['angle'], r['trace'][9]['measured'])
        if panel == '1693' and j < 6:
            reference = cache[r['seed']]
            assert reference[:31] == geometry[:31]
            assert abs(target-degrees(asin(reference[122]))) < 1.e-8
        result.append(dict(seed=r['seed'], panel=panel, camera=g, index=j, actual=target,
                           mount=r['angle'], public=asdict(public), estimates=estimates,
                           lesson=observation, n=len(before['refs'])))
    return result


def summary(rows):
    def compare(k):
        err = [abs(r['actual']-r['estimates'][k]) for r in rows]
        signs = [r['actual']*r['estimates'][k] > 0 for r in rows]
        return dict(mae=mean(err), worst=max(err), within=sum(e <= .5 for e in err),
                    correct=sum(signs), n=len(rows))
    return {k: compare(k) for k in rows[0]['estimates']}


def run():
    files = {SOURCE, ROOT/'PROTOCOL.md', Path(__file__), Path(fit.__file__),
             Path(fit.fall_vertical.__file__), Path(__file__).with_name('fast_impact.cpp')}
    cache = {r['seed']: r['params'] for r in json.loads(gzip.decompress(SOURCE.read_bytes()))['rows']}
    params = next(iter(cache.values()))[:31]
    training = [r for name, source in PRACTICE.items() for g in range(4)
                for r in history(name, source, g, params, cache, files)]
    def models(omit):
        pairs = [(fit.Rest(**r['public']), r['actual']) for r in training
                 if r['index'] < 6 and r['camera'] != omit]
        return {key:fit.fit(pairs, key) for key in ('wrist', 'paired')}
    base = models(None)
    groups = [models(g) for g in range(4)]
    data = []
    for g in range(4):
        model = {**base, **{'unseen_'+k:v for k,v in groups[g].items()}}
        for name, source in TEST.items():
            data.extend(history(name, source, g, params, cache, files, model))
    assert len(training) == 56 and len(data) == 84
    assert len({r['seed'] for r in training+data}) == 140
    cohorts = {'all':[r for r in data if r['index'] < 6],
               'first':[r for r in data if r['index'] == 0],
               'later':[r for r in data if 0 < r['index'] < 6],
               'hold':[r for r in data if r['index'] == 6]}
    stats = {}
    for key, records in cohorts.items():
        def sub(pred):
            z = [r for r in records if pred(r)]
            return summary(z) if z else {}
        stats[key] = dict(all=summary(records),
                          mild=sub(lambda r: abs(r['actual']) < .5),
                          large=sub(lambda r: abs(r['actual']) >= .5),
                          small_mount=sub(lambda r: abs(r['mount']) < .5),
                          panel={p:sub(lambda r: r['panel'] == p) for p in TEST},
                          omit=[sub(lambda r: r['camera'] != g) for g in range(4)])
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in sorted(files, key=str)}
    return dict(pins=pins, training=training, full=base, groups=groups, rows=data, stats=stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true')
    data = run()
    blob = json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    if parser.parse_args().record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(blob, mtime=0))
    elif gzip.decompress(OUT.read_bytes()) != blob:
        raise ValueError("Results differ")
    for which in ('first', 'later'):
        s = data['stats'][which]
        print(which)
        for k in s['all']:
            print(k, *(round(d[k]['mae'], 3) for d in [s['all'], *s['panel'].values(),
                                                       s['mild'], s['small_mount']]),
                  s['large'][k]['correct'], s['large'][k]['n'])


if __name__ == '__main__':
    main()
