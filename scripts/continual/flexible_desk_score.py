"""CL714. Reissue every stored command and check all simulated motion and contacts."""
from hashlib import sha256
import json
import numpy as np
from . import flexible_desk as desk

ROOT = desk.ROOT


def verify(step, row):
    mode = row['role']
    world = desk.World(desk.optics.Rig() if row['flex'] else
                       desk.optics.Rig(pitch_gain=0., blade_gain=0., mount_gain=0.),
                       row['seed'], row['kind'])
    trace = row['trace']
    assert [line['t'] for line in trace] == list(range(-15, 46))
    last = np.zeros(5)
    for packet in trace:
        i = packet['t']
        result = step(mode if i == -15 else None, packet['packet'])
        assert result['issued'] == packet['u'] and packet['q'] == result['measured']
        assert result['stopped'] == packet['stopped']
        u = np.asarray(packet['u'])
        assert abs(u-last).max() <= 360*8/4096+1.e-10 and abs(u).max() <= 3
        if result['stopped'] or not result['started'] or mode == 'hold':
            assert np.array_equal(last, u)
        last = u
        world.advance(i, result['steps'])
    assert world.hits == row['contacts'] and world.end == row['end']
    def first(test):
        return next((r['t'] for r in trace if test(r)), None)
    assert first(lambda r: any(r['u'])) == row['write']
    assert first(lambda r: max(map(abs, r['q'])) >= .17) == row['motion']
    assert first(lambda r: r['stopped']) == row['expired']
    assert first(lambda r: r['packet'] and r['packet']['released']) == row['trigger']
    assert (max(abs(v) for r in trace[-5:] for v in r['q']) < .35) == row['settled']
    assert np.isclose(1000*world.rig.blade_gain*max(abs(r.flex) for r in world.frames),
                      row['peak_flex_mm'])
    assert row['active'] == next((i for i, h in enumerate(world.hits) if
                                  h['speed'] <= .05 or h['rise'] < .045), len(world.hits))
    for key, field in (('actual', 'q'), ('command', 'u')):
        scores = desk.quality.score(np.arange(len(trace))/30., np.asarray([r[field] for r in trace]),
                                    desk.quality.AXES)
        for name, value in row[key].items():
            other = scores['arm'][name]
            if value is None:
                assert other is None
            else:
                np.testing.assert_allclose(value, other, atol=1.e-7, rtol=1.e-9)


def summarize(rows):
    drops = [r for r in rows if r['kind'] == 'drop']
    def ms(name):
        return [None if r[name] is None else round(1000*r[name]/30, 1) for r in drops]
    def statistic(key):
        values = [r['actual'][key] for r in drops if r['actual'][key] is not None]
        return None if not values else float(np.median(values))
    all_hits = [h for r in drops for h in r['contacts']]
    contacts = [[round(h['speed']*1000, 2) for h in r['contacts'][:3]] for r in drops]
    return dict(first=sum(r['active']>=1 for r in drops), two=sum(r['active']>=2 for r in drops),
                three=sum(r['active']>=3 for r in drops), settled=sum(r['settled'] for r in drops),
                false=sum(r['write'] is not None for r in rows if r['kind']!='drop'),
                false_offers=sum(r['kind']!='drop' for r in rows),
                early=sum(r['write'] is not None and r['write']<0 for r in drops),
                missed=sum(r['write'] is None for r in drops), trigger_ms=ms('trigger'),
                write_ms=ms('write'), motion_ms=ms('motion'), contact_mm_s=contacts,
                first_ms=[round(r['contacts'][0]['time']*1000, 1) if r['contacts'] else None for r in drops],
                total_contacts=len(all_hits),
                active_contacts=sum(h['speed'] > .05 and h['rise'] >= .045 for h in all_hits),
                locked=sum(r['locked'] for r in drops),
                table_detections=sum(r['images'] - r['missing'] for r in drops),
                table_frames=sum(r['images'] for r in drops),
                peak_flex_mm=[round(r['peak_flex_mm'], 3) for r in drops],
                jerk_per_speed=statistic('jerk_per_speed'), reversals=statistic('reversals'))


def report():
    paths = [ROOT/f'case-{i}.json' for i in range(4)]
    rows = [r for p in paths for r in json.loads(p.read_text())]
    assert len(rows) == 32
    with desk.engine() as step:
        for row in rows:
            verify(step, row)
    results = {}
    for flex in (False, True):
        groups = {k: [r for r in rows if r['flex'] == flex and r['role'] == k] for k in desk.ROLES}
        scores = {k: summarize(v) for k, v in groups.items()}
        for role, trials in groups.items():
            expected = [(seed, 'drop') for seed in range(71401, 71405)]
            if role != 'hold':
                expected.extend([(71401, 'still'), (71402, 'carry')])
            assert sorted((r['seed'], r['kind']) for r in trials) == sorted(expected)
        for direct, mean in zip(groups['direct'], groups['mean'], strict=True):
            assert (direct['seed'], direct['kind']) == (mean['seed'], mean['kind'])
            for a, b in zip(direct['trace'], mean['trace'], strict=True):
                assert a['q'] == b['q'] and a['packet'] == b['packet']
                if a['u'] != b['u']:
                    break
        retain = (all(scores[k]['first'] >= 2 and not scores[k]['false'] for k in ('direct', 'mean'))
                  and scores['mean']['jerk_per_speed'] <= .85*scores['direct']['jerk_per_speed']
                  and all(min(x['active'], 2) <= y['active']
                          for x, y in zip(groups['direct'], groups['mean'], strict=True)))
        results['flexible' if flex else 'rigid'] = dict(scores=scores, retain=bool(retain))
    results['digests'] = {str(p): sha256(p.read_bytes()).hexdigest() for p in paths}
    print(json.dumps(results, indent=2))
    (ROOT/'results.json').write_text(json.dumps(results, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    report()
