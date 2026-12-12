from pathlib import Path

import numpy as np

from scripts.experimental import tt1272_local_reward as local
from scripts.experimental.tt4_transfer_trial import _hash, _read

native, pulse = local.native, local.P


def test_reversal_training_and_held_launch_exclusion():
    table = pulse.bank()
    assert table.shape == (96, 14, 3)
    np.testing.assert_array_equal(table[:48], -table[48:])
    assert abs(table).max() < .65
    assert (np.count_nonzero(np.diff(np.sign(table), axis=1), axis=1) == 1).all()
    rows = pulse.check()
    lessons = native.lessons()
    assert [v['i'] for v in lessons] == [
        i for i, r in enumerate(rows) if r['active'] and r['panel'] == 1189]
    score = np.array([v['awards'] for v in lessons])
    assert score.shape == (11, 96, 3)
    assert not score[[v['paid'] for v in lessons], :, 1].all(axis=0).any()
    policies = _read(pulse.POLICIES)
    assert policies['scores'] == _hash(pulse.SCORES)
    examples = [dict(v, key=local.key(local.onset(rows[v['i']]))) for v in lessons]
    for launch in {v['launch'] for v in lessons}:
        others = [v for v in examples if v['launch'] != launch]
        assert pulse.decide(examples, launch) == pulse.decide(others, None)
        assert pulse.decide(others, None) == policies['policies'][str(launch)]
        all_fit, subset = local.fit(examples, launch), local.fit(others, None)
        for k in all_fit:
            np.testing.assert_array_equal(all_fit[k], subset[k])
        for example in others:
            if example['paid']:
                x = local.onset(rows[example['i']])
                assert local.readout(all_fit, x) is None


def test_signed_movements_reconstructed_from_public_packets():
    rows = pulse.check()
    model = pulse.T.motor('prior')
    global_policy = _read(pulse.POLICIES)['policies']
    for runner in (native, local):
        cfg = _read(runner.PLAN)
        assert all(_hash(Path(f)) == h for f, h in cfg['pins'].items())
        report = _read(runner.ROOT / 'summary.json')
        assert report['protocol'] == _hash(runner.PLAN)
        if runner is local:
            assert cfg['choices'] == local.choices(rows)
        for panel, result in report['results'].items():
            group = [v for v in report['outcomes'] if rows[v['i']]['panel'] == int(panel)]
            assert len(group) == {1189: 19, 1251: 36}[int(panel)]
            assert native.summary(group) == result
        for item in report['outcomes']:
            i = item['i']
            row = rows[i]
            if runner is native:
                choice = global_policy[str(row['launch'])] if row['active'] else None
            else:
                choice = cfg['choices'].get(str(i))
            if choice is None:
                assert item['outcomes'] == [row['paid']] * 3
                assert item['index'] is None
                continue
            path = runner.ROOT / f'case-{i:02}.json.gz'
            assert item['digest'] == _hash(path)
            case = _read(path)
            assert case['choice'] == choice and case['protocol'] == report['protocol']
            pt, w, mem = pulse.history(row)
            model.pre = w['pre']
            assert pulse.enabled(model.pre)
            for sign, b, legal in zip(native.SIGNS, case['branches'], item['outcomes'], strict=True):
                assert b['sign'] == sign and legal == b['replay']['legal']
                assert len(b['tape']) == b['replay']['ticks']
                assert pulse.R.digest_json(b['tape']) == b['replay']['commands']
                assert b['packets'][0] == w['ticks'][0]
                prev = np.array(model.pre[-1]['q'])
                move = pulse.Select(model, mem, sign * np.array(choice['pulse']))
                for j, packet in enumerate(b['packets']):
                    q, ref = np.array(packet['q']), np.array(packet['ref'])
                    x = None if packet['x'] is None else np.array(packet['x'])
                    u = move.step(j, x, q, prev, ref, model.limits)
                    np.testing.assert_array_equal(u, b['tape'][j])
                    if not sign and j < len(w['ticks']):
                        np.testing.assert_array_equal(u, pt['actions'][w['t'] + j])
                    assert np.max(abs(u)) <= .8 and u[5] == 0.
                    prev = q
                assert not np.any(b['tape'][len(b['packets']):])
