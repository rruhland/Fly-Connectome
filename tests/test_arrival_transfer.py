"""CL1679. Isolate training histories and regrade the held-out choices."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import arrival_transfer as study, arrival_transfer_band as band


def read(file):
    return json.loads(gzip.decompress(file.read_bytes()))


def test_pins_and_alignment():
    for stem in ('results', 'band'):
        pins = read(study.ROOT/f'{stem}.json.gz')['pins']
        for key, digest in pins.items():
            assert sha256(Path(key).read_bytes()).hexdigest() == digest
    assert sha256((study.ROOT/'PROTOCOL.md').read_bytes()).hexdigest() == study.LOCK


def test_past_cannot_see_current_revision_or_bridge_installations():
    rows = [dict(panel='switch', group=g, offer=i) for g, i in ((0, 0), (0, 2), (1, 0), (1, 1))]
    np.testing.assert_array_equal(band.previous(rows, [0, 1, 1, 0]), [-1, 0, -1, 1])
    with pytest.raises(ValueError):
        band.previous(rows[::-1], [0, 1, 1, 0])


def test_conditional_late_action_does_not_change_opening():
    data = read(study.ROOT/'results.json.gz')
    for split in ('setup', 'panel'):
        for item in data[split]['rows']:
            policies = data[split]['folds'][item['fold']]['policies']
            y = study.predict(policies, np.array([item['x'], item['x']]), [False, True])
            for role, a in y.items():
                assert a[0, 0] == a[1, 0]
                np.testing.assert_array_equal(a[int(item['revised'])], item['table'][role]['choice'])


@pytest.mark.parametrize('split,folds', [('setup', 8), ('panel', 2)])
def test_complete_held_histories_and_scores(split, folds):
    data = read(study.ROOT/'results.json.gz')
    trials = data[split]
    grid = {r['seed']: np.array(r['grid']) for r in read(study.tree.EXPERIENCE)['rows']}
    rows = {r['seed']: r for r in trials['rows']}
    assert len(rows) == 45 and len(data['inactive']) == 3
    visited = set()
    assert len(trials['folds']) == folds
    for key, fold in trials['folds'].items():
        learn, test = set(fold['train']), set(fold['test'])
        assert learn.isdisjoint(test) and visited.isdisjoint(test)
        assert learn | test == set(grid)
        assert {rows[k]['fold'] for k in test} == {key}
        assert {rows[k]['fold'] for k in learn}.isdisjoint({key})
        visited.update(test)
        for role in ('pooled', 'protected', 'two', 'stump'):
            openings = {rows[i]['table'][role]['choice'][0] for i in test}
            assert len(openings) <= (1 if role in ('pooled', 'protected') else 2)
        for i in test:
            t = rows[i]['table']
            assert t['tree']['floor'] <= t['best_late']['floor'] <= t['best']['floor']
            assert t['two']['floor'] <= t['best_two']['floor'] <= t['best']['floor']
            for v in t.values():
                for arm in range(2):
                    a, b = np.broadcast_to(v['choice'], (2, 2))[arm]
                    np.testing.assert_array_equal(v['timed'][arm], grid[i][arm, :, a, b])
                assert np.min(v['timed']) == v['floor']
    assert visited == set(grid)
    assert sum(r['table']['best']['floor'] for r in rows.values()) == 79
    assert sum(r['table']['tree']['floor'] for r in rows.values()) == (43 if folds == 8 else 49)


def test_bands_have_no_oracle_in_historical_choices():
    data = read(study.ROOT/'band.json.gz')
    assert (data['known'], data['correct'], data['agree']) == (37, 22, 45)
    for key in ('setup', 'panel'):
        for row in data[key]['rows']:
            fit = data[key]['folds'][row['fold']]
            a, b = [band.choose(fit, row['last'], sign) for sign in (False, True)]
            for role in ('direct', 'persist', 'flip', 'pooled'):
                assert a[role][0] == b[role][0]
                if row['last'] == -1:
                    assert a[role] == a['pooled'] and b[role] == b['pooled']


def test_protective_rank_prioritizes_first_scores():
    n = np.zeros((3, 2, 3, 2, 1), dtype=int)
    n[:, :, :, 0] = 1
    n[:2, :, :, 1] = 3
    p = study.protective_rank(n, np.array([True, True, False]))
    assert [r['a'] for r in p] == [0, 1]
