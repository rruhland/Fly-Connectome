import json
from copy import deepcopy

import pytest

from scripts.continual import cross_blade as study, cross_blade_score as audit


def test_release_matching_and_scores():
    saved = json.loads((study.ROOT / 'results.json').read_text())
    assert audit.report(verify=False) == saved
    assert len(saved['conflicts']) == 8 and sum(c['same_public'] for c in saved['conflicts']) == 6
    assert all(c['same_request'] and c['offset'] in (0, 1) for c in saved['conflicts'])
    assert len(saved['crossed']) == 32
    assert {r['sign'] for r in saved['crossed']} == {-1, 0, 1}
    for r in saved['crossed']:
        assert r['source_flex'] != r['flex']
        c = r['compliance']
        assert c['same_prior'] and c['same_gate'] and c['same_opening']
        assert c['same_horizon'] and c['actual_horizon'] and c['same_length']
        assert c['exact'] and c['missing'] == c['post'] == c['changed'] == c['clipped'] == 0
    assert saved['checks']['flex']['passed'] and not saved['checks']['rigid']['passed']
    assert saved['effects']['flex']['original']['triple_trim'] == 3
    assert saved['effects']['flex']['own_extra_speed']['triple_losses'] == 1


def test_detect_missed_or_invalid_write():
    _, ref, _, donor = next(study.cases(0))
    row = study.sim.play.read(study.ROOT / 'part-0.json.gz')[0]
    start = row['plan']['start']
    missing = deepcopy(row)
    del missing['trace'][start]['readout']['teacher']
    c = audit.compliance(missing, donor, ref)
    assert not c['exact'] and c['missing'] == 1
    changed = deepcopy(row)
    changed['trace'][start]['issued'][1] = 35 * audit.TICK
    with pytest.raises(AssertionError):
        audit.compliance(changed, donor, ref)


def test_fixed_source_reuses_only_one_blade():
    groups, _, _ = audit.load(verify=False)
    for source, blade in [('flex', True), ('rigid', False)]:
        for role in study.teacher.ROLES:
            fixed = groups[f'{source}_{role}']
            for a, b, c in zip(fixed, groups[f'own_{role}'], groups[f'crossed_{role}'], strict=True):
                assert a['source_flex'] == blade
                assert a == (b if a['flex'] == blade else c)
