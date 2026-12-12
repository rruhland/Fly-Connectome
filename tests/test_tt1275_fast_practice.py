import numpy as np

from scripts.experimental import tt1275_fast_practice as audit


def test_grouped_neighbors_exclude_both_launch_identifiers():
    target = dict(launch=1, fingerprint='target', key=[0.], body=[0.])
    repeated_id = dict(launch=1, fingerprint='different', key=[0.], body=[0.])
    repeated_launch = dict(launch=2, fingerprint='target', key=[0.], body=[0.])
    closest_camera = dict(launch=3, fingerprint='first', key=[.1], body=[.8])
    closest_body = dict(launch=4, fingerprint='second', key=[.2], body=[.1])
    no_sighting = dict(launch=5, fingerprint='missing', key=None, body=None)
    bank = [repeated_id, repeated_launch, closest_camera, closest_body, closest_body, no_sighting]
    found = audit.distinct_neighbors(target, bank, radius=.5, scale=np.ones(1), body_limit=.2)
    assert found == dict(nearest=.1, near=2, ready=1)
    ranked = audit.rank_donors(target, [dict(row, i=i) for i, row in enumerate(bank[:-1])],
                               .5, np.ones(1), .2)
    assert ranked['optical']['launch'] == 3
    assert ranked['combined']['launch'] == 4


def test_physical_bank_and_held_panels_rebuild():
    directory = audit.ROOT
    report = audit.archive.load(directory/'summary.json')
    regenerated = audit.results()
    assert report['arrivals'] == {str(k): v for k, v in regenerated['arrivals'].items()}
    assert report['stats'] == {str(k): v for k, v in regenerated['stats'].items()}
    assert report['gaps'] == {str(k): v for k, v in regenerated['gaps'].items()}
    assert report['stats']['practice']['all']['approaches'] == 696
    assert report['stats']['practice']['fast_deep_projected_low']['paid_launches'] == 8
    assert report['stats']['available']['fast_deep_projected_low']['paid_launches'] == 17
    assert report['stats']['1189']['fast_deep']['paid'] == 2
    assert report['stats']['1251']['fast_deep_projected_low']['paid'] == 0
    for panel in ('1189', '1251'):
        left = report['gaps'][panel]['lanes']['left']
        assert left['misses'] > 0 and left['seen'] == 0
        for row in report['arrivals'][panel]:
            if audit.fast_deep(row) and not row['paid']:
                assert row['touch'] and row['outgoing_y'] is not None


def test_teacher_receipt_holds_out_both_launch_keys_and_scores_all_fast_approaches():
    trial = audit.archive.load(audit.folder(1276)/'summary.json')
    assert all(audit.archive.digest(f) == h for f, h in trial['pins'].items())
    summary = audit.archive.load(audit.ROOT/'summary.json')
    eligible = {(r['source'], r['point'], r['leg']): r for r in summary['arrivals']['1251']
                if r['onset_speed'] > 4.25}
    assert len(trial['rows']) == len(eligible) == 12
    observed = set()
    for recorded in trial['rows']:
        key = (recorded['source'], recorded['point'], recorded['leg'])
        target = eligible[key]
        assert key not in observed
        observed.add(key)
        assert recorded['original'] == target['paid']
        for verdict in recorded['variants'].values():
            donor = summary['arrivals']['1189'][verdict['i']]
            assert donor['trials']['teacher'] and audit.disjoint(target, donor)
            assert (verdict['launch'], verdict['fingerprint']) == audit.identity(donor)
    assert trial['stats']['all']['original'] == 5
    for variant in ('optical', 'combined'):
        assert trial['stats']['all'][variant] == dict(legal=2, saved=0, spoiled=3)
        assert trial['stats']['fast_deep'][variant] == dict(legal=0, saved=0, spoiled=2)
