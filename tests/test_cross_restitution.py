import json

from scripts.continual import cross_restitution as study


def results():
    return json.loads((study.ROOT/'results.json').read_text())


def identity(r):
    return r['seed'], r['flex'], r['role'], r['commands'], r['physics']


def test_all_native_contacts_and_summaries():
    data = results()
    records = {identity(r): r for r in data['records']}
    assert len(records) == len(data['records']) == 288
    assert study.report(data['records']) == {k: data[k] for k in ('scores', 'contrasts')}
    assert len(data['hashes']) == 12
    for panel in study.PANELS:
        for i in range(4):
            rows, path, digest = study.sources(panel, i)
            assert data['hashes'][path] == digest
            for row in rows:
                level = row.get('level')
                entry = records[row['seed'], row['flex'], row['role'], level, level]
                assert entry['inclusive'] == study.snapshot(row['contacts'], row['end'])
                assert entry['exact']['end'] == entry['inclusive']['end']
                # Reconstruct every earlier snapshot from the terminal rise differences.
                hits = row['contacts']
                for change in entry['last_interval']:
                    hit = hits[change['hit']-1]
                    assert change['time'] == hit['time']
                    assert change['inclusive_mm'] == 1000*hit['rise']
                    if change['exact_mm'] is None:
                        assert hit['time'] > 2
                    else:
                        assert hit['time'] <= 2 and change['exact_mm'] < change['inclusive_mm']
                        hit['rise'] = change['exact_mm']/1000
                assert entry['exact'] == study.snapshot([h for h in hits if h['time'] <= 2], row['end'])


def test_reissue_both_laws_at_the_cutoff():
    data = results()
    rows, _, _ = study.sources(study.switch, 0)
    assert rows[0]['seed'] == 75901 and not rows[0]['flex']
    with study.play.engine(study.common_lift.SCRIPT) as engine:
        records = [record for row in rows[:2] for record in study.replay(row, engine)]
    assert len(records) == 4 and all(r in data['records'] for r in records)
    high = records[-1]
    assert high['commands'] == high['physics'] == .84
    assert high['exact']['active']+1 == high['inclusive']['active']
    assert high['exact']['hits'] == high['inclusive']['hits']
    change, = high['last_interval']
    assert change['time'] == 1.995 and change['exact_mm'] < 45 <= change['inclusive_mm']


def test_fixed_commands_and_boundary_effects():
    scores = results()['scores']
    for key, pairs, triples, active in [('0.70/0.70', 13, 6, 43), ('0.70/0.84', 20, 6, 50),
                                       ('0.84/0.70', 12, 0, 33), ('0.84/0.84', 20, 15, 82)]:
        s = scores[key]['exact']
        assert (s['pair'], s['triple'], s['active']) == (pairs, triples, active)
        assert s['third_n'] == 24
    assert scores['0.84/0.84']['inclusive']['active'] == 85
    assert scores['broken']['exact']['active'] == 51 and scores['broken']['inclusive']['active'] == 52
    assert scores['drift']['exact']['target_hits'] == 2 and scores['drift']['inclusive']['target_hits'] == 3
    assert scores['online']['exact']['hits']+1 == scores['online']['inclusive']['hits']
    for role in study.common_lift.ROLES:
        assert scores[role]['exact'] == scores[role]['inclusive']
