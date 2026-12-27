from pathlib import Path

from scripts.continual import drive_loop as _early  # Preload the historical sensor stack.
from scripts.continual import intact_play_score as study


def test_unmasked_alternatives_and_same_value_memory():
    d = study.pair.read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    old = study.pair.read(study.study.ROOT/'results.json.gz')
    for i in range(6):
        group = d['rows'][4*i:4*i+4]
        assert all(t['removed']==0 for r in group for t in r['proof'].values())
        assert d['logs'][i]['online']==study.lesson.history(group,False)
        assert d['logs'][i]['wrong']==study.lesson.history(group,True)
    assert old['logs'][1]['online'][0]['value'] is None
    assert d['logs'][1]['online'][0]['value']==50.
    for b,c in zip(old['logs'],d['logs'],strict=True):
        assert [t['action'] for t in b['online']]==[t['action'] for t in c['online']]
    assert old['logs'][1]['wrong'][1]['action']==0 and d['logs'][1]['wrong'][1]['action']==1


def test_ordinary_player_beats_all_new_alternatives():
    d = study.pair.read(study.ROOT/'results.json.gz')
    v = d['stats']['all']
    assert [v[k]['hits'] for k in study.lesson.ROLES]==[40,34,39,37,38]
    assert [v[k]['full_turns']['measured'] for k in study.lesson.ROLES]==[29,25,29,24,27]
    assert [v[k]['rise'] for k in ('prior','active','online')]==[41,38,40]
