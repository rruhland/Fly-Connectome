"""A change in rebound must preserve launch, grip and ordinary controls."""
import json
from scripts.continual import lively_surface as live, lively_surface_score as grade


def test_change_only_restitution():
    for g in range(4):
        earlier = list(live.base.offers(g))
        with live.condition():
            updated = list(live.base.offers(g))
        for j,(a,b) in enumerate(zip(earlier,updated,strict=True)):
            assert a[1:]==b[1:] and a[0][0]==b[0][0] and a[0][2:]==b[0][2:]
            if j==8:
                assert a[0][1] is b[0][1] is None
            else:
                assert b[0][1]==live.LEVEL[live.base.LEVEL.index(a[0][1])]


def test_first_unsuccessful_contact():
    event = dict(rise=.045,speed=.051)
    r = dict(end='edge',contacts=[event,event])
    assert grade.failure(r,1)=='edge'
    for speed,height,outcome in ((.05,.045,'slow'),(.051,.044,'low'),(.05,.044,'both')):
        assert grade.failure(dict(r,contacts=[event,event,dict(speed=speed,rise=height)]),1)==outcome


def test_count_pairs_and_grade_third_power_independently():
    result = json.loads((live.ROOT/'results.json').read_text())
    for mode in live.MODES:
        audit = json.loads((live.ROOT/mode/'local/audit.json').read_text())
        data = result['physics'][mode]['higher']
        assert len(audit['records'])==32 and len(audit['waits'])==4
        assert not any(r['wrote'] for r in audit['waits'])
        for r in audit['records']:
            n = 0
            for speed,rise,*_ in r['contacts'][1:]:
                if speed<=50 or rise<45:
                    break
                n += 1
            assert result['stats'][mode]['runs'][str(r['seed'])]==n
        assert sum(data['opening'].values())+sum(data['after'].values())==32
