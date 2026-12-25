import json
from scripts.continual import desk_coverage as desk, short_desk as challenge


def test_coverage_requires_all_three_coordinates_in_one_trajectory():
    a = dict(interval_ms=200,drift_r=2.,rise_r=2.)
    assert desk.distance(a,dict(a,interval_ms=232,drift_r=3.,rise_r=3.))==1
    assert desk.distance(a,dict(a,drift_r=-2.))==4
    d = json.loads((desk.ROOT/'results.json').read_text())
    for k,v in d['results'].items():
        for section in ('standard','strict','first'):
            part = v[section]
            for key,r in part['links'].items():
                scores = {int(i):desk.distance(part['actual'][key],p)
                          for i,p in part['episodes'].items() if p}
                assert r['distance']==min(scores.values())
                assert set(r['matches'])=={i for i,v in scores.items() if v<=1+1.e-8}
        assert len(v['matched'])==1 and not v['first']['coverage']['matches']


def test_shorter_flights_keep_placement_and_hide_test_settings_from_the_player():
    for g in range(4):
        offers = list(challenge.offers(g))
        other = list(challenge.scene.offers(g))
        assert len(offers)==9
        for r,v in zip(offers,other,strict=True):
            assert r[0][0]==v[0][0] and r[1:]==v[1:]
        assert {r[0][1] for r in offers}=={None,.45,.53,.61,.69}
        assert len({r[0][2] for r in offers})==1
        assert offers[-1][0][1] is None


def test_desk_stress_retains_the_failed_starts():
    d = json.loads((challenge.ROOT/'results.json').read_text())
    for role in challenge.ROLES:
        assert d['all'][role]['n']==32
        assert [v['all_active'] for v in d['by_level'][role][:2]]==[0,0]
        assert d['views'][role]['started']==26 and not d['prep'][role]['held']
        assert d['views'][role]['standard']['coverage']['broad']==8
    assert d['parts']['later']['changes']['shadow']['pair']['gains']==[108015]
