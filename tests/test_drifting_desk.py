from scripts.continual import drifting_desk_score as study


def test_match_requires_a_single_episode():
    base = dict.fromkeys(study.TOL,0.)
    a,b = dict(base,gap=1.1),dict(base,interval_ms=33)
    assert study.matches({1:base},{4:a,5:b})['n']==0
    assert study.matches({1:base},{4:a,5:b,6:dict(base,first_ms=32)})==dict(n=1,links={1:[6]})
    assert study.distance(base,{}) is None


def test_new_releases_and_stable_camera():
    seeds = []
    for g in range(4):
        v = list(study.run.offers(g))
        assert len(v)==9 and v[-1][0][1] is None
        seeds.extend(r[0][0]['seed'] for r in v)
        assert all(r[1:]==v[0][1:] for r in v)
        assert all(r[0][1]==study.run.LEVELS[g] for r in v[:-1])
    assert set(seeds)==set(range(109601,109637))


def test_replay_and_two_failure_modes():
    import json
    d = json.loads((study.ROOT/'results.json').read_text())
    assert d['coverage']['passed'] and not d['passed']
    assert d['coverage']['links']['carry_new']['n']==2
    assert d['contrast']['changes']['active']['net']==7
    hits = []
    for g in range(4):
        for r in study.sim.play.read(study.run.path(g)):
            c = r['contacts']
            if r['role']=='carry' and len(c)>1 and c[1]['speed']>.05 and c[1]['rise']>=.045:
                hits.append(r)
    assert len(hits)==23
    assert sum(len(r['contacts'])==2 and r['end']=='edge' for r in hits)==11
    assert all(r['contacts'][2]['rise']<.045 for r in hits if len(r['contacts'])>2)
