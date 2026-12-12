from pathlib import Path
from scripts.experimental import tt1255_early_transfer as exp
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_new_starts_and_credit():
    p = _read(exp.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert p['start']==_read(exp.score.path(11))['end']
    assert len(p['deck']['fingerprints'])==exp.COUNT+16
    for f in (exp.N.PLAN,exp.score.T.PLAN,exp.T.PLAN):
        prior = set(_read(f)['deck']['fingerprints'].values())
        assert not prior.intersection(p['deck']['fingerprints'].values())
    s = _read(exp.ROOT/'summary.json')
    assert s['protocol']==_hash(exp.PLAN)
    groups = []
    for role in exp.ROLES:
        games,report = exp.read(role)
        assert report==s[role]
        assert len(games)==exp.COUNT
        for i,g in enumerate(games):
            exp.N.S.check_game(g)
            assert not any(map(exp.score.blocked,g['points']))
            assert exp.G.S.match.verify_stream(g,p['deck'],i)==g['returns']
            memory = exp.T.Memory('carry',g['start'])
            for pt in g['points']:
                for c in pt['credit']:
                    memory.update(c['eligibility'],c['legal'])
            assert memory.state()==g['end']
        groups.append(games)
    changes = []
    for i,(a,b) in enumerate(zip(*groups,strict=True)):
        assert exp.N.opening(a)==exp.N.opening(b)
        first = exp.T.first(i,(a,b))
        if first:
            changes.append(first)
        else:
            assert a['end']==b['end']
            for x,y in zip(a['points'],b['points'],strict=True):
                assert x['actions']==y['actions'] and x['events']==y['events']
    assert changes==s['first']
    for r in s['witness']:
        g = groups[exp.ROLES.index(r['role'])][r['i']]
        pt = g['points'][r['j']]
        assert r['steps']==len(pt['actions'])
        assert r['count']['closing']==pt['closing_count']
    assert s['steps']==sum(r['steps'] for r in s['witness'])


def test_live_and_reconstructed_checks():
    saved = _read(exp.ROOT/'center-checks.json')
    assert saved['protocol']==_hash(exp.PLAN)
    checks = saved['checks']
    # Each start logs the live policy and its independent public reconstruction.
    offset = 0
    for i in range(exp.COUNT):
        g = _read(exp.ROOT/f'center-{i:02}.json.gz')
        assert g['complete']
        times = []
        for pt in g['points']:
            assert not exp.score.blocked(pt)
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                if (c['eligibility'] or {}).get('slow'):
                    j = exp.C.early.onset(w['ticks'])
                    if j is not None:
                        times.append(j)
        cut = offset+len(times)
        assert [v['j'] for v in checks[offset:cut]]==times
        assert checks[offset:cut]==checks[cut:cut+len(times)]
        offset = cut+len(times)
    assert offset==len(checks)==30 and not any(r['active'] for r in checks)
    assert _read(exp.ROOT/'prior-checks.json')['checks']==[]
    assert _read(exp.ROOT/'summary.json')['first']==[]
