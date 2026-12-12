from scripts.experimental import tt712_drive_history as H


def test_assignments_cover_both_panels_without_release_overlap():
    p = H.check()
    jobs = [g for job in p['jobs'] for g in job]
    assert len(jobs) == len({H.path(g) for g in jobs}) == 48
    assert len({g['parent'] for g in jobs}) == 48
    for role in ('practice', 'transfer'):
        assert sorted(g['i'] for g in jobs if g['role'] == role) == list(range(24))


def test_saved_optical_and_command_window_matches_sealed_decision():
    g = H.check()['jobs'][0][0]
    src = H._read(H.Path(g['path']))
    records = H._read(H.path(g))
    assert records['protocol'] == H._hash(H.PLAN)
    for r in records['rows']:
        c = r['case']
        pt = src['points'][c['point']]
        decision = pt['windows'][c['leg']]
        t = r['onset'] + 10
        h = r['history']
        assert h[23]['q'] == decision['prev']
        assert h[24] == {k: decision[k] for k in ('q', 'x', 'ref')}
        assert r['actions'] == pt['actions'][t:t+21]
        assert r['prefix'] == H.digest_json(pt['actions'][:t])
