from scripts.experimental import tt829_return_to_play as R
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_learning_provenance_and_credit():
    u = R.U
    s = _read(u.ROOT/'summary.json')
    p = _read(u.PLAN)
    assert s['protocol']==_hash(u.PLAN)
    assert s['online'] and s['transfer'] and s['credit']
    assert p['old_size']==57 and len(p['lessons'])==68
    for role,score in zip(u.ROLES,[77,75,40,72],strict=True):
        initial = state = u.initial(p,role).state()
        result = s['results'][role]
        assert result['total']==score
        for i,h in enumerate(result['files']):
            f = u.ROOT/f'{role}-{i:02}.json.gz'
            assert h==_hash(f)
            r = _read(f)
            assert r['start']==state and r['protocol']==s['protocol']
            state = r['end']
        if role=='locked':
            assert initial['lessons']==state['lessons']
        elif role!='carry':
            assert all(u.allow(role,v[2]) for v in state['lessons'])
        else:
            assert len(state['lessons'])==68+result['left']


def test_physical_retention_links():
    s = _read(R.ROOT/'summary.json')
    assert s['protocol']==_hash(R.PLAN) and s['initial']==_hash(R.LAST)
    assert s['retained'] and s['before']==s['after'] and s['before']['legal']==21
    assert not s['live'] and sum(s['scores'])==459 and sum(s['answers'])==458
    state = _read(R.LAST)['end']
    for i,h in enumerate(s['files']):
        f = R.ROOT/f'game-{i:02}.json.gz'
        assert _hash(f)==h
        r = _read(f)
        assert r['start']==state and not r['physical'] and r['initial']==s['initial']
        state = r['end']
    assert len(state['lessons'])==127
