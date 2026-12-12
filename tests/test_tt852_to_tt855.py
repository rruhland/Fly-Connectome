from pathlib import Path
from unittest.mock import patch

from scripts.experimental import tt854_flight_effect as F, tt855_opening_authority as T
from scripts.experimental.tt4_transfer_trial import _read,_hash

R,V = F.R,F.V


def test_reply_sign_and_grouping():
    for m in (R,V):
        s = _read(m.ROOT/'summary.json')
        assert s['protocol']==_hash(m.PLAN)
        assert len(s['rows'])==128
        assert all(r['i']==i//4 for i,r in enumerate(s['rows']))
        with patch.object(V,'ROLES',m.ROLES):
            assert V.stats(s['rows'])==s['stats']
    s = _read(R.ROOT/'summary.json')
    assert s['advance'] and s['stats']['rolling']['net'][-1]==18
    assert s['net'][-1]==2 and len(s['probe'])==13
    assert not _read(V.ROOT/'summary.json')['advance']


def test_first_divergence_deduplication():
    s = _read(F.ROOT/'summary.json')
    assert s['protocol']==_hash(F.PLAN) and not s['advance']
    assert len({r['arrival'] for r in s['rows']})==s['stats']['n']==39
    assert F.stats(s['rows'])==s['stats'] and s['stats']['net'][-1]==0
    assert sum(r['a'][-1]!=r['b'][-1] for r in s['rows'])==4


def test_offline_teaching_requires_same_arrival():
    s = _read(T.ROOT/'summary.json')
    for name in ('resume.json','verified.json'):
        assert all(_hash(Path(f))==h for f,h in _read(T.ROOT/name)['pins'].items())
    assert not s['advance'] and s['wins']==[0,0,3,4]
    excluded = 0
    for i in range(4):
        f = T.ROOT/f'probe-{i:02}.json.gz'
        assert _hash(f)==s['files'][f.name]
        z = _read(f)
        assert z['protocol']==_hash(T.PLAN)
        assert sum(r['actual']['legal'] for r in z['moves'])==s['wins'][i]
        for r in z['moves']:
            v = r['actual']
            assert v['commands']==T.digest_json(r['tape'])
            assert v['legal']==(v['award'] and v['arrival']==z['case']['arrival'])
            excluded += int(v['award'] and not v['legal'])
    assert excluded==1
