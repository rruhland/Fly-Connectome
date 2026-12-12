from pathlib import Path

from scripts.experimental import tt1611_readout_witness as W
from scripts.experimental.tt4_transfer_trial import _hash, _read

L = W.L


def test_unchanged_rule_and_paired_memory():
    plan,screen = _read(L.PLAN),_read(L.SCREEN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    assert plan['rule']==_read(L.B.PRIOR)['rule']==[0,1,2,3]
    assert screen['protocol']==_hash(L.PLAN)
    assert len(screen['rows'])==124
    for r in screen['rows']:
        prior,restored,old_prior,old_restored = r['variants']
        assert prior==old_prior and restored==old_restored
        assert prior['adjust'] is None
        assert prior['first'] in (None,10) and restored['first'] in (None,10)
        if r['panel']==892:
            assert restored['adjust']==r['original']
            assert restored['first'] is None
        if restored['adjust']:
            assert restored['adjust']['action']==plan['rule'][restored['adjust']['group']]


def test_native_reissues_and_retention():
    s = _read(W.OUTPUT)
    assert s['screen']==_hash(L.SCREEN) and s['runner']==_hash(Path(W.__file__))
    S = _read(L.SCREEN)['rows']
    baseline = _read(L.W.OUT)['rows']
    for r,v,b in zip(s['rows'],S,baseline,strict=True):
        assert (r['slot'],r['panel'],r['launch'])==(b['slot'],b['panel'],b['launch'])
        assert r['legal'][0]==b['prior']
        assert bool(r['native'])==bool(v['variants'][1]['adjust'])
        if not r['native']:
            assert r['legal']==[r['archived']]*2
            continue
        f = W.ROOT/f"native-{r['launch']}.json"
        assert _hash(f)==r['native']
        t = _read(f)
        assert t['screen']==s['screen'] and t['runner']==s['runner']
        assert t['baseline']['legal']==t['held']['legal']==r['archived']
        for i,z in enumerate(t['branches']):
            assert z['same_memory'] and z['first']==v['variants'][i]['first']
            assert z['replay']['legal']==r['legal'][i]
            if z['first'] is None:
                assert z['replay']['events']==t['held']['events']
        assert t['branches'][0]['replay']['commands']!=t['branches'][1]['replay']['commands']
    for k,z in s['groups'].items():
        assert z==W.stats([r for r in s['rows'] if r['group']==k])
    assert {8867,12156}<=set(s['groups']['standard']['saved'])


def test_training_overlap_and_reference_loss():
    plan = _read(L.B.K.PLAN)
    source = {r['parent'] for jobs in plan['jobs'] for r in jobs
              if r['point']==0 and 0 in r['legs']}
    s = _read(W.OUTPUT)
    assert {r['slot'] for r in s['rows'] if r['native'] and r['panel']==872}==source
    assert s['groups']['rapid']['legal']==[31,31]
    assert s['groups']['standard']['legal']==[44,48]
    assert s['groups']['reference']['lost']==[10912] and not s['passed']
