import gzip
import json

import numpy as np
import pytest

from scripts.continual import new_desk as scene, new_desk_score as score


def test_setups_and_offers_are_distinct():
    eyes = set()
    seeds = set()
    for i in range(8):
        assert scene.install(i,0)==scene.install(i,2)!=scene.install(i,1)
        for g in range(3):
            eyes.add(scene.install(i,g).seed)
            for k in range(5):
                x = scene.release(i,g,k)
                seeds.add(x.seed)
                assert x.held==(k==4)
                assert x.point(x.contact())[2]==pytest.approx(x.pos[2] if x.held else .026)
    assert (len(eyes),len(seeds))==(16,120)


def test_time_and_physical_challenge():
    a = scene.Render(scene.install(1,0),scene.release(1,0,1))
    t = a.stamps()[-1]
    times,read = a.timing(t)
    assert max(times)<a.fall.contact() and t+.009<=read<t+.009+1/30
    for key,dx in [('near',-.04),('far',.04)]:
        before = a.centers(times,'genuine')
        after = a.centers(times,key)
        np.testing.assert_allclose((after-before)@a.cam.axes[2],dx)
    with pytest.raises(ValueError):
        a.centers(times,'mystery')


def test_order_reproduces_records():
    ref = json.loads(gzip.decompress((scene.ROOT/'results.json.gz').read_bytes()))
    for seq in range(8):
        d = score.read(seq)
        assert sum(r['missing'] is not None for r in d['rows'])==6
        for role in score.ROLES:
            assert score.stream(d['rows'],role)==ref['rows'][role][seq*30:(seq+1)*30]
    assert score.evaluate(ref['rows'])==ref['stats']


def test_gained_candidates_do_not_resolve_identity():
    ref = json.loads(gzip.decompress((scene.ROOT/'results.json.gz').read_bytes()))
    s = ref['stats']['retrieve']
    assert not s['passes'] and not s['retains']
    d = s['reset_diff']
    assert len(d['saved'])==3 and not d['lost'] and len(d['false'])==9
    assert all([*r,'far'] in d['false'] for r in d['saved'])
    assert ref['stats']['no_area']['all']==ref['stats']['reset']['all']
    assert s['all']['raw_correct']==137 and s['all']['eligible']==48
    assert s['held']['accepted']==0 and s['all']['early']==4


def test_no_leak_from_same_drop_state():
    import copy
    r = score.read(0)['rows'][0]
    other = copy.deepcopy(r)
    other['post'] = None
    assert score.stream([r],'retrieve')==score.stream([other],'retrieve')
    with pytest.raises(ValueError):
        score.select(None,[],'oracle')
