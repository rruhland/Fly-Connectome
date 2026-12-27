import gzip
import json

from scripts.continual import packet_access as p


def test_open_interval_and_missing_point():
    assert not p.usable(None,None)
    for r in (.65,1.45,1.60):
        assert not p.usable([0,0,r],[0,0,1])
    assert p.usable([0,0,1.2],[0,0,1])


def test_early_denominators_exclude_non_activation_but_keep_offers():
    data = json.loads(gzip.decompress((p.ROOT/'results.json.gz').read_bytes()))
    assert p.summarize(data['groups']['desk'])==data['stats']['desk']
    assert data['stats']['desk']['large']==12
    total = p.summarize(data['groups']['1813']+data['groups']['1824'])
    assert total==data['combined']
    assert (total['offers'],total['active'],total['frames'])==(68,67,332)
    assert total['packets']-total['strict']==total['direct']+total['following']==36


def test_archived_velocity_including_single_lost_exposure():
    data = json.loads(gzip.decompress((p.ROOT/'results.json.gz').read_bytes()))
    i = next(j for j,q in enumerate(data['groups']['1813']) if q['bridged'])
    r, = json.loads(gzip.decompress(p.paths()['1813'][i].read_bytes()))
    assert p.trace(r)==data['groups']['1813'][i]
