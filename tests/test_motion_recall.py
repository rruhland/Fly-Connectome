import json
import numpy as np
from scripts.continual import motion_recall as study


def test_read_is_prequential_and_reload_keeps_pending_out_of_memory():
    data=study.old.play.read(study.old.ROOT/'part-0.json.gz')
    a,b=[r for r in data if r['role']=='online' and not r['flex']]
    replay=study.replay([a,b])
    altered=json.loads(json.dumps(b))
    for r in altered['trace'][26:]:
        r['measured'][1]+=.7
        r['issued'][3]-=.1
    changed=study.replay([a,altered])
    for k in study.METHODS:
        x,y=[row[1]['trace'] for row in (replay[k],changed[k])]
        assert x[:26]==y[:26] and x[26]['predicted']==y[26]['predicted']
        assert x[26]['current']!=y[26]['current']
        assert x[0]['current'] is None and not x[0]['pending']
    assert replay['recall'][1]['stored']==2
    for a,t in zip(b['trace'],replay['reset'][1]['trace'],strict=True):
        if a['readout']:
            np.testing.assert_allclose(t['weights'],a['readout']['weights'],atol=1.e-11)


def test_empty_offer_does_not_add_memory():
    # A shutter/permission miss in 73902 has no pitch execution.
    missed=study.old.play.read(study.old.ROOT/'part-1.json.gz')[1]
    info=study.replay([missed])['recall'][0]
    assert info['stored']==0 and not study.measure(info['trace'])['active']
