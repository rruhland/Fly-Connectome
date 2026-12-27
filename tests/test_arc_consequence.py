import gzip
import json

import numpy as np

from scripts.continual import arc_consequence as study, arc_consequence_score as score


def test_no_use_before_delivery():
    times = [.1,.133,.166,.199,.232,.265]
    e = dict(frames=[dict(obs=dict(now=t),choice=dict(originalH=3.)) for t in times],
             x=np.zeros((len(times),35)),features={})
    row = dict(decisions=[{'carry':[x,5.]} for x in [1.,-1.,0.]],receipts=[64.,100.,150.])
    study.attach(e,row,'carry')
    w = np.tile([1.,0.,0.,0.],4)[None]
    a = study.adjust(e,w,['carry'])[0,:,2]
    np.testing.assert_array_equal(np.sign(a),[0.,0.,1.,1.,-1.,0.])
    study.attach(e,row,'none')
    assert not study.adjust(e,w,['none']).any()


def test_opening_and_retention_counts():
    data = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    for panel,base,carry in [('constant',20,19),('both',24,23),('switch',22,23)]:
        rows = [r for r in data['rows'] if r['panel']==panel]
        assert len(rows)==24 and json.loads(json.dumps(score.summarize(rows)))==data['stats'][panel]
        stats = data['stats'][panel]
        assert (stats['none']['hits'],stats['carry']['hits'])==(base,carry)
        assert stats['carry']['versus_reset']==[]
        assert stats['wrong']['versus_reset']==[]
        for r in rows:
            for i in r['diff']:
                assert i<0 or r['start']<=i<r['stop']


def test_reconstructed_inputs_from_recorded_frames():
    files,prior = study.setup()
    h = next(study.histories(files,prior,'screen'))
    for e in h:
        assert np.count_nonzero(e['features']['none'])==0
        if not e['r']['offer']:
            np.testing.assert_allclose(e['features']['carry'],e['features']['reset'],atol=1e-10)


def test_direct_memory_credit():
    d = json.loads((study.ROOT/'credit.json').read_bytes())
    assert len(d['rows'])==72
    assert [sum(r['changes'][j]['index'] is not None for r in d['rows']) for j in range(4)]==[50,52,12,52]
    for r in d['rows']:
        assert len(set(r['scores']))==1
        for c in r['changes'][:2]:
            assert c['index'] is None or c['index']>=r['cue']
