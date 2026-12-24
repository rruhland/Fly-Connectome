import json
import numpy as np
from scripts.continual import shaft_view as study


def test_optical_prediction_never_reads_later_mark():
    rows=study.longer.source(1)
    r=next(r for r in rows if r['role']=='online')
    full=list(study.estimates(r))
    n=30
    size=sum(len(t['obs']['samples']) for t in r['trace'][:n])
    short=dict(trace=r['trace'][:n],detections=r['detections'][:size])
    assert list(study.estimates(short))==full[:n]
    assert any(r for r in full[:n])
    assert not any(full[:15])


def test_score_on_previously_unseen_part_of_trace():
    data=json.loads((study.ROOT/'results.json').read_text())
    rows=[r for r in data['records'] if r['lead']==67 and r['hit']>=3]
    actual=study.stats(rows)
    expected=data['groups']['67_later_all']
    for k,v in actual.pop('trim').items():
        np.testing.assert_allclose(v,expected['trim'][k],rtol=1.e-12)
    del expected['trim']
    assert actual==expected
    for r in rows:
        assert r['at']<=r['time']-.067+1.e-10
        if 'estimates' in r:
            np.testing.assert_allclose(r['estimates']['full'],r['velocity']+r['position']/.36)
