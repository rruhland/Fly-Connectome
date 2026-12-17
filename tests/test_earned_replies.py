import numpy as np
from scripts.continual import earned_replies_score as score


def test_cuts_and_omissions():
    for panel,count in enumerate((81,70)):
        stream,n = score.work.snapshots(panel,set())
        assert len(stream)==count==n
        entries = list(stream.values())
        for i,((_,leg),entry) in enumerate(stream.items()):
            if i:
                np.testing.assert_array_equal(entry['omit'],entries[i-1]['carry'])
                np.testing.assert_array_equal(entry['first'],entries[1]['carry'])
            if not leg:
                assert not any(entry['reset'])


def test_saved_outcomes():
    d = score._read(score.ROOT/'results.json.gz')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    assert d['passed']==score.assess(d['groups'])
    for group in d['groups']:
        later = [r for r in group['rows'] if r['leg']]
        assert score.summary(later)==group['later']
        for k,v in group['later'].items():
            assert v['net']==len(v['saved'])-len(v['lost'])==group['later']['carry']['legal']-v['legal']
            assert v['legal']==group['low'][k]['legal']+group['other'][k]['legal']
