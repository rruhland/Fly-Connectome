import numpy as np
from scripts.continual import posture_paths as study


def test_drive_path_and_rates():
    q = np.array([.3,.5,-.4,.2,.11])
    target = np.array([-.6,-.4,-.1,.3,-.1])
    row = dict(q=target.tolist(),v=[.04,-.03,.02,.01,.03],speed=2.,need=1.,clock=30.)
    limits = np.tile([.086,-1.,1.],(5,1)).T
    before,swing,timing = study.motion(row,limits,q,q)
    np.testing.assert_allclose(before[0],q)
    np.testing.assert_allclose(before[-1],swing[0])
    np.testing.assert_allclose(swing[12],target)
    np.testing.assert_allclose(swing[-1]-target,np.array(row['v'])/2)
    assert np.max(abs(np.diff(before,axis=0)))<=.035
    assert timing['within'] and timing['fast']<timing['nominal']
    assert np.isclose(timing['fast'],5+np.max(abs(before[-1]-q))/(.8*.086))


def test_full_screens_preserve_groups_and_criteria():
    d = study._read(study.ROOT/'results.json.gz')
    assert all(study.digest(k)==v for k,v in d['pins'].items())
    assert len(d['rows'])==59
    for name,comparisons in d['scores'].items():
        subset = [r for r in d['rows'] if r.get('stable',False) and r['group']=='earned'] if name=='stable' else [
                  r for r in d['rows'] if r['group']==name]
        for role,counts in comparisons.items():
            assert study.summary(subset,role)==counts
            assert counts['positive']['n']+counts['negative']['n']+counts['missing']==len(subset)
            for sign in ('positive','negative'):
                c = counts[sign]
                assert c['timely']<=c['path']<=c['usable']<=min(c['fit'],c['drive'],c['endpoint'])
