import numpy as np
from scripts.continual import return_roll_score as s


def test_transfer_does_not_read_angle_or_success():
    d = {'impact':{'estimate':.076}}
    memory = dict(new_none=[d],new_nearest=[d],new_scaled=[dict(**d,before=.10)])
    np.testing.assert_allclose(s.job.offsets(memory,0),[0.,.076,.12,-.076,.10,.076,.076])


def test_paired_returns_and_promotion():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    assert d['criteria']==dict(failed_drop=True,fine=True,successful_drop=False)
    for g in d['groups'].values():
        assert g['after_miss']['positive']==4
        for r in g.values():
            assert r['stable']==g['stay']['stable']+r['gained']-r['lost']
            assert r['stable']==g['appearance']['stable']+r['vs_image_added']-r['vs_image_lost']
        assert g['after_miss']['stable']>g['sign']['stable']>g['stay']['stable']
