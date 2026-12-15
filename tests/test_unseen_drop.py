import numpy as np
from scripts.continual import unseen_drop_score as s


def test_cold_start_and_locked_estimates():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    assert r['transfer'] and not r['scaling'] and not r['adaptation']
    assert r['stats']['scaled']['flights']==[35,38,38,35]
    assert r['stats']['none']['flights']==[2,2,1,1]
    for row in r['rows']:
        assert row['scaled']['final']['trials']>0
        assert row['frozen']['final']['trials']==0
        assert abs(row['scaled']['residual_deg'])<abs(row['nearest']['residual_deg'])
        assert row['scaled']['amount']==row['frozen']['amount']


def test_unseen_no_mask_falls_back_to_neutral():
    model = dict(x=np.zeros((1,8)),y=np.ones((1,8)),metric=np.eye(8),base=np.ones(8),
                 readout=np.ones((2,8)),action=np.ones(1))
    d = s.job.corrections(model,np.zeros((288,384,3),dtype=np.uint8))
    assert all(v==0 for v in d.values())
