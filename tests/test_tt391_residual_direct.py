import numpy as np

from scripts.experimental import tt391_residual_direct as t
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_learned_residual_fit_and_holdouts_are_physically_disjoint():
    p=t.seal();x=t.transfer.assign()['decks']['held']['assessment'];y=t.law.seal()['full_active']['assessment']
    assert set(p['releases']).isdisjoint(c['id'] for c in x+y)
    assert len(set(p['archival_validation_releases']))>=6
    assert p['policy_sha256']==_hash(t.POLICY)
    assert p['chosen']['strong_paid_mean_square']<p['chosen']['original_raw_strong_paid_mean_square']


def test_absent_camera_reads_original_raw_field_and_single_joint_reference():
    class Never:
        def get(self,*a):raise AssertionError('A camera query needs a camera')
    model=t.Corrected();q=np.zeros(6);s=np.ones(6)*.08
    reader=model.play(Never(),q,s,-np.ones(6),np.ones(6));reader.begin()
    u,feat,mode=reader.command(None,q,q,s,-np.ones(6),np.ones(6))
    assert feat is None and mode==0 and np.array_equal(u,np.zeros(6))
    assert reader.calls=={'raw_unseen':1}


def test_actual_return_and_honest_whole_game_limits():
    r=_read(t.ROOT/'results.json');w=_read(t.ROOT/'fresh-7375-exact.json')
    assert r['complete'] and w['protocol']==r['protocol']==_hash(t.PLAN)
    assert r['roles']['tt381']['stats']['residual']['total']==[4,10]
    assert r['roles']['held']['stats']['residual']['total']==[5,13]
    assert r['roles']['held']['residual_vs']['raw']['exact_opening_gains_powered']==[7375]
    u,v=(w['roles'][i]['actual_opening'] for i in ('raw','residual'))
    assert u['incoming_sha256']==v['incoming_sha256'] and not u['actual_paid'] and v['powered_answer']
    assert w['actual_paddle_ball_center_change_m']<.008
