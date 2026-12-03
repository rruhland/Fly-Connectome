import numpy as np

from scripts.experimental import tt442_task_transport as t
from scripts.experimental import tt442_task_effects as m


def test_effect_corpus_keeps_actual_earned_receipts_and_encoder_responses():
    d=m._read(m.MODEL)
    assert len(d['confirmed_paid_effects'])==5
    assert len({r['fingerprint'] for r in d['confirmed_paid_effects']})==5
    assert len(d['windows'])==34 and len(d['paired_encoder'])==120
    assert np.array([v['q'] for v in d['windows']]).shape==(34,6)
    assert np.array([v['goal'] for v in d['windows']]).shape==(34,10)


def test_assignment_contains_novel_body_states_and_keeps_whole_game_roster_fresh():
    p=t.seal();vs=p['same_reached_cases']
    assert len({v['id'] for v in vs})==len(vs)==9
    assert sum(v['original_paid'] for v in vs)==4 and sum(not v['original_paid'] for v in vs)==5
    assert sum(v['early_pose_distance_rad']>=.18 for v in vs)==3
    ids={v['id'] for v in p['held']['assessment']}
    assert len(ids)==12 and not (ids&{v['id'] for v in vs})


def test_transport_observes_current_rails_and_inactive_domain():
    F=m.Motion(m._read(m.MODEL));d=m._read(m.MODEL)['confirmed_paid_effects'][0]
    q=np.asarray(d['early_q']); x=np.asarray(d['early_camera']);a,b,_,w,_=F.effects(x,q)
    assert w>.98
    frozen=F.convert(q,q,q,q,np.zeros(5),b,a,np.zeros(5),np.zeros(5))
    assert np.array_equal(frozen,np.zeros(5))
    x[0]+=4
    c,e,_,w,_=F.effects(x,q)
    assert w==0 and np.array_equal(c,np.zeros(5)) and np.array_equal(e,np.zeros(10))


def test_physical_transport_and_equal_norm_control_distinguish_direction():
    r=m._read(t.ROOT/'results.json')
    assert r['counts']['newly_powered']==2 and r['counts']['lost_power']==2
    assert not r['independent_points_open']
    x=m._read(t.ROOT/'equal-authority.json.gz')['rows']
    assert len(x)==4
    assert [(v['id'],v['arm']['answer']) for v in x]==[(10229,False),(8133,False),(11189,True),(8613,True)]
    for v in x:
        a=v['arm']
        assert a['arrival']==v['case']['fingerprint']
        r=np.array([e['achieved_copy_authority']/e['latent_requested_authority'] for e in a['edits']
                    if e['latent_requested_authority']>1e-3])
        assert np.allclose(np.quantile(r,[.1,.9]),1.,atol=1e-4,rtol=0.)
