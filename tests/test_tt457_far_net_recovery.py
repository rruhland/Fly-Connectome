from types import SimpleNamespace
from unittest.mock import patch

from scripts.experimental import tt457_far_net_recovery as t
from scripts.experimental import tt457_far_finish as finish


def test_net_recovery_requires_right_direction_missed_plan_and_one_attempt():
    class Motor(t.Native):
        def __init__(self):
            self.arena=SimpleNamespace(ball=[0.,.027,1.],velocity=[0.,2.2,0.],data=SimpleNamespace(time=1.),
                                       contacts=4,launches=1,_last_hitter=1)
            self.reception=4;self.pending_net=True;self.stroke=None;self.requests=[{}];self.reports=[];self.c=0
        def _rescue(self):self.c+=1
    def original(m):m.pending_net=False
    a=Motor();b=Motor();b.stroke=object();c=Motor();c.arena.velocity[1]=-.4
    logs=[]
    with patch.object(t,'ORIGINAL',original),t.forward_net(logs):
        a.advance();a.pending_net=True;a.advance();b.advance();c.advance()
    assert a.c==1 and b.c==c.c==0
    assert len(logs)==1 and logs[0]['post_net_vy']==2.2 and not logs[0]['accepted']


def test_verified_far_continuation_preserves_the_preceding_legal_arm_reward():
    p=finish.planned();r=t._read(t.ROOT/'complete-witness.json.gz')
    assert r['protocol']==t._hash(finish.PLAN) and p['direct_witness']==[['tt444',14209]]
    a=r['rows'][0];b=a['original'];z=a['with_recovery']
    assert a['comparison']['near']==[2,2] and a['comparison']['far']==[2,3]
    assert b['stroke_rewards'][-1]['won_on_return'] and z['stroke_rewards'][1]['powered']
    assert b['stroke_rewards'][-1]['reward']==z['stroke_rewards'][1]['reward']==1.
    assert b['state']==z['state']=='point'


def test_protected_native_mixed_and_unfed_games_are_unchanged():
    r=t._read(t.ROOT/'matched-results.json')
    assert r['all_controls_preserved'] and {11913,4361,5385,3665}<=set(r['protected'])
