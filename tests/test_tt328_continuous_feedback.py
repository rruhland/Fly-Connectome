import numpy as np

from scripts.experimental import tt328_continuous_feedback as s


class Stub:
    def __init__(self,*args):
        self.old='previous q'; self.old_frame=None; self.cue=None; self.end=None; self.changes=[]
        self.timings=[]

    def action(self,*args):
        return args[-1]


def test_own_reward_drops_old_episode_and_prior_robust_history():
    m=s.EpisodeParticipant(None,None,None,None,None,None,controller=Stub)
    m.own_paid(20,[])
    assert not m.episodes  # measured initial ball, not a receive
    notes=[{'tick':40,'chosen':'warm','robust':2}]
    m.active.cue={'tick':30}; m.active.end={'tick':40}; m.active.changes=[{'tick':31}]
    m.own_paid(91,notes)
    assert m.episodes[0]['changed']==[{'tick':31}]
    assert m.active.cue is None and m.active.end is None and m.active.old is None
    assert m.action(92,None,None,None,None,None,notes+[{"tick":122}])==[{"tick":122}]


def test_fresh_roster_matches_original_requested_measurement_and_seeds():
    p=s.checked(); cards=p['assessment']; ids={q['id'] for q in cards}
    assert len(ids)==len(cards)==16 and ids.isdisjoint(p['excluded_measurement_ids'])
    assert len({q[k] for q in cards for k in ('seed','reply_seed')})==32
    for c in cards:
        k=str(c['id']); item=p['shots'][k]
        assert c['opening']=='random' and c['profile']=='reach'
        assert item==s.sources.rotate(p['measurements'][k])
        assert np.all((np.asarray(p['bounds'][0])<s.sources.vector(item)[:6]) &
                      (s.sources.vector(item)[:6]<np.asarray(p['bounds'][1])))
