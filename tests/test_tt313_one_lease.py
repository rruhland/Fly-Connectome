from collections import deque
from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt313_one_lease as p, tt313_shadow_forecast as s
from scripts.experimental.tt29_vision import Flight
from scripts.experimental.tt4_transfer_trial import _read


class TinyReadout:
    def __init__(self):
        self.track=deque(maxlen=8)
        self.spin=np.zeros(3)

    def update(self,t,point,fallback):
        self.track.append((t,point.copy()))
        return fallback


def test_hypothetical_optics_keeps_real_history_unmodified_and_even_clock_only():
    f=Flight(np.array([.05,-.72,1.]),np.array([0.,-3.,-.8]),10*p.DT,.3,.1,.01,5,False)
    current=TinyReadout(); current.track.append((f.time,f.position))
    x=np.zeros((p.LEASE+1,17)); x[:,:3]=np.array([f.advance((i+10)*p.DT)[0] for i in range(len(x))]); x[:,3:6]=f.velocity
    produced=p.virtual_inputs(x,10,SimpleNamespace(latest=f,filter=current))
    assert len(produced)==5 and len(current.track)==1
    assert [len(packet.filter.track) for packet,_ in produced]==[1,2,2,3,3]
    produced[-1][0].filter.spin[0]=9
    assert current.spin[0]==0 and produced[0][0].filter.spin[0]==0


def test_complete_held_negative_is_frozen_and_does_not_advance_to_physical_play():
    r=_read(s.ROOT/'results.json'); h=r['held']['summary']
    assert h['assigned']==11 and h['offered']==8 and h['paired_observed_count']==6
    assert h['one_lease_optical_error']>h['nominal_optical_error']
    assert not r['proceed_to_physical_ab'] and h['prospective_choices_changed']==0
    before,after=[_read(s.ROOT/f'development-12756-{k}.json.gz') for k in ('incumbent','random_alternative')]
    assert all(t['actual']['physical_paid'] and not t['forecast']['items'][0]['one_lease']['supported'] for t in (before,after))

