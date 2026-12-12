import numpy as np

from scripts.experimental import tt660_flight_transfer as flight
from scripts.experimental import tt661_return_geometry as geometry
from scripts.experimental import tt662_correction_ceiling as ceiling
from scripts.experimental import tt663_bounded_drive as bounded
from scripts.experimental import tt664_setup_credit as delayed
from scripts.experimental import tt665_placement_learning as learning
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_one_time_per_donor_and_no_duplicate_motion_votes():
    distances = np.array([[2.,1.,3.],[.5,.3,.4],[3.,2.,4.]])
    rows,cols = flight.aligned(distances)
    np.testing.assert_array_equal(rows,[1,0,2])
    np.testing.assert_array_equal(cols,[1,1,1])
    np.testing.assert_array_equal(distances[rows,cols],[.3,1.,2.])


def test_hindsight_half_corrections_do_not_leak_across_time():
    base = np.zeros((10,5))
    truth = np.ones((10,5))
    d = dict(zip(ceiling.ROLES,ceiling.variants(base,truth,base,base,base),strict=True))
    np.testing.assert_array_equal(d["early"][5:],base[5:])
    np.testing.assert_array_equal(d["late"][:5],base[:5])
    np.testing.assert_array_equal(d["early"]+d["late"],truth)
    for role in ("nearest","shuffled","smooth"):
        np.testing.assert_array_equal(d[role],base)


def test_equality_and_one_sided_drive_intervals():
    z = np.ones((2,1))
    y = np.array([[0.],[2.]])
    base,exact,_ = bounded.project(z,np.ones(2),y,y,y)
    np.testing.assert_allclose(base,exact)
    _,high,_ = bounded.project(z,np.ones(2),y,y,np.array([[np.inf],[2.]]))
    assert high[0]>base[0]


def test_setup_requires_outgoing_then_reversal_and_uses_last_valid_far_packet():
    obs = [dict(x=[.1,.6,1.,.1,2.,0.]),dict(x=None),dict(x=[-.2,1.2,1.,.1,2.,0.])]
    assert delayed.setup(obs) is None
    obs.extend([dict(x=[0.,1.,0.,0.,-2.,0.]),dict(x=[0.,1.7,1.,0.,2.,0.])])
    assert delayed.setup(obs)==dict(setup=1.,central=-.2,deep=1.2)


def test_placement_bonus_cannot_outscore_a_legal_shot_on_a_miss():
    np.testing.assert_allclose(learning.reward([False,True,True],[2.,-1.,2.]),[0.,1.,1.3])
    probes = np.array([[-1.,0.],[1.,0.]])
    assert learning.lesson(probes,[.1,1.])[0]>0
    np.testing.assert_allclose(learning.lesson(probes,[0.,0.]),[0.,0.])


def test_every_transfer_record_tracks_the_registered_protocol():
    for mod in (flight,geometry,ceiling,bounded,delayed,learning):
        s = _read(mod.ROOT/"summary.json")
        assert s["protocol"]==_hash(mod.PLAN)
        for k,v in s.get("files",{}).items():
            assert _hash(mod.ROOT/k)==v
    assert sum(len(v) for k,v in _read(delayed.ROOT/"summary.json")["rows"].items()
               if k.startswith("paired/"))==256


def test_parent_omission_protects_lesson_fit():
    def row(parent,value):
        return dict(parent=parent,k=[0.]*6,binary=[value]*10,full=[value]*10)
    banks,mean = learning.memories([row(20,1.),row(17,0.)],20)
    assert not np.any(mean)
    assert all(not m.read(np.zeros(6)).any() for m in banks)
