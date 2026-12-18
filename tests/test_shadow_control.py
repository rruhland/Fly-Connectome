import numpy as np
import pytest
from scripts.continual import shadow, rehearsal_stop as guard, encoder_start, image_queue, deadline_view


def row(i):
    t = shadow.clock(2*i)
    return dict(outside_ns=t,wrist_ns=t+16_666_667,encoder_ns=t+16_666_667,ready_ns=t+33_333_333,
                outside_ready_ns=t+6_000_000,wrist_ready_ns=t+22_666_667)


def test_delivery_scheduled_from_exposure_and_holes_clear_velocity():
    rows = [row(i) for i in range(6)]
    frames = [dict(status='outside',outside=[i,0.,1.],age_ms=42.) for i in range(6)]
    frames[2] = dict(status='late')
    packets,times,issues = guard.timed(rows,frames,0,14)
    assert list(packets)==[5,11,13] and issues=={'late':1}
    assert times[11]==rows[4]['outside_ns']
    assert packets[5][3]==pytest.approx(30.)
    frames[1]['age_ms'] = 50.1
    with pytest.raises(ValueError):
        guard.timed(rows,frames,0,14)


def test_timeout_permanently_latches_even_when_new_packet_arrives():
    g = guard.Expiry(0)
    assert g.check(50_000_000,0)
    assert g.check(99_999_999,None)
    assert not g.check(100_000_000,50_000_000)
    assert not g.check(150_000_000,100_000_000)
    assert not guard.Expiry(0).check(150_000_000,None)
    assert not guard.Expiry(0).check(1,2)


def test_initial_joint_reading_on_bus_lattice_and_causal():
    source = dict(start_ns=2,ticks=2,encoders=[dict(sample_ns=1,ready_ns=2,q=[.0123]*5)])
    data = encoder_start.quantized(source)
    assert data!=source and data==encoder_start.quantized(data)
    assert guard.rehearse(data,{}, {})['writes']==0
    source['encoders'][0]['ready_ns'] = 3
    with pytest.raises(ValueError):
        shadow.validate(source)


def test_queue_waits_for_slow_camera_and_registration():
    r = row(0)
    cost = [(5_400_000,5_400_000,1_200_000)]
    def finish(early):
        return next(image_queue.timeline([r],cost,early))
    assert finish(True)==r['ready_ns']+1_200_000
    assert finish(False)==r['ready_ns']+12_000_000
    r['wrist_ready_ns'] = 49_000_000
    assert finish(True)==55_600_000
    r['outside_ready_ns'] = -1
    with pytest.raises(ValueError):
        finish(True)


def test_deadline_gate_has_no_access_to_future_detections():
    short = deadline_view.schedule(20)
    np.testing.assert_array_equal(short,deadline_view.schedule()[:20])
    assert short.any() and not short.all()


def test_deferred_packet_never_changes_an_earlier_write():
    from scripts.continual.deferred_read import Deferred
    history = []
    def drive(x, q):
        history.append((x, q[0]))
        return np.zeros(5) if len(history)%2==0 else q
    motor = Deferred(drive)
    motor.step(None,np.ones(5))
    assert not motor.step(None,np.full(5,2.)).any()
    assert history==[(None,1.)]
    np.testing.assert_array_equal(motor.step(7,np.full(5,3.)),[3.]*5)
    assert history==[(None,1.),(7,1.),(None,3.)]
    with pytest.raises(ValueError):
        motor.step(4,np.ones(5))
