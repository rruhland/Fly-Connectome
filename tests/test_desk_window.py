"""Edge cases for the CL1443 timing screen."""
import json
from scripts.continual import desk_window as window


def test_table_boundary_and_future():
    assert window.table(100,30.01)
    assert not any(window.table(100,stamp) for stamp in (None,30,101))


def test_availability_and_latest_blank():
    rows = [dict(read_ms=t, wrote=0, sense_ms=1, choose_ms=2, convert_ms=.5,
                 ack_ms=6, read_duration_ms=10) for t in (0,33,66,99)]
    frames = [dict(read_ms=read,frame_ms=stamp,point=point) for read,stamp,point in
              ((0,-10,1),(33,15,1),(33,25,0),(99,65,1))]
    tape = window.archived(rows,frames)
    assert [r['ok'] for r in tape]==[True,False,False,True]
    assert tape[1]['ack']==42.5 and tape[1]['total']==19.5


def test_stop_at_first_failed_contact():
    valid = dict(time=1,speed=.051,rise=.045)
    for failed in (dict(valid,speed=.05),dict(valid,rise=.0449)):
        assert list(window.powered([{},valid,failed,valid]))==[(2,1)]


def test_no_imputed_permission_or_terminal_reads():
    hit = dict(ms=100, first=1, last_change=2)
    tape = [dict(at=t,ack=t+7,ok=t!=33) for t in (0,33,66,100)]
    short = window.cross(hit,tape[:1])
    assert not any(short.values())
    full = window.cross(hit,tape)
    assert full['covered'] and full['acknowledged'] and full['lead']
    assert not full['table_through'] and not full['timely_table']
    assert not window.cross(dict(hit,first=None),tape)['ordinal']


def test_pinned_reproduction():
    assert json.loads(json.dumps(window.audit()))==json.loads((window.BASE/'results.json').read_text())
