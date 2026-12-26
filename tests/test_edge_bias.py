import json

from scripts.continual import edge_bias as screen


def test_strict_boundary_and_missing_face():
    points = [(0,-.076,None),(.1,.076,None),(.2,-.077,None)]
    alerts = screen.grade(points,[])['alerts']
    assert alerts['raw']['at']==200
    assert 'moving' not in alerts


def test_delivery_and_contact_on_same_read():
    hit = dict(time=.1,rise=.045,speed=.051)
    result = screen.grade([(.1,.09,.08)],[dict(time=.01),hit])
    assert result['hits']==1
    assert result['alerts']['raw']['next_ms'] is None
    assert result['alerts']['raw']['hits']==0


def test_broken_run_is_not_credited():
    contacts = [dict(time=.05),dict(time=.2,rise=.045,speed=.05),
                dict(time=.3,rise=.045,speed=.2)]
    result = screen.grade([(.1,.073,.082)],contacts)
    assert 'raw' not in result['alerts']
    assert result['alerts']['plus5']['hits']==0
    assert result['alerts']['moving']['next_ms']==100
    assert result['physical_mm']==3 and result['powered_mm'] is None


def test_multiple_marks_first_alert():
    alerts = screen.grade([(.1,-.081,.01),(.1,.09,.01)],[])['alerts']
    assert alerts['raw']['raw']==-81
    assert alerts['plus10']['raw']==90


def test_archived_reconstruction():
    data = screen.audit()
    assert json.loads(json.dumps(data))==json.loads((screen.ROOT/'results.json').read_text())
