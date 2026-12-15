from xml.etree import ElementTree
import numpy as np
from scripts.continual import leverage as j,leverage_score as s


def test_lengthening_keeps_grip_and_extends_distal_handle():
    xml = ElementTree.fromstring('<body><geom name="learner_handle" fromto="0 0 .022 0 0 -.043"/></body>')
    j.extend(xml,.04)
    v = np.fromstring(xml[0].get('fromto'),sep=' ')
    np.testing.assert_allclose(v,[0.,0.,.022,0.,0.,-.083])


def test_invalid_starts_remain_missing():
    d = dict(tool=np.array([0,1,1]),index=np.array([0,0,1]),valid=np.array([True,False,False]))
    assert s.compare(d,np.ones(3,bool),np.ones(2,bool))==dict(total=[1,0],gain=[],loss=[0],neither=[1])


def test_native_access_recount():
    out = s.report()
    assert out==j._read(j.ROOT/'results.json')
    assert not out['advance']
    for k,total in [('high',[8,14]),('low',[19,14]),('missed',[2,3])]:
        assert out['stats'][k]['union']['all_nine']['total']==total
    for tool in ('0','1'):
        r = out['stats']['all'][tool]
        assert not r['invalid'] and r['max_error'][0]<.007 and r['max_error'][1]<.003
