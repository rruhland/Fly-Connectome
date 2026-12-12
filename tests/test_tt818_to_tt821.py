from pathlib import Path
import numpy as np
from scripts.experimental import tt819_practice_magnitude as M, tt821_left_course as L
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_paired_magnitude_prediction_before_update():
    c = M.Credit()
    assert c.action()==0
    c.lesson([False,True,True])
    assert c.action()==1
    c.lesson([True,False,True])
    assert c.action()==0
    c.lesson([False,False,True])
    assert c.action()==2
    s = _read(M.ROOT/'summary.json')
    assert s['rows']==list(M.teach(s['rows']))
    assert M.stats(s['rows'])==s['pooled']
    assert s['pooled']['legal']==[54,62,61,61,54,54,61,57]
    assert not s['learned'] and not s['half']
    v = _read(M.T.ROOT/'summary.json')
    assert not v['advance'] and v['pooled']['legal']==[54,61,32]
    for root,d in ((M.ROOT,s),(M.T.ROOT,v)):
        assert d['protocol']==_hash(root/'protocol.json')
        assert all(_hash(root/k)==h for k,h in d['files'].items())


def test_mixed_lessons_and_disjoint_transfer_starts():
    c = L.C
    s = _read(c.ROOT/'summary.json')
    assert s['protocol']==_hash(c.PLAN)
    assert s['advance'] and s['stats']==dict(n=11,base=4,teacher=9,save=5,loss=0)
    for i,h in enumerate(s['files']):
        r = _read(c.path(i))
        assert _hash(c.path(i))==h and r['replay']['commands']==c.digest_json(r['tape'])
        assert np.isclose(
            r['case']['projected'], L.projection(_read(Path(r['case']['origin']))['point']['windows'][r['case']['leg']]['ticks'][10]['x']))
    p = L.check()
    old = _read(L.P.PLAN)
    assert not {v['card']['id'] for v in p['cases']}&{v['card']['id'] for v in old['cases']}
    a = _read(L.ROOT/'course.json')
    assert a['advance'] and (a['n'],a['paid'])==(27,12)
    assert a['source']==_hash(L.ROOT/'summary.json')
    assert len(a['items'])==57
    assert p['start']==_read(L.P.record_path(11))['end']
