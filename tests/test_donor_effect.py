import json

from scripts.continual import donor_effect_score as audit


def test_replayed_branches_count_returns_and_failed_final_offers():
    data = json.loads((audit.ROOT/'results.json').read_text())
    live = json.loads((audit.run.run.ROOT/'results.json').read_text())
    for k,rows,m in zip(audit.ROLES[:4],data['groups'],data['metrics'],strict=True):
        assert len(rows)==live['summaries'][k]['total']+12
        assert len([r for r in rows if r['opening']])==12
        assert len({(r['game'],r['point'],r['leg']) for r in rows})==len(rows)
        for part in m.values():
            for details in part.values():
                assert details['legal']==part[k]['legal']+len(details['gains'])-len(details['losses'])
            assert not part[k]['gains'] and not part[k]['losses']


def test_second_offers_require_same_point_and_both_arrivals():
    def item(leg,point,time):
        return dict(id=123,leg=leg,point=point,residual=0,arrival=dict(xy=[0,0],time=time))
    left = [dict(v,game=i) for i in range(12) for v in (item(0,0,0),item(1,0,1))]
    right = [dict(v,game=i) for i in range(12) for v in (item(0,0,0),item(1,0,1.25))]
    right[1] = dict(item(0,1,1),game=0)
    left[5]['arrival'] = None
    d = audit.replies(left,right)
    assert d['n']==10 and d['ms']==250 and d['mm']==0
