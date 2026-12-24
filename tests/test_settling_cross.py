import json
from scripts.continual import settling_cross as sim


def test_recorded_movement_and_crossed_scores():
    result=json.loads((sim.ROOT/'results.json').read_text())
    assert len(result['records'])==16*4*5
    assert dict(sim.report(result['records']),records=result['records'])==result
    for s,a in zip(sim.ROLES,[7,11,7,3],strict=True):
        assert result['scores'][s]['source']['triple']==a
        assert result['scores'][s]['none']['peak']==0


def test_same_reference_all_stresses():
    data=json.loads((sim.ROOT/'results.json').read_text())
    r=next(r for r in sim.sources(1) if r['role']=='all' and r['flex'] and r['sign'])
    with sim.sim.play.engine('settling_cross') as engine:
        rows=sim.replay(r,engine)
    assert rows==[a for a in data['records'] if all(a[k]==r[k] for k in ('seed','flex','role'))]
    assert all(t['peak']>0 for t in rows[1:])
