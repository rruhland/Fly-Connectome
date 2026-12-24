import json
from scripts.continual import face_snapshot as study


def test_start_from_exact_copy_then_no_changes():
    for i in range(4):
        _,state=study.prefix(i)
        rows=study.play.read(study.ROOT/f'part-{i}.json.gz')
        original=next(r for r in study.long_offer.source(i) if r['role']=='online' and
                      r['seed']==rows[0]['seed'])
        for row in rows:
            assert all(t['coef']==original['trace'][0]['coef'] for t in row['trace'])
            assert all(row['memory'][k]==state[k] for k in ('A','b'))


def test_prediction_snapshot_matches_first_two():
    result=json.loads((study.ROOT/'results.json').read_text())
    for r in result['prediction']['records']:
        if r['index']<2:
            assert r['online']==r['frozen']
    assert result['summary']['carry']['frozen']['triple']==-1
