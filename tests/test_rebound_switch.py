import json
from statistics import median
from scripts.continual import rebound_switch_score as score, switch_ends as ends


def test_shared_start_and_physics_change():
    study=score.study
    data=json.loads((study.ROOT/'results.json').read_text())
    expected=[]
    for i in range(4):
        rows=study.play.read(study.ROOT/f'part-{i}.json.gz')
        assert len(rows)==12
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            assert [a['level'],b['level']]==list(study.LEVELS)
            pair=score.detail(a,b)
            assert 0<pair['obs_ms']<=pair['write_ms']<pair['movement_ms']
            assert pair['low_out']<pair['high_out']
            expected.append(pair)
    assert expected==data['changes']
    assert median(r['low_ms']-r['write_ms'] for r in expected)<100
    assert data['effect']==score.audit.paired.contrast(data['records']['0.84'],data['records']['0.7'])


def test_cover_all_live_flights():
    study=score.study
    data=json.loads((study.ROOT/'results.json').read_text())
    result=json.loads((ends.ROOT/'results.json').read_text())
    rows=list(ends.pending(data))
    assert len(rows)==len(result['extensions'])==13
    for r in rows:
        tail=study.play.read(ends.path(r))
        g=score.audit.base.join(r,tail)
        assert ends.old.compare(r,g)==tail
        summary=score.audit.base.metrics(g)
        end=next(x for x in result['records'][str(r['level'])]
                 if x['seed']==r['seed'] and x['flex']==r['flex'])
        assert all(v==end[k] for k,v in summary.items())


def test_channel_timing():
    from scripts.continual import rebound_contrast
    expected=json.loads((score.study.ROOT/'channels.json').read_text())
    assert rebound_contrast.read()==expected
