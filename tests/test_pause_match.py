import gzip
import json

from scripts.continual import pause_match_score as study
from scripts.continual.pause_match import verify


def test_both_sides_need_a_valid_template():
    p = dict(higher=[[[10.,20.]],[[18.,40.]]],flanks=[{},{}])
    assert verify(p)['both']
    for missing in ([],[[28.,30.]]):
        p['higher'][1] = missing
        assert verify(p)['left'] and not verify(p)['both']


def test_new_panel_reuses_no_development_seeds():
    reports = []
    for g in range(8):
        rows = json.loads(gzip.decompress((study.ROOT/f'room-{g}.json.gz').read_bytes()))['rows']
        if g==0:
            assert rows.pop(0)['seed']==162407
        assert len(rows)==11
        assert len({r['prefix'] for r in rows})==1
        for r in rows:
            assert r['seed']==162600+g
            d = study.grade(r)
            for k in ('left','right','both','scalar'):
                assert d['times'][k] in (None,d['times']['full'])
            reports.append(d)
    assert reports==json.loads((study.ROOT/'results.json').read_bytes())['rows']
