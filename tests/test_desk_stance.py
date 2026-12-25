import gzip
import json
from scripts.continual import desk_stance as desk


def test_unchanged_stance_and_start_times_match_training_archive():
    result = json.loads((desk.ROOT/'results.json').read_text())
    rows = result['rows']
    assert desk.summary(rows)==result['stats']['all']
    assert len(rows)==32 and sum('aligned' in r for r in rows)==26
    for g in range(4):
        old = json.loads(gzip.decompress((desk.study.ROOT/f'case-{g}.json.gz').read_bytes()))
        for r,x in zip(rows[8*g:8*g+8],old['rows'],strict=True):
            assert r['seed']==x['seed']
            assert ('at' in x)==('aligned' in r)==('neutral' in r)
            if 'at' in x:
                assert r['aligned']['counts']==x['individual']['counts']
                assert r['aligned']['at']==r['neutral']['at']==x['at']
                assert r['neutral']['origin']==[0]*5
                assert r['aligned']['origin'][1:4]==[-11*360/4096]*3
