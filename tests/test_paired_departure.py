import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import paired_departure_score as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_only_spin_differs_and_feedback_cannot_anticipate():
    n = 0
    for k in range(0,16,4):
        for c in read(study.ROOT/f'check-{k}.json.gz')['cases']:
            a,b = c['rows']
            assert a['seed']==b['seed']==177101+n
            n += 1
            p,q = [np.array(r['film']['params']) for r in (a,b)]
            assert p[-4]==-q[-4] and p[-4]<0
            np.testing.assert_array_equal(np.flatnonzero(p!=q),[len(p)-4])
            assert c['cmd'] is None or c['cmd']>=c['obs']
            for r in (a,b):
                assert r['public'][0] is None or r['public'][0]<c['obs']
                assert r['public'][1] is None or r['public'][1]>=c['obs']
                assert r['strong']==np.min(r['across'][1],axis=0).tolist()
    assert n==16


def test_paired_grades_and_common_options():
    stats = json.loads((study.ROOT/'results.json').read_bytes())
    totals = stats['stats']['totals']
    assert totals['reach']==[27,16,4,0,0]
    assert totals['hits']==totals['high']==47
    assert stats['geometry']['n']==16
    for name,by in stats['stats']['paired'].items():
        for key in ('hits','high','strong','strong_quiet'):
            a,b,c = by[key]['counts']
            assert a<=b<=c<=16
        assert by['strong_quiet']['counts'][2]<=by['strong']['counts'][2]
    assert stats['stats']['paired']['rise']['strong_quiet']['counts']==[2,6,6]
