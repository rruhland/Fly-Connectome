"""CL1822. Preserve paired conditions, openings and aggregate effort."""
from pathlib import Path

import numpy as np

from scripts.continual import load_play_score as score
from scripts.continual.load_play import ROOT, INDEX, ROLES


def test_no_shoulder_exchange():
    for i in INDEX:
        assert not score.old.audit.roster.alternate(score.study.group(i))
        for k in ROLES:
            a = np.array(score.study.response(k))
            np.testing.assert_array_equal(a[:,-1],1.)
            assert (a[0,1]==0)==(k=='delay')
    np.testing.assert_array_equal(score.study.response('signed'),score.study.response('frozen'))


def test_checked_timing_and_starts():
    rows = [r for g in range(5) for r in score.pair.read(ROOT/f'check-{g}.json.gz')['rows']]
    assert tuple(r['i'] for r in rows)==INDEX
    for r in rows:
        for k,p in r['proof'].items():
            assert not p['removed']
            if r['i']>=24:
                obs, = score.pair.read(score.study.path(r['i'],k))
                assert not any(x['started'] for x in obs['trace'])
                continue
            assert len(r[k]['phases'])==13
            assert r[k]['n']==r[k]['phases'][6]
            assert r[k]['strong']==min(r[k]['high_phases'])<=r[k]['floor']==min(r[k]['phases'])
            assert r['signed']['body']==r['frozen']['body']


def test_paired_differences():
    d = score.pair.read(ROOT/'results.json.gz')
    assert score.src.pins(list(map(Path,d['pins'])))==d['pins']
    for key,v in d['diff'].items():
        a,b = [np.array(d['stats']['all'][k]['scores']) for k in ('signed',key)]
        assert v['omit_best']==(a-b).sum()-max(a-b)
        assert v['delta']==(a-b).tolist()
