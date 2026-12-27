"""CL1813. Preserve paired starts, complete history and per-installation accounting."""
import json
from pathlib import Path

import numpy as np

from scripts.continual import repeat_land_score as score
from scripts.continual.repeat_land import curves, profile, identity, launch, MODES, ROOT


def test_restored_and_changed_installations():
    for i in range(0,48,6):
        a,b = i,i+3
        assert identity(a)!=identity(b)
        assert (profile(a)[-1]<.7)!=(profile(b)[-1]<.7)
        assert curves(a)!=curves(b)
        assert launch(i)[0]!=launch(i+1)[0]
        for j,k in enumerate((a,a,a,b,b,a)):
            assert identity(i+j)==identity(k)
            assert curves(i+j)==curves(k)
            assert profile(i+j)[2:]==profile(k)[2:]
            assert profile(i+j)[0]==profile(k)[0]


def test_complete_and_undisturbed_histories():
    rows = [r for i in range(9) for r in score.pair.read(ROOT/f'check-{i}.json.gz')['rows']]
    assert [r['seed'] for r in rows]==list(range(181301,181353))
    for r in rows:
        assert not any(p['removed'] for p in r['proof'].values())
        if r['i']>=48:
            assert set(r['proof'])=={'select'}
            episode, = score.pair.read(score.source(r['i'],'select'))
            assert episode['level'] is None and not any(t['started'] for t in episode['trace'])
            continue
        assert set(r['proof'])==set(MODES)
        for k in MODES:
            x = r[k]
            assert len(x['phases'])==len(x['high_phases'])==13
            assert x['n']==x['phases'][6] and x['high']==x['high_phases'][6]
            assert x['height']>=x['n']>=x['high']
            assert x['strong']==min(x['high_phases'])<=x['floor']==min(x['phases'])


def test_difference_omits_entire_best_history():
    d = score.pair.read(ROOT/'results.json.gz')
    assert score.src.pins(list(map(Path,d['pins'])))==d['pins']
    stats = d['stats']['all']
    x = np.subtract(stats['active']['scores'],stats['prior']['scores']).reshape(8,6)
    assert d['diff']['by_group']==x.sum(axis=1).tolist()
    assert d['diff']['omit_best']==x.sum()-max(x.sum(axis=1))
    for k in MODES:
        assert sum(d['stats'][z][k]['n'] for z in ('first','repeat','changed','restored'))==stats[k]['n']


def test_first_uncredited_contact():
    from scripts.continual import repeat_land_breaks as breaks
    results = json.loads((ROOT/'breaks.json').read_bytes())
    assert score.src.pins(list(map(Path,results['pins'])))==results['pins']
    groups = ('rise','speed','both','absent','expired')
    for name in ('weak','lively'):
        for k in MODES:
            assert sum(results[name][k].get(group,0) for group in groups)==24
    assert breaks.classify(dict(contacts=[{}],n=0))=='absent'
    snapshot = dict(contacts=[{},dict(time=.1,speed=.04,rise=.03)],n=0,expiry=6)
    assert breaks.classify(snapshot)=='both'
    assert breaks.classify(dict(snapshot,expiry=3))=='expired'
