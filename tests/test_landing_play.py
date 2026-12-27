import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import landing_play_score as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_all_arms_and_no_activations_on_holds():
    data = [read(study.ROOT/f'check-{k}.json.gz') for k in range(0,28,4)]
    rows = [r for d in data for r in d['rows']]
    assert [r['seed'] for r in rows]==list(range(177401,177429))
    assert sum(r['level']<.70 for r in rows[:24])==12
    assert all(r['level'] is None and r['proof']['select']['decisions']==0 for r in rows[24:])
    for r in rows[:24]:
        for k in study.MODES:
            a = r[k]
            assert min(a['phases'])==a['floor'] and a['hits']==a['phases'][6]
            assert min(a['high_phases'])==a['strong'] and a['high']==a['high_phases'][6]
            assert len(a['phases'])==13


def test_aggregate_displacement_and_pins():
    d = json.loads((study.ROOT/'results.json').read_bytes())
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    rows = [r for k in range(0,24,4) for r in read(study.ROOT/f'check-{k}.json.gz')['rows']]
    for mode,metrics in d['stats']['all']['actors'].items():
        y = np.array([r[mode]['hits'] for r in rows])
        p = np.array([r['prior']['hits'] for r in rows])
        assert y.sum()==metrics['main']['total']
        assert metrics['omit_best']==(y-p).sum()-(y-p).max()
        assert metrics['displaced']==np.sum((y==0)&(p>0))
