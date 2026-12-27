import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import drive_choice as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_body_choice_is_only_from_first_three_taps():
    s = np.full(24, .15)
    s.reshape(3,8)[:,3:] = -50.
    np.testing.assert_allclose(study.choice(s),.45)
    assert not study.select('select',.45)
    assert study.select('select',np.nextafter(.45,1.))
    assert study.select('cell',0.) and not study.select('prior',.99)


def test_full_orders_reissue_one_active_policy_and_holds():
    d = json.loads((study.ROOT/'results.json').read_bytes())
    rows = [r for j in range(0,28,4) for r in read(study.ROOT/f'check-{j}.json.gz')['rows']]
    assert [r['seed'] for r in rows]==list(range(176501,176529))
    for r in rows[24:]:
        assert r['level'] is None
        assert r['proof']['select']['decisions']==r['proof']['select']['updates']==0
    for i,r in enumerate(rows[:24]):
        raw, = read(study.path(i,'prior'))
        np.testing.assert_allclose(np.mean(raw['local_body']),r['key'],atol=1e-12)
        assert r['fast']==(r['key']>.45)
        assert r['select']==r['cell' if r['fast'] else 'prior']
        assert r['inverse']==r['prior' if r['fast'] else 'cell']
        for name in ('prior','cell','frozen'):
            u = r[name]
            assert u['phases'][6]==u['hits'] and min(u['high_phases'])==u['strong']
    assert sum(r['fast'] for r in rows[:24])==16
    for k,summary in d['stats']['all']['actors'].items():
        assert sum(r[k]['hits'] for r in rows[:24])==summary['main']['total']
    improved = [r['seed'] for r in rows[:24] if r['select']['hits']>r['frozen']['hits']]
    assert improved==[176513,176524]
