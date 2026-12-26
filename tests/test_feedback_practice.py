import gzip
import json
import numpy as np

from scripts.continual import feedback_screen as screen


def test_no_adjustment_and_no_future_input():
    e = next(screen.trial.histories([],True))[0]
    n = screen.trial.WIDTH
    w = np.stack([np.zeros(n),np.arange(n)/n])
    y = screen.trial.values(e,w)
    np.testing.assert_array_equal(y[0],e['x'])
    np.testing.assert_allclose(screen.trial.phases(e).sum(1),1.)
    prefix = dict(e,x=e['x'][:3],frames=e['frames'][:3])
    np.testing.assert_array_equal(screen.trial.values(prefix,w),y[:,:3])


def test_readout_and_learning_delays():
    d = json.loads(gzip.decompress((screen.ROOT/'results.json.gz').read_bytes()))
    assert len(d['rows'])==96
    for arm,panels in d['stats'].items():
        for panel,stats in panels.items():
            rows = [r for r in d['rows'] if (r['arm'],r['panel'])==(arm,panel)]
            for key in screen.MODES:
                assert screen.summary(rows,key)==stats[key]
            for r in rows:
                t = r['table']
                if not r['offer']:
                    assert t['carry']==t['reset']
                    assert t['snapshot']==t['latest']==t['fixed']
                if r['start'] is None:
                    assert all(t[k]['log'] is None for k in screen.MODES)
                else:
                    for v in t.values():
                        u = np.asarray(v['commands'])
                        end = r['stop']
                        assert abs(u[end-1,1:4]-u[end-2,1:4]).max()<=4
